"""P0 发送边界证据记录：在最终发送边界从实际请求提取证据清单。

所有模板拼接、去重、字符/token 裁剪之后，回答员把候选证据描述符
（带精确序列化块）挂到 pending 上下文；_call_llm / VLM 调用在真正
派发前把实际请求文本交给本模块，记录器在实际文本中定位每块证据的
区间（左闭右开，基于 prompt 文本），找不到的候选记未送入及原因。
禁止另建一份近似输入代替实际请求。

开关：MEDEV_EVIDENCE_TRACE=off/0/false/no 关闭；关闭时不记录、
响应不带 trace 字段、业务请求逐字不变。脱敏：不记录密钥、完整
请求头、图片 base64（只存 SHA-256 摘要）。
"""
import hashlib
import json
import os
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar

SCHEMA_VERSION = "evidence_trace/1.0.0-p0"

# 记录存共享注册表（按 run_id）：LangGraph 节点可能在复制的上下文/
# 线程中执行，ContextVar 里的 list 追加不会回传到调用方。
_registry = {}
_registry_lock = threading.RLock()
_records = ContextVar("evidence_trace_records", default=None)
_pending = ContextVar("evidence_trace_pending", default=None)
_pending_figure = ContextVar("evidence_trace_pending_figure", default=None)
_run_id = ContextVar("evidence_trace_run_id", default=None)
_attempts = ContextVar("evidence_trace_attempts", default=None)


def enabled():
    return os.getenv("MEDEV_EVIDENCE_TRACE", "").strip().lower() not in (
        "off", "0", "false", "no")


def _bucket():
    run_id = _run_id.get() or "_default"
    with _registry_lock:
        return _registry.setdefault(
            run_id, {"records": [], "attempts": {}})


def clear():
    bucket = _bucket()
    with _registry_lock:
        bucket["records"] = []
        bucket["attempts"] = {}
    _records.set(bucket["records"])
    _pending.set(None)
    _pending_figure.set(None)
    _attempts.set({})


def begin_run(run_id):
    """新一轮问答开始：清空记录并绑定 run_id（与 harness request_id 同源）。"""
    _run_id.set(run_id)
    clear()


def get_records():
    return list(_bucket()["records"])


def _sha256(text):
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def estimate_tokens(text):
    """与 harness.estimate_tokens 同口径的粗估（中文 1、其余 4 字符 1）。"""
    if not text:
        return 0
    zh = sum(1 for ch in text if "一" <= ch <= "鿿")
    rest = len(text) - zh
    return zh + (rest + 3) // 4


def chunk_descriptor(chunk, block_text, intended=True, rank=None,
                     not_sent_reason=None):
    """本地片段证据描述符。evidence_id 在文档内唯一定位：
    doc_id + 页 + chunk_id（缺失时 chunk_start）+ 文本摘要短码。"""
    source = str(chunk.get("source", "未知"))
    page = chunk.get("page")
    text = chunk.get("text") or ""
    text_sha = _sha256(text)
    chunk_id = chunk.get("chunk_id") or chunk.get("id") or (
        f"{source}-{page}-{chunk.get('chunk_start', 0)}")
    # P1：全部归属进发送记录（子问/字段/名次/命中类型/原始位置）
    attributions = [dict(a) for a in (chunk.get("attributions") or [])]
    subtasks = []
    seen_tasks = {}
    for a in attributions:
        tid = a.get("task_id") or ""
        if tid and (tid not in seen_tasks
                    or (a.get("rank") or 999) < seen_tasks[tid]):
            seen_tasks[tid] = a.get("rank")
    subtasks = [{"task_id": tid, "rank": r}
                for tid, r in sorted(seen_tasks.items())]
    if not subtasks and chunk.get("subtask_id"):
        subtasks.append({"task_id": chunk["subtask_id"], "rank": rank})
    return {
        "evidence_id": f"{source}#p{page}#{chunk_id}#{text_sha[:12]}",
        "doc_id": source,
        "doc_version": chunk.get("doc_version") or "unknown",
        "chunk_id": chunk_id,
        "pdf_page": page,
        "subtasks": subtasks,
        "attributions": attributions,
        "locations": [dict(loc) for loc in (chunk.get("locations") or [])],
        "hit_type": chunk.get("hit_type") or (
            "adjacent" if chunk.get("adjacent") else "main"),
        "text_sha256": text_sha,
        "block_text": block_text,
        "intended": intended,
        "not_sent_reason": not_sent_reason,
    }


def pubmed_descriptor(result, block_text, intended=True, rank=None,
                      not_sent_reason=None):
    pmid = str(result.get("pmid", ""))
    text = result.get("abstract") or ""
    text_sha = _sha256(text)
    return {
        "evidence_id": f"PubMed#{pmid}#{text_sha[:12]}",
        "doc_id": "PubMed",
        "doc_version": pmid,
        "chunk_id": pmid,
        "pdf_page": None,
        "subtasks": [],
        "hit_type": "main",
        "text_sha256": text_sha,
        "block_text": block_text,
        "intended": intended,
        "not_sent_reason": not_sent_reason,
    }


@contextmanager
def pending_evidence(descriptors, budget_chars=None, route=None):
    """回答员在派发前挂候选证据；记录器在发送边界消费。"""
    token = _pending.set({"descriptors": list(descriptors or []),
                          "budget_chars": budget_chars, "route": route})
    try:
        yield
    finally:
        _pending.reset(token)


@contextmanager
def pending_figure(figure_no=None, page=None, source=None, clip=None,
                   caption="", panel=None):
    token = _pending_figure.set({
        "figure_no": str(figure_no) if figure_no is not None else None,
        "panel": panel, "pdf_page": page, "source": source,
        "clip": list(clip) if clip else None,
        "caption_sha256": _sha256(caption or ""),
    })
    try:
        yield
    finally:
        _pending_figure.reset(token)


def _next_attempt(key):
    bucket = _bucket()
    with _registry_lock:
        bucket["attempts"][key] = bucket["attempts"].get(key, 0) + 1
        return bucket["attempts"][key]


def _extract_evidence(prompt, descriptors):
    """在实际 prompt 中定位每块证据。重复块按顺序推进搜索位置；
    块被截断时记录已送入前缀区间并标 truncated。"""
    out = []
    search_from = 0
    located = []
    for order, desc in enumerate(descriptors):
        block = desc.get("block_text") or ""
        entry = {k: v for k, v in desc.items()
                 if k not in ("block_text", "intended")}
        entry["order"] = order
        start = prompt.find(block, search_from) if block else -1
        if start < 0 and block:
            start = prompt.find(block)  # 顺序异常时全文本兜底
        if start >= 0:
            entry.update({"sent": True, "truncated": False,
                          "sent_span": [start, start + len(block)],
                          "sent_span_basis": "prompt_text",
                          "not_sent_reason": None})
            located.append((start, order))
            search_from = start + len(block)
        else:
            # 跨段截断：找最长已送入前缀
            partial = 0
            if block:
                lo, hi = 0, len(block)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if block[:mid] in prompt:
                        lo = mid
                    else:
                        hi = mid - 1
                partial = lo
            if partial >= 20:
                start = prompt.find(block[:partial])
                entry.update({"sent": True, "truncated": True,
                              "sent_span": [start, start + partial],
                              "sent_span_basis": "prompt_text",
                              "not_sent_reason": None})
                located.append((start, order))
            else:
                entry.update({
                    "sent": False, "truncated": False, "sent_span": None,
                    "sent_span_basis": "prompt_text",
                    "not_sent_reason": desc.get("not_sent_reason") or (
                        "extraction_mismatch" if desc.get("intended")
                        else "not_selected"),
                })
        out.append(entry)
    # 顺序按实际送入位置重排 order（未送入保持候选顺序在后）
    sent_order = {order: i for i, (_, order) in enumerate(sorted(located))}
    for entry in out:
        if entry["sent"]:
            entry["order"] = sent_order[entry["order"]]
    return out


def record_llm_request(messages, model=None, temperature=0, node=None,
                       sent=True, error=None):
    """发送边界记录一次 LLM 请求。返回记录 dict 或 None（关闭时）。
    messages 是实际将要发送的 payload（不含密钥/请求头）。"""
    if not enabled():
        return None
    prompt = ""
    for msg in messages or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            prompt += content
    pending = _pending.get() or {}
    descriptors = pending.get("descriptors") or []
    tool = node or "llm"
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": _run_id.get(),
        "request_id": uuid.uuid4().hex[:16],
        "attempt": _next_attempt(tool),
        "route": pending.get("route") or tool,
        "tool": tool,
        "model": model,
        "config_digest": _sha256(json.dumps(
            {"model": model, "temperature": temperature,
             "budget_chars": pending.get("budget_chars"),
             "schema": SCHEMA_VERSION}, sort_keys=True))[:16],
        "budget_chars": pending.get("budget_chars"),
        "actual_chars": len(prompt),
        "prompt_sha256": _sha256(prompt),
        "tokens": estimate_tokens(prompt),
        "token_method": "char_estimate_zh1_other4",
        "sent": sent,
        "error": error,
        "evidence": _extract_evidence(prompt, descriptors) if sent else [
            {**{k: v for k, v in d.items()
                if k not in ("block_text", "intended")},
             "order": i, "sent": False, "truncated": False,
             "sent_span": None, "sent_span_basis": "prompt_text",
             "not_sent_reason": error or "not_sent"}
            for i, d in enumerate(descriptors)],
        "figures": [],
        "claims": [],
    }
    with _registry_lock:
        _bucket()["records"].append(record)
    return record


def record_figure_request(image_bytes, prompt_text, model=None,
                          transport="real", sent=True, error=None):
    """图表读图发送边界记录：图号/面板/页码/裁剪/图像摘要/真实或回放。"""
    if not enabled():
        return None
    fig = dict(_pending_figure.get() or {})
    fig.update({
        "image_sha256": _sha256(image_bytes or b""),
        "image_bytes": len(image_bytes or b""),
        "transport": transport,
        "read_status": "pending",
        "downgraded": None,
    })
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": _run_id.get(),
        "request_id": uuid.uuid4().hex[:16],
        "attempt": _next_attempt("chart_read"),
        "route": "vision",
        "tool": "chart_read",
        "model": model,
        "config_digest": _sha256(json.dumps(
            {"model": model, "schema": SCHEMA_VERSION},
            sort_keys=True))[:16],
        "budget_chars": None,
        "actual_chars": len(prompt_text or ""),
        "prompt_sha256": _sha256(prompt_text or ""),
        "tokens": estimate_tokens(prompt_text or ""),
        "token_method": "char_estimate_zh1_other4",
        "sent": sent,
        "error": error,
        "evidence": [],
        "figures": [fig],
        "claims": [],
    }
    with _registry_lock:
        _bucket()["records"].append(record)
    return record


def update_record(record, **fields):
    """派发后补记 usage/读图状态/降级等（不改已提取的证据清单）。"""
    if record is None:
        return
    record.update(fields)


def record_claims(claims):
    """回答与核查记录结构（P0 提供结构与入口，逐条核查逻辑属 P2）。
    每项至少含 claim_id/task_id/target/span/citation_ids/support/
    check_result/missing/terminal_status/reason。"""
    if not enabled():
        return None
    records = _bucket()["records"]
    if not records:
        return None
    records[-1]["claims"] = list(claims or [])
    return records[-1]


def annotate_cited(records, actual_citations):
    """四态之 cited：送模证据是否被正文实际引用（按 doc+页匹配）。"""
    cited = {(str(c.get("source")), c.get("page"))
             for c in actual_citations or []}
    cited_pmids = {str(c.get("pmid")) for c in actual_citations or []
                   if c.get("pmid")}
    for record in records or []:
        for ev in record.get("evidence") or []:
            ev["cited"] = bool(
                (ev.get("doc_id"), ev.get("pdf_page")) in cited
                or (ev.get("doc_id") == "PubMed"
                    and ev.get("chunk_id") in cited_pmids))
    return records
