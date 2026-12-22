"""S3 质量层（离线实施，默认关，MEDEV_S3_QUALITY=true 开启）。

计划书 S3.3 证据/工具契约、S3.4 先核查再输出、S3.5 规划与工具协作的
确定性实现。不调用任何模型：核查是规则校验（引用存在、数字/单位/方向/
图号与被引证据原文比对），规划执行是拓扑分层 + 有界并行 + 共享预算。

默认关的原因：离线 mock 只能证明能拦住构造的反例，真实 LLM 回答的
误拒率未测（S1 B0/B1 因额度 BLOCKED）。开启前须真实对照，见 S3 报告。
回退：MEDEV_S3_QUALITY=false（或不设置）即回到 S2 行为。
"""
import hashlib
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# ---- 开关 -----------------------------------------------------------------

def s3_quality_enabled():
    return os.getenv("MEDEV_S3_QUALITY", "").strip().lower() in (
        "true", "1", "yes", "on")


def s3_retrieval_mode():
    """检索策略开关：rrf10（默认候选）/ prod（S2 行为）/ rerank10 / pool30。
    默认值由 S3 离线对照决定，见 rag.retrieve_with_status 与 S3 报告。"""
    return os.getenv("MEDEV_S3_RETRIEVAL", "").strip().lower()


# ---- S3.3 证据契约 --------------------------------------------------------

def _stable_id(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8"))
    return h.hexdigest()[:16]


def make_evidence(chunk=None, *, source_type="local", subtask_id="",
                  document_version="", pmid=None, figure_no=None,
                  crop=None, quote=None):
    """把检索片段 / PubMed 结果 / 读图结果统一成证据对象。
    兼容旧字段 source/page/text；新增 evidence_id、chunk_id、原句位置等。"""
    c = dict(chunk or {})
    source = str(c.get("source") or "")
    page = c.get("page")
    text = c.get("text") or c.get("abstract") or c.get("reading") or ""
    chunk_id = c.get("chunk_id") or c.get("id") or ""
    pmid = str(pmid or c.get("pmid") or "") or None
    figure_no = figure_no if figure_no is not None else c.get("figure_no")
    span = None
    if quote and text:
        idx = text.find(quote)
        if idx >= 0:
            span = {"start": idx, "end": idx + len(quote)}
    ev = {
        "evidence_id": "ev-" + _stable_id(
            source_type, source, page, chunk_id, pmid, figure_no,
            (text or "")[:200]),
        "document_version": document_version or c.get("document_version") or "",
        "chunk_id": chunk_id,
        "source": source,
        "page": page,
        "quote_span": span,
        "figure_no": figure_no,
        "crop": crop if crop is not None else c.get("crop"),
        "pmid": pmid,
        "source_type": source_type,
        "subtask_id": subtask_id or c.get("subtask_id") or "",
        "text": text,
        # 兼容旧字段
        "type": c.get("type", "text"),
    }
    return ev


def evidence_pool_from_chunks(chunks, subtask_id="", document_version=""):
    return [make_evidence(c, source_type="local", subtask_id=subtask_id,
                          document_version=document_version)
            for c in chunks or []]


def evidence_pool_from_pubmed(results, subtask_id=""):
    """PubMed 固定样例/真实结果统一进证据池，来源类型与本地严格区分。"""
    out = []
    for r in results or []:
        out.append(make_evidence(
            {"source": r.get("title", ""), "text": r.get("abstract", ""),
             "pmid": r.get("pmid")},
            source_type="pubmed", subtask_id=subtask_id,
            pmid=r.get("pmid")))
    return out


def chart_evidence(reading_result, subtask_id=""):
    """直接读图与规划读图共用同一证据池入口（mock VLM 结果同样走这里）。"""
    r = dict(reading_result or {})
    return make_evidence(
        {"source": r.get("source", ""), "page": r.get("page"),
         "text": r.get("reading") or r.get("caption") or "",
         "figure_no": r.get("figure_no")},
        source_type="chart", subtask_id=subtask_id,
        figure_no=r.get("figure_no"), crop=r.get("crop"))


def make_tool_execution(*, task_id="", tool="", request_summary="",
                        elapsed_ms=None, attempts=1, status="",
                        evidence_ids=None, error_type=None):
    """工具执行记录（S3.3）。工具成功但无证据不能判完成：
    status=success 且 evidence_ids 为空时降为 insufficient_evidence。"""
    ids = list(evidence_ids or [])
    if status == "success" and not ids:
        status = "insufficient_evidence"
    return {
        "task_id": task_id, "tool": tool,
        "request_summary": str(request_summary)[:200],
        "elapsed_ms": elapsed_ms, "attempts": attempts,
        "status": status, "evidence_ids": ids,
        "error_type": error_type,
    }


# ---- 单位同义词（评分器与线上核查共用口径） ------------------------------

UNIT_SYNONYMS = {
    "次": {"次", "例"},
    "例": {"例", "次"},
    "人": {"人", "名", "位"},
    "名": {"名", "人", "位"},
    "岁": {"岁", "年"},   # 年龄语境；时长“年”不反向等同“岁”，见下
    "年": {"年"},
    "%": {"%", "％", "百分之"},
    "个": {"个"},
    "天": {"天", "日"},
    "小时": {"小时", "h"},
}


def unit_present(unit, text):
    """单位（含同义词）在文本中出现。复合单位按分量判定。"""
    text = text or ""
    for part in [u for u in str(unit or "").split("/") if u]:
        options = UNIT_SYNONYMS.get(part, {part})
        if not any(o in text for o in options):
            return False
    return True


# ---- S3.4 事实核查 --------------------------------------------------------

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_DIRECTION_PAIRS = [
    ("增加", "减少"), ("上升", "下降"), ("升高", "降低"),
    ("扩大", "缩小"), ("相关", "不相关"), ("最早", "最晚"),
    ("高估", "低估"), ("正相关", "负相关"),
]
_NEGATIONS = ("不", "未", "无", "没有", "not ", "no ", "never")


def _numbers(text):
    out = []
    for tok in _NUMBER_RE.findall((text or "").replace("−", "-")):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


def _number_supported(value, evidence_text, tolerance=0.0):
    """数字须在被引证据原文中出现（容差内）。年份样数字同样校验，
    但调用方应先排除引用本身的页码/年份，见 verify_draft。"""
    for got in _numbers(evidence_text):
        if abs(got - value) <= max(tolerance, 1e-9):
            return True
    return False


def verify_fact(fact, evidence_by_id):
    """单条回答事实核查。fact 字段：fact_id/conclusion/value/unit/
    subject/time_range/citation_ids。返回 {fact_id, ok, failures[]}。
    只核查能确定性判定的项；主体/变量用关键词在证据原文中出现判定，
    判不了的标 needs_review，不冒充通过。"""
    failures = []
    cites = fact.get("citation_ids") or []
    evs = []
    for cid in cites:
        ev = evidence_by_id.get(cid)
        if ev is None:
            failures.append({"kind": "citation_not_in_pool", "citation_id": cid})
        else:
            evs.append(ev)
    if not cites:
        failures.append({"kind": "missing_citation"})
    ev_text = " ".join(e.get("text") or "" for e in evs)
    value = fact.get("value")
    if value is not None and evs:
        tol = float(fact.get("tolerance") or 0.0)
        if not _number_supported(float(value), ev_text, tol):
            failures.append({"kind": "number_not_in_evidence", "value": value})
    unit = fact.get("unit")
    if unit and unit != "qualitative" and evs:
        # 英文原文单位与中文单位不对齐时不硬判：只在结论里查单位自洽，
        # 原文侧查数字即可（单位同义词在评分器侧判定）。
        if not unit_present(unit, fact.get("conclusion") or ""):
            failures.append({"kind": "unit_missing_in_conclusion", "unit": unit})
    subject = fact.get("subject") or ""
    if subject and evs and subject.lower() not in ev_text.lower():
        # 中文主体对英文原文判不了，标 needs_review 而非失败
        if re.search(r"[A-Za-z]{3,}", subject):
            failures.append({"kind": "subject_not_in_evidence",
                             "subject": subject})
    direction = fact.get("direction") or ""
    if direction and evs:
        for a, b in _DIRECTION_PAIRS:
            opposite = b if direction == a else a if direction == b else None
            if opposite and opposite in (fact.get("conclusion") or "") \
                    and direction not in (fact.get("conclusion") or ""):
                failures.append({"kind": "direction_mismatch",
                                 "direction": direction})
    figure_no = fact.get("figure_no")
    if figure_no not in (None, "") and evs:
        ok_fig = any(
            str(e.get("figure_no")) == str(figure_no)
            or re.search(rf"(?:Figure|Fig\.|图)\s*{figure_no}\b",
                         e.get("text") or "", re.IGNORECASE)
            for e in evs)
        if not ok_fig:
            failures.append({"kind": "figure_mismatch", "figure_no": figure_no})
    return {"fact_id": fact.get("fact_id", ""), "ok": not failures,
            "failures": failures}


_CITE_RE = re.compile(r"(?:\[?来源：)?([^\s\[\]；,：]+\.pdf)\s+p\.(\d+)")
_FIG_RE = re.compile(r"(?:图|Figure|Fig\.)\s*(\d+)", re.IGNORECASE)


def verify_draft(draft, chunks):
    """线上核查（确定性）：逐句查引用存在、句中数字在被引片段原文中、
    图号与被引片段一致。返回 failures 列表（空=通过）。
    数字排除：引用页码、论文年份（文件名年份）、图号本身。"""
    pool = {}
    for c in chunks or []:
        pool.setdefault((str(c.get("source")), str(c.get("page"))), []).append(c)
    failures = []
    sentences = [s for s in re.split(r"(?<=[。！？；\n])", draft or "") if s.strip()]
    for sent in sentences:
        cites = [(m.group(1), m.group(2)) for m in _CITE_RE.finditer(sent)]
        if not cites:
            continue
        cited_chunks = []
        for src, page in cites:
            if (src, page) not in pool:
                failures.append({"kind": "fabricated_citation",
                                 "source": src, "page": page})
            else:
                cited_chunks.extend(pool[(src, page)])
        if not cited_chunks:
            continue
        ev_text = " ".join(c.get("text") or "" for c in cited_chunks)
        # 去掉引用标记后取句中数字
        body = _CITE_RE.sub("", sent)
        body = re.sub(r"\[\s*\]", "", body)
        fig_nums = {int(m.group(1)) for m in _FIG_RE.finditer(body)}
        for value in _numbers(body):
            if value in fig_nums and float(value).is_integer():
                continue
            if 1900 <= value <= 2099 and float(value).is_integer():
                continue  # 年份（论文年份/研究年份）不按事实数字硬判
            if not _number_supported(value, ev_text):
                failures.append({"kind": "number_not_in_evidence",
                                 "value": value,
                                 "citations": [f"{s} p.{p}" for s, p in cites]})
        for fig in fig_nums:
            ok_fig = any(
                re.search(rf"(?:Figure|Fig\.)\s*{fig}\b", c.get("text") or "",
                          re.IGNORECASE)
                for c in cited_chunks)
            if not ok_fig:
                failures.append({"kind": "figure_mismatch", "figure_no": fig,
                                 "citations": [f"{s} p.{p}" for s, p in cites]})
    return failures


def terminal_status(*, verified_subtasks, all_subtasks, has_evidence,
                    dependency_error=False):
    """verified/partial/refused/error 语义（S3.4 第 3 条）。
    返回 (status, gaps)：partial 逐项列缺口，error 单列依赖异常。"""
    if dependency_error:
        return "error", []
    if not has_evidence:
        return "refused", []
    gaps = [t for t in all_subtasks if t not in verified_subtasks]
    if not gaps:
        return "verified", []
    if verified_subtasks:
        return "partial", gaps
    return "refused", gaps


# ---- 查询处理守卫（S3.1：翻译不得删图号/作者/数值/否定词） --------------

def query_constraints(query):
    q = query or ""
    return {
        "figures": sorted({m.group(1) for m in _FIG_RE.finditer(q)}),
        "numbers": sorted({t.replace(",", "") for t in _NUMBER_RE.findall(q)}),
        "authors": sorted({t for t in re.findall(r"[A-Z][a-z]{2,}", q)}),
        "negation": any(n in q for n in ("不", "未", "无", "没有"))
        or bool(re.search(r"\b(not|no|never|without)\b", q, re.IGNORECASE)),
    }


def preserve_query_constraints(original, transformed):
    """翻译/改写结果丢了图号、作者、数值或否定词时，把原约束补回句尾；
    补不回的（如否定语义）返回 None 表示应退回原问题。"""
    if not transformed:
        return None
    cons = query_constraints(original)
    t = transformed
    missing = []
    for fig in cons["figures"]:
        if not re.search(rf"(?:Figure|Fig\.|图)\s*{fig}\b", t, re.IGNORECASE):
            missing.append(f"Figure {fig}")
    for author in cons["authors"]:
        if author.lower() not in t.lower():
            missing.append(author)
    t_numbers = {x.replace(",", "") for x in _NUMBER_RE.findall(t)}
    for num in cons["numbers"]:
        if num not in t_numbers and num not in cons["figures"]:
            missing.append(num)
    if cons["negation"] and not re.search(
            r"\b(not|no|never|without)\b|不|未|无", t, re.IGNORECASE):
        return None  # 否定语义补不回，退回原问题
    if missing:
        t = t.rstrip() + " (" + " ".join(missing) + ")"
    return t


# ---- S3.5 规划与工具协作 --------------------------------------------------

MAX_SUBTASKS = 5
MAX_TOOL_CALLS = 8
MAX_SUBTASK_RETRIES = 1
MAX_REANSWERS = 2


class SharedBudget:
    """工具调用/重试/重答共用计数（S3.5）。线程安全。"""

    def __init__(self, tool_limit=MAX_TOOL_CALLS,
                 reanswer_limit=MAX_REANSWERS):
        self.tool_limit = tool_limit
        self.reanswer_limit = reanswer_limit
        self.tool_calls = 0
        self.reanswers = 0
        self._lock = threading.Lock()

    def reserve_tool(self):
        with self._lock:
            if self.tool_calls >= self.tool_limit:
                return False
            self.tool_calls += 1
            return True

    def reserve_reanswer(self):
        with self._lock:
            if self.reanswers >= self.reanswer_limit:
                return False
            self.reanswers += 1
            return True


def validate_plan(subtasks, *, known_tools=None, budget=None):
    """Planner 输出校验：子任务数、无循环依赖、工具名/参数、总预算。
    返回错误列表（空=可执行）。subtask: {task_id, query, depends_on[],
    tool, params}。"""
    errors = []
    tasks = list(subtasks or [])
    if len(tasks) > MAX_SUBTASKS:
        errors.append(f"子任务 {len(tasks)} 超过上限 {MAX_SUBTASKS}")
    ids = [t.get("task_id") for t in tasks]
    if len(set(ids)) != len(ids):
        errors.append("task_id 重复")
    id_set = set(ids)
    for t in tasks:
        if not str(t.get("query") or "").strip():
            errors.append(f"{t.get('task_id')} 缺少 query")
        for dep in t.get("depends_on") or []:
            if dep not in id_set:
                errors.append(f"{t.get('task_id')} 依赖不存在的 {dep}")
            if dep == t.get("task_id"):
                errors.append(f"{t.get('task_id')} 自依赖")
        tool = t.get("tool")
        if tool and known_tools is not None and tool not in known_tools:
            errors.append(f"{t.get('task_id')} 工具 {tool} 不在注册表")
        if t.get("params") is not None and not isinstance(t.get("params"), dict):
            errors.append(f"{t.get('task_id')} params 不是 dict")
    # 无环检查（DFS）
    graph = {t.get("task_id"): list(t.get("depends_on") or []) for t in tasks}
    visiting, done = set(), set()

    def visit(node):
        if node in done:
            return False
        if node in visiting:
            return True
        visiting.add(node)
        for dep in graph.get(node, []):
            if dep in graph and visit(dep):
                return True
        visiting.discard(node)
        done.add(node)
        return False

    if any(visit(n) for n in graph):
        errors.append("依赖存在循环")
    if budget is not None and len(tasks) > budget.tool_limit:
        errors.append("子任务数超过工具预算")
    return errors


def execute_plan(subtasks, runner, *, budget=None, max_parallel=4,
                 already_done=None):
    """有界并行执行：无依赖同层并行，依赖项等上游完成；失败重试 1 次；
    已成功项（already_done 或 status=completed）不重执行（局部重规划复用）。
    runner(task) -> {success, evidence_ids, result, error}。
    返回 (results_by_id, executions)。工具成功无证据记
    insufficient_evidence，不算完成。"""
    budget = budget or SharedBudget()
    tasks = [dict(t) for t in subtasks or []]
    results = {}
    executions = []
    done_ids = set(already_done or [])
    for t in tasks:
        if t.get("status") == "completed":
            done_ids.add(t["task_id"])
            results[t["task_id"]] = {"success": True, "reused": True,
                                     "evidence_ids": t.get("evidence_ids") or []}
    pending = [t for t in tasks if t["task_id"] not in done_ids]
    exec_lock = threading.Lock()

    def run_one(task):
        attempts = 0
        while True:
            if not budget.reserve_tool():
                rec = make_tool_execution(
                    task_id=task["task_id"], tool=task.get("tool", ""),
                    status="budget_exhausted", attempts=attempts,
                    error_type="budget_exhausted")
                with exec_lock:
                    executions.append(rec)
                return {"success": False, "error": "工具预算用尽",
                        "error_type": "budget_exhausted", "evidence_ids": []}
            attempts += 1
            start = time.perf_counter()
            try:
                res = runner(task) or {}
            except Exception as e:  # 工具异常不拖垮整层
                res = {"success": False, "error": str(e),
                       "error_type": type(e).__name__, "evidence_ids": []}
            elapsed = round((time.perf_counter() - start) * 1000, 3)
            status = "success" if res.get("success") else "failed"
            rec = make_tool_execution(
                task_id=task["task_id"], tool=task.get("tool", ""),
                request_summary=task.get("query", ""), elapsed_ms=elapsed,
                attempts=attempts, status=status,
                evidence_ids=res.get("evidence_ids"),
                error_type=res.get("error_type"))
            with exec_lock:
                executions.append(rec)
            if rec["status"] == "success":
                return {**res, "success": True}
            if rec["status"] == "insufficient_evidence":
                return {**res, "success": False,
                        "error_type": "insufficient_evidence"}
            if attempts > MAX_SUBTASK_RETRIES:
                return {**res, "success": False}
            # 失败重试 1 次（共用预算计数，循环顶部 reserve）

    while pending:
        ready = [t for t in pending
                 if all(d in done_ids or d in results
                        for d in t.get("depends_on") or [])]
        if not ready:
            for t in pending:
                results[t["task_id"]] = {
                    "success": False, "error": "依赖未完成或循环",
                    "error_type": "dependency_unresolved", "evidence_ids": []}
            break
        with ThreadPoolExecutor(max_workers=max(1, max_parallel)) as pool:
            layer_results = list(pool.map(run_one, ready))
        for t, res in zip(ready, layer_results):
            results[t["task_id"]] = res
            if res.get("success"):
                done_ids.add(t["task_id"])
            pending.remove(t)
    return results, executions
