"""评测运行脚本（S1）：题目元数据为主，轨迹评分，离线默认安全。

用法（仓库根目录）：
    python eval/run_eval.py [--questions dev.jsonl]
    python eval/run_eval.py --recalculate eval/results.json [--questions dev.jsonl]
    python -m eval.run_eval --recalculate records.jsonl --questions questions.jsonl --output-json audit.json
    python eval/run_eval.py --allow-network   # 显式授权 PubMed+VLM 出网

默认离线安全：use_pubmed=False、禁止 chart_read(VLM)/pubmed_search
真实调用；只有显式 --allow-pubmed/--allow-vlm/--allow-network 才放行。
普通产品入口默认不变（app.agent.run 默认 use_pubmed=True、offline=False）。

评分只读本次响应 trace（route/tools/retries/degradations），禁止为评分
再跑路由。引用分只认正文实际引用，候选片段不给分。error/partial/
refused/verified 互斥，error 占总分母。评测前核对 store count 与预期
chunk count 并记入 metrics；store 不可用时 loud stop，不跑假评测。

旧 Markdown 题库仍可跑（legacy_migration 兼容迁移，见 eval/scoring.py），
以便 B0/B1 用新规则重算；新题用 JSONL schema 自带元数据。
"""
import argparse
import inspect
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "eval") in sys.path:
    sys.path.remove(str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

from app.agent import run  # noqa: E402
from eval import scoring  # noqa: E402
from eval.evidence_audit import evidence_summary, local_quote_hits, prompt_indices  # noqa: E402
from eval.scoring import (  # noqa: E402
    LEGACY_SECONDARY_SOURCES,
    is_refusal,
    load_questions,
    normalize_question,
    parse_sources,
    recalculate_results,
    score_record,
    summarize_scores,
)

QUESTIONS_FILE = ROOT / "eval" / "test_questions.md"
RESULTS_JSON = ROOT / "eval" / "results.json"
RESULTS_MD = ROOT / "eval" / "results.md"
FROZEN_QUESTIONS_FILE = ROOT / "eval" / "datasets" / "test_questions_frozen.md"
FROZEN_RESULTS_JSON = ROOT / "eval" / "results_frozen.json"
FROZEN_RESULTS_MD = ROOT / "eval" / "results_frozen.md"

# 兼容旧 import；主逻辑已移到 scoring 的显式 legacy_migration 表
SECONDARY_SOURCES = LEGACY_SECONDARY_SOURCES
PLANNING_QUESTIONS = {"Q04", "Q12"}
EXTERNAL_QUESTIONS = {"R05"}


def parse_questions(path: Path) -> list:
    """加载题库：.jsonl 新 schema / .md 旧兼容迁移。"""
    return load_questions(path)


def expected_route(question) -> dict:
    """期望路由 flags。传题目 dict 时以 allowed_routes 元数据为准；
    传题号字符串时走显式 legacy_migration（旧测试/旧题兼容）。"""
    if isinstance(question, dict):
        q = normalize_question(question)
        allowed = q.get("allowed_routes") or []
    else:
        allowed = scoring._legacy_allowed_routes(str(question))
    route = {"task_type": "simple", "requires_planning": False,
             "requires_external_search": False, "requires_vision": False}
    for item in allowed:
        if isinstance(item, dict):
            route.update({k: v for k, v in item.items() if k in route})
            continue
        name = scoring._ROUTE_ALIASES.get(str(item), str(item))
        if name == "planning":
            route["requires_planning"] = True
            route["task_type"] = "complex"
        elif name == "vision":
            route["requires_vision"] = True
        elif name == "external_search":
            route["requires_external_search"] = True
    return route


def route_correct(actual: dict, expected: dict):
    if not actual:
        return None
    return all(actual.get(k) == v for k, v in expected.items())


def task_completion(answer_status: str, verify_failures=None):
    if answer_status == "verified":
        return "complete", []
    if answer_status == "partial":
        return "partial", [f.get("subtask_id", "") for f in (verify_failures or [])]
    return "incomplete", []


def expected_tool_path(route: dict) -> str:
    if not route:
        return "unknown"
    if route.get("requires_planning"):
        return "planner+executor"
    if route.get("requires_external_search"):
        return "pubmed_search"
    if route.get("requires_vision"):
        return "chart_locate/chart_read"
    return "local_search"


def citation_hit(citations: list, expected_file: str, expected_pages: list) -> bool:
    """实际引用列表里是否包含预期来源。调用方须传 actual_citations，
    传候选列表会重演旧口径错误。"""
    if not expected_file or not expected_pages:
        return False
    for c in citations or []:
        try:
            page = int(c.get("page", -1))
        except (TypeError, ValueError):
            continue
        if (c.get("source") or c.get("file")) == expected_file and page in expected_pages:
            return True
    return False


def citation_status(citations: list, expected_sources: list):
    per_source = []
    for src in expected_sources or []:
        hit = citation_hit(citations, src["file"], src["pages"])
        per_source.append({"file": src["file"], "pages": src["pages"], "hit": hit})
    hits = sum(1 for s in per_source if s["hit"])
    if not per_source or hits == 0:
        return "miss", per_source
    if hits == len(per_source):
        return "full", per_source
    return "partial", per_source


def _local_page_hits(facts, result, score):
    """按事实比较候选页、生成本次草稿的页、正文引用页。只诊断页码，不计分。"""
    chunks = result.get("candidate_chunks")
    indices = prompt_indices(result)
    if indices is None:
        return None  # 旧记录、PubMed 或生成失败，无法确定本地上下文
    candidates = [scoring._citation_key(c) for c in chunks]
    prompt = [candidates[i] for i in indices]
    return [
        {"id": fact.get("id"),
         "retrieved": scoring._fact_evidence_covered(fact, candidates),
         "in_prompt": scoring._fact_evidence_covered(fact, prompt),
         "cited": judgment["evidence_covered"]}
        for fact, judgment in zip(facts, score["required_facts"])
    ]


def evaluate_result(q: dict, result: dict, route: dict = None,
                    elapsed: float = None) -> dict:
    """一次响应 -> 评测记录。route/elapsed 旧参数仅作显式注入兼容；
    主路径从 result.trace 读本次轨迹，绝不重跑路由。"""
    q = normalize_question(q)
    result = dict(result or {})
    trace = dict(result.get("trace") or {})
    if route and not trace.get("route"):
        trace["route"] = route
        trace["route_source"] = "explicit_argument_legacy"
    result["trace"] = trace
    score = score_record(q, result)
    status = score["status"]
    actual = score["actual_citations"]
    cit_status, per_source = citation_status(actual, q.get("expected_sources", []))
    if score["citation_status"] != "none":
        cit_status = score["citation_status"]
    exp_route = expected_route(q)
    actual_route = trace.get("route") or {}
    completion, failed_subtasks = None, []
    if exp_route.get("requires_planning") or trace.get("subtasks"):
        completion, failed_subtasks = task_completion(
            status, result.get("verify_failures") or [])
    if elapsed is None:
        elapsed = trace.get("elapsed_seconds")
        if elapsed is None and trace.get("elapsed_ms") is not None:
            elapsed = trace["elapsed_ms"] / 1000
    return {
        "id": q["id"],
        "legacy_id": q["legacy_id"],
        "section": q.get("section", "original"),
        "primary_type": q.get("primary_type", ""),
        "type": q.get("type", ""),
        "answerable": q["answerable"],
        "question": q["question"],
        "expected_answer": q.get("expected_answer", ""),
        "expected_source": q.get("expected_source", ""),
        "expected_sources": q.get("expected_sources", []),
        "required_facts": q.get("required_facts", []),
        "allowed_routes": q.get("allowed_routes", []),
        "required_tools": q.get("required_tools", []),
        "forbidden_tools": q.get("forbidden_tools", []),
        "refusal_reason": q.get("refusal_reason", ""),
        "refuse_reason": q.get("refuse_reason", ""),
        "similarity_group": q.get("similarity_group", ""),
        "source_papers": q.get("source_papers", []),
        "metadata_source": q.get("metadata_source", "metadata"),
        "answer": result.get("answer", ""),
        "verified": status == "verified",
        "answer_status": status,
        "status": status,
        "refused": status == "refused",
        "citation_hit": cit_status == "full",
        "citation_status": cit_status,
        "citation_sources": per_source,
        "verify_failures": result.get("verify_failures") or [],
        "actual_citations": actual,
        "candidate_citations": result.get("candidate_citations") or [],
        "candidate_chunks": result.get("candidate_chunks") or [],
        "local_page_hits": _local_page_hits(q["required_facts"], result, score),
        "local_quote_hits": local_quote_hits(q, result, score),
        # citations 兼容字段 = 实际引用
        "citations": actual,
        "route": actual_route,
        "route_correct": score["route_correct"],
        "expected_route": exp_route,
        "task_completion": completion,
        "failed_subtasks": failed_subtasks,
        "tool_path": expected_tool_path(actual_route) if actual_route else "unknown",
        "executed_tools": score["executed_tools"],
        "blocked_tools": score["blocked_tools"],
        "trace": trace,
        "score": score,
        "elapsed_seconds": round(elapsed, 3) if elapsed is not None else None,
        "error": score["error_reason"] if status == "error" else "",
        "error_code": result.get("error_code") or trace.get("error_code") or "",
    }


def _record_status(record):
    score = record.get("score") or {}
    if score.get("status") in scoring.STATUSES:
        return score["status"]
    if record.get("error"):
        return "error"
    if record.get("answer_status") in scoring.STATUSES:
        return record["answer_status"]
    if record.get("refused"):
        return "refused"
    return "verified"


def _record_answerable(record):
    if "answerable" in record:
        return bool(record["answerable"])
    return record.get("type") != "应拒答"


def router_summary(records: list) -> dict:
    judged = [r for r in records if r.get("route_correct") is not None]
    correct = [r for r in judged if r["route_correct"]]
    return {
        "total": len(judged),
        "correct": len(correct),
        "accuracy": round(len(correct) / len(judged), 4) if judged else 0.0,
        "wrong_ids": [r["id"] for r in judged if not r["route_correct"]],
    }


def planning_summary(records: list) -> dict:
    planning = [r for r in records if r.get("task_completion") is not None]
    return {
        "total": len(planning),
        "complete": len([r for r in planning if r["task_completion"] == "complete"]),
        "partial": len([r for r in planning if r["task_completion"] == "partial"]),
        "incomplete": len([r for r in planning if r["task_completion"] == "incomplete"]),
        "partial_ids": [r["id"] for r in planning if r["task_completion"] == "partial"],
        "incomplete_ids": [r["id"] for r in planning if r["task_completion"] == "incomplete"],
    }


def vlm_summary(records: list) -> dict:
    fig = [r for r in records if r.get("section") == "figure"]
    answered = [r for r in fig if _record_status(r) in ("verified", "partial")]
    hits = [r for r in answered if r.get("citation_hit")]
    routed = [r for r in fig if (r.get("route") or {}).get("requires_vision")]
    return {
        "total": len(fig),
        "answered": len(answered),
        "citation_hits": len(hits),
        "citation_accuracy": round(len(hits) / len(answered), 4) if answered else 0.0,
        "vision_routed": len(routed),
        "vision_routing_rate": round(len(routed) / len(fig), 4) if fig else 0.0,
    }


def multiturn_summary(records: list) -> dict:
    mt = [r for r in records if r.get("section") == "multiturn"]
    by_seq = {}
    for r in mt:
        by_seq.setdefault(r["id"].split("-T")[0], []).append(r)
    sequences = {}
    for seq_id, turns in by_seq.items():
        answered = [t for t in turns if _record_status(t) in ("verified", "partial")]
        sequences[seq_id] = {
            "turns": len(turns),
            "answered": len(answered),
            "citation_hits": len([t for t in answered if t.get("citation_hit")]),
            "turn_ids": [t["id"] for t in turns],
        }
    return {"total_turns": len(mt), "sequences": sequences}


def timing_summary(records: list) -> dict:
    timed = [r for r in records if r.get("elapsed_seconds") is not None]
    total = round(sum(r["elapsed_seconds"] for r in timed), 1)
    slowest = sorted(timed, key=lambda r: r["elapsed_seconds"], reverse=True)[:3]
    return {
        "total_seconds": total,
        "mean_seconds": round(total / len(timed), 1) if timed else 0.0,
        "slowest": [{"id": r["id"], "seconds": r["elapsed_seconds"]} for r in slowest],
    }


def section_summary(records: list) -> dict:
    """分节汇总（新口径）：error 占总分母；citation_accuracy 分母为
    可回答题总数（拒答/error 不再被剔除抬高数字）。"""
    total = len(records)
    statuses = [_record_status(r) for r in records]
    answerable = [r for r in records if _record_answerable(r)]
    should_refuse = [r for r in records if not _record_answerable(r)]
    answered_answerable = [r for r in answerable
                           if _record_status(r) in ("verified", "partial")]
    hits = [r for r in answered_answerable if r.get("citation_hit")]
    correct_refusals = [r for r in should_refuse if _record_status(r) == "refused"]
    fabrication = len([r for r in should_refuse
                       if _record_status(r) in ("verified", "partial")])
    return {
        "total": total,
        "status_counts": {s: statuses.count(s) for s in scoring.STATUSES},
        "answered": len([s for s in statuses if s in ("verified", "partial")]),
        "refused": statuses.count("refused"),
        "errors": statuses.count("error"),
        "answerable_total": len(answerable),
        "answerable_answered": len(answered_answerable),
        "should_refuse_total": len(should_refuse),
        "should_refuse_correct": len(correct_refusals),
        "fabrication_count": fabrication,
        "citation_hits": len(hits),
        "citation_accuracy": round(len(hits) / len(answerable), 4) if answerable else 0.0,
    }


def _table_lines(records: list) -> list:
    lines = ["| 题号 | 类型 | 状态 | 实际引用 | 回答摘要 |",
             "| --- | --- | --- | --- | --- |"]
    for r in records:
        brief = (r.get("answer") or "").replace("\n", " ").replace("|", "｜")[:60]
        lines.append(
            f"| {r['id']} | {r.get('type', '')} | {_record_status(r)} | "
            f"{r.get('citation_status', '')} | {brief} |")
    return lines


MULTITURN_SEQUENCES = [
    {
        "id": "MT01",
        "title": "Fujita 2023 多轮追问",
        "turns": [
            {
                "question": "Fujita 2023 研究纳入多少名认知正常者，随访多久，总访视多少次？",
                "type": "可回答",
                "expected_answer": "纳入 653 名认知正常者，平均随访 11.5 年，总访视 7915 次。",
                "expected_source": "2023-fujita-brain-volume-aging.pdf p.1、p.4",
            },
            {
                "question": "那么这项研究的总访视次数是多少？",
                "type": "可回答",
                "expected_answer": "总访视 7,915 次。",
                "expected_source": "2023-fujita-brain-volume-aging.pdf p.1、p.4",
            },
        ],
    },
]


def _call_run(run_fn, question, history=None, use_pubmed=False, offline=True,
              allowed_tools=None, forbidden_tools=None):
    """按 run_fn 签名传参（生产 run 支持全部；旧假函数只传它认的）。"""
    kwargs = {"history": history, "use_pubmed": use_pubmed, "offline": offline,
              "allowed_tools": allowed_tools, "forbidden_tools": forbidden_tools}
    try:
        params = inspect.signature(run_fn).parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
    except (TypeError, ValueError):
        pass
    return run_fn(question, **kwargs)


def run_sequence(seq: dict, run_fn, router_fn=None, offline: bool = True,
                 forbidden_tools=None) -> list:
    """多轮序列。router_fn 已废弃且不会被调用——评分只读本次 trace。"""
    history = []
    records = []
    for i, turn in enumerate(seq["turns"], 1):
        q = normalize_question({
            "id": f"{seq['id']}-T{i}", "legacy_id": f"{seq['id']}-T{i}",
            "section": "multiturn", "type": turn.get("type", "可回答"),
            "question": turn["question"],
            "expected_answer": turn.get("expected_answer", ""),
            "expected_source": turn.get("expected_source", ""),
            "refuse_reason": turn.get("refuse_reason", ""),
            "metadata_source": "legacy_migration",
        })
        t0 = time.time()
        try:
            result = _call_run(run_fn, turn["question"], history=history,
                               use_pubmed=False, offline=offline,
                               forbidden_tools=forbidden_tools or ["pubmed_search", "chart_read"])
            error = ""
        except Exception as e:
            result = {"answer": "", "verified": False, "answer_status": "error",
                      "actual_citations": [], "candidate_citations": [],
                      "candidate_chunks": [], "citations": [],
                      "verify_failures": [], "trace": {}, "error": str(e)}
            error = str(e)
        rec = evaluate_result(q, result, elapsed=time.time() - t0)
        if error and not rec["error"]:
            rec["error"] = error
        records.append(rec)
        history.append({"role": "user", "content": turn["question"]})
        history.append({"role": "assistant", "content": rec["answer"]})
    return records


def _store_preflight(expected_chunk_count=None) -> dict:
    """评测前 store 核对（离线）：count/预期/版本。不可用由 main loud stop。"""
    from app.rag import get_store_status

    return get_store_status(expected_chunk_count)


def align_records(rows, questions):
    """按本轮主 ID 对齐，不借用历史别名填补缺失记录。"""
    if not questions:
        raise ValueError("重放逐题 JSONL 需要 --questions 指定完整题库")
    bank = {q["id"]: q for q in questions}
    if len(bank) != len(questions) or not all(bank):
        raise ValueError("题库 ID 缺失或重复")
    records = {}
    for row in rows:
        qid = str(row.get("id") or "")
        if qid not in bank or qid in records:
            raise ValueError(f"逐题记录 ID 未知或重复 {qid!r}")
        if "question" in row and row["question"] != bank[qid]["question"]:
            raise ValueError(f"题干不一致 {qid!r}")
        result = dict(row.get("result", row) or {})
        if row.get("error"):
            result["error"] = row["error"]
        records[qid] = result
    return records


def _replay_jsonl(text, questions):
    records = align_records((json.loads(s) for s in text.splitlines() if s.strip()), questions)
    replayed = [evaluate_result(q, records.get(q["id"], {"error": "missing_record"}))
                for q in questions]
    scores = [r["score"] for r in replayed]
    return {"records": replayed, "scores": scores, "metrics": summarize_scores(scores, questions),
            "evidence_summary": evidence_summary(replayed)}


def recalculate_file(input_path, questions_file=None, output_path=None) -> dict:
    """离线重算旧 JSON 或逐行 {id, question, result}。仅在评分之后附加诊断。"""
    questions = load_questions(questions_file) if questions_file else None
    path = Path(input_path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        out = _replay_jsonl(text, questions)
    else:
        out = recalculate_results(json.loads(text), questions)
    if output_path:
        Path(output_path).write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main(frozen: bool = False, questions_file=None, allow_network: bool = False,
         allow_pubmed: bool = False, allow_vlm: bool = False,
         expected_chunk_count=None, output_json=None, output_md=None,
         run_fn=None, allow_frozen_acceptance: bool = False):
    if frozen and not allow_frozen_acceptance:
        raise RuntimeError(
            "冻结集只在正式阶段验收时运行；S1 不打开旧/新冻结题调参。"
            "确属验收时须显式传 allow_frozen_acceptance=True / "
            "--allow-frozen-acceptance。")
    questions_path = Path(questions_file) if questions_file else (
        FROZEN_QUESTIONS_FILE if frozen else QUESTIONS_FILE)
    results_json = Path(output_json) if output_json else (
        FROZEN_RESULTS_JSON if frozen else RESULTS_JSON)
    results_md = Path(output_md) if output_md else (
        FROZEN_RESULTS_MD if frozen else RESULTS_MD)
    run_fn = run_fn or run

    store = _store_preflight(expected_chunk_count)
    if store.get("status") != "ok":
        raise RuntimeError(
            "评测 store preflight 失败，停止评测（不跑假评测）："
            f"error_code={store.get('error_code')} store_count={store.get('store_count')} "
            f"expected_chunk_count={store.get('expected_chunk_count')} "
            f"error={store.get('error', '')}")

    questions = parse_questions(questions_path)
    print(f"共加载 {len(questions)} 道题，store_count={store.get('store_count')}，开始评测……")
    allow_pubmed = allow_pubmed or allow_network
    allow_vlm = allow_vlm or allow_network
    offline = not (allow_pubmed or allow_vlm)
    records = []
    t0 = time.time()
    for idx, q in enumerate(questions, 1):
        print(f"[{idx}/{len(questions)}] {q['id']}：{q['question']}")
        forbidden = list(q.get("forbidden_tools") or [])
        if not allow_pubmed and "pubmed_search" not in forbidden:
            forbidden.append("pubmed_search")
        if not allow_vlm and "chart_read" not in forbidden:
            forbidden.append("chart_read")
        t1 = time.time()
        try:
            result = _call_run(
                run_fn, q["question"], history=None,
                use_pubmed=allow_pubmed, offline=offline,
                allowed_tools=q.get("allowed_tools"), forbidden_tools=forbidden)
        except Exception as e:
            result = {"answer": "", "verified": False, "answer_status": "error",
                      "actual_citations": [], "candidate_citations": [],
                      "candidate_chunks": [], "citations": [],
                      "verify_failures": [], "trace": {}, "error": str(e),
                      "error_code": getattr(e, "error_code", "run_error")}
            print(f"    运行出错：{e}")
        rec = evaluate_result(q, result, elapsed=time.time() - t1)
        records.append(rec)
        print(f"    状态：{rec['status']}，实际引用：{rec['citation_status']}，"
              f"路由：{rec['route_correct']}")

    # 多轮序列只属于旧开发集；JSONL/冻结/自定义题库不混入
    if not frozen and questions_file is None:
        for seq in MULTITURN_SEQUENCES:
            seq_records = run_sequence(
                seq, run_fn, offline=offline,
                forbidden_tools=([] if allow_network else ["pubmed_search", "chart_read"]))
            records.extend(seq_records)
    elapsed = time.time() - t0

    single_records = [r for r in records if r["section"] != "multiturn"]
    scores = [r["score"] for r in single_records]
    metrics = summarize_scores(scores, questions)
    metrics.update({
        "store_count": store.get("store_count"),
        "expected_chunk_count": store.get("expected_chunk_count"),
        "index_version": store.get("index_version"),
        "offline": offline,
        "allow_pubmed": allow_pubmed,
        "allow_vlm": allow_vlm,
        "elapsed_seconds": round(elapsed, 1),
    })
    summary = section_summary(records)
    summary["elapsed_seconds"] = round(elapsed, 1)
    summary["original"] = section_summary(
        [r for r in records if r["section"] == "original"])
    summary["figure"] = section_summary(
        [r for r in records if r["section"] == "figure"])
    summary["router"] = router_summary(records)
    summary["planning"] = planning_summary(records)
    summary["vlm"] = vlm_summary(records)
    summary["multiturn"] = multiturn_summary(records)
    summary["timing"] = timing_summary(records)
    summary["evidence_summary"] = evidence_summary(single_records)
    summary["metrics"] = metrics

    results_json.write_text(
        json.dumps({"summary": summary, "metrics": metrics, "records": records},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")

    counts = metrics["status_counts"]
    lines = [
        "# 评测结果（S1 基线口径）",
        "",
        f"题数：{metrics['total']}（单轮）+ 多轮 {summary['multiturn']['total_turns']} 轮；"
        f"用时 {elapsed:.1f} 秒",
        f"store_count：{metrics['store_count']}；expected_chunk_count："
        f"{metrics['expected_chunk_count']}；index_version：{metrics['index_version']}",
        f"离线：offline={offline}，allow_pubmed={allow_pubmed}，allow_vlm={allow_vlm}",
        "",
        "## 新指标（error 占总分母）",
        "",
        f"- 状态：verified {counts['verified']} / partial {counts['partial']} / "
        f"refused {counts['refused']} / error {counts['error']}（总 {metrics['total']}）",
        f"- 正文实际引用配对召回：{metrics['citation_pair_recall']}",
        f"- 必答事实覆盖（可判定部分）：{metrics['fact_coverage']}；"
        f"needs_review {metrics['needs_review_count']} 题",
        f"- 拒答正确：{metrics['should_refuse_correct']}/{metrics['should_refuse_total']}；"
        f"编造 {metrics['fabrication_count']} 次",
        f"- 路由正确：{metrics['route_correct']}/{metrics['route_total']}",
        f"- 禁用工具实际执行违规：{metrics['forbidden_tool_violations']}；"
        f"拦截尝试 {metrics['blocked_tool_attempts']}",
        f"- 子任务不完整：{metrics['subtask_incomplete_count']} 题；"
        f"fully_correct {metrics['fully_correct_count']}/{metrics['total']}",
        "",
        "## 逐题表",
        "",
        *_table_lines(records),
        "",
        "## 说明",
        "",
        "- 引用分只认正文实际引用；候选片段（candidate_chunks）不给分。",
        "- 内容事实无法确定性判定的题标 needs_review，不计 fully_correct。",
        "- 完整记录见 results.json（score/trace/actual/candidate 分离）。",
        "",
    ]
    results_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"评测完成：{counts}，结果写入 {results_json} / {results_md}")
    return {"summary": summary, "metrics": metrics, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedEvidence 评测（S1）")
    parser.add_argument("--frozen", action="store_true", help="跑冻结集（阶段验收）")
    parser.add_argument("--allow-frozen-acceptance", action="store_true",
                        help="显式确认本次为正式冻结验收（S1 默认拒绝打开冻结题）")
    parser.add_argument("--questions", default=None, help="题库文件（.jsonl 新 schema / .md 旧）")
    parser.add_argument("--allow-network", action="store_true",
                        help="显式授权 PubMed+VLM 出网（默认离线禁止）")
    parser.add_argument("--allow-pubmed", action="store_true", help="显式授权 PubMed")
    parser.add_argument("--allow-vlm", action="store_true", help="显式授权 VLM 读图")
    parser.add_argument("--expected-chunk-count", type=int, default=None)
    parser.add_argument("--recalculate", default=None,
                        help="离线重算 JSON 或逐题 JSONL（须配 --questions），不跑 agent")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--capture-replay", action="store_true",
                        help="真实串行评测时附带查询和草稿，仍会调用回答模型")
    args = parser.parse_args()
    if args.capture_replay and (args.recalculate or not args.questions):
        parser.error("采集需要 --questions 明确指定题库，不能与 --recalculate 合用")
    if args.recalculate:
        out = recalculate_file(args.recalculate, args.questions, args.output_json)
        print(json.dumps(out["metrics"], ensure_ascii=False, indent=2))
    else:
        run_fn = None
        if args.capture_replay:
            from eval.replay import record_run
            run_fn = record_run
            folder = ROOT / "eval" / ".replay"
            folder.mkdir(exist_ok=True)
            name = folder / f"run-{time.time_ns()}"
            args.output_json = args.output_json or name.with_suffix(".json")
            args.output_md = args.output_md or name.with_suffix(".md")
        main(frozen=args.frozen, questions_file=args.questions,
             run_fn=run_fn,
             allow_network=args.allow_network, allow_pubmed=args.allow_pubmed,
             allow_vlm=args.allow_vlm,
             expected_chunk_count=args.expected_chunk_count,
             output_json=args.output_json, output_md=args.output_md,
             allow_frozen_acceptance=args.allow_frozen_acceptance)
