"""S3 离线专项测试：全部 mock/规则，零云端调用。

覆盖计划书第 13 页必测反例（错论文、错数字、同页错图、只答半题、
工具成功无证据、规划读图丢来源、本地+PMID、重排不可用、预算用尽）
与 S3.1-S3.5 离线可验部分。真实 LLM/VLM/PubMed 成绩不在此列。
"""
import json
import threading
import time
from pathlib import Path

import pytest

from app import agent, rag
from app.s3_quality import (
    SharedBudget, chart_evidence, evidence_pool_from_pubmed, execute_plan,
    make_evidence, make_tool_execution, preserve_query_constraints,
    query_constraints, terminal_status, unit_present, validate_plan,
    verify_draft, verify_fact,
)
from eval import scoring

CHUNK = {"source": "2022-bethlehem-brain-charts.pdf", "page": 1,
         "text": "we aggregated 123,984 MRI scans from 101,457 human "
                 "participants between 115 days post-conception to 100 years",
         "chunk_id": "c1", "type": "text"}


# ---- S3.1 重排 max_length / 长候选截断 -----------------------------------

def test_reranker_constructed_with_max_length_512(monkeypatch):
    captured = {}

    class FakeCrossEncoder:
        def __init__(self, model, max_length=None):
            captured["model"] = model
            captured["max_length"] = max_length

    import sys
    import types
    fake_module = types.SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(rag, "_reranker", None)
    rag._get_reranker()
    assert captured["max_length"] == 512


def test_rerank_unavailable_falls_back_to_original_order(monkeypatch):
    monkeypatch.setattr(rag, "_reranker", False)
    chunks = [{"text": f"c{i}", "source": "a.pdf", "page": 1} for i in range(8)]
    assert rag._rerank("q", chunks, top_k=5) == chunks


def test_query_guard_preserves_figure_author_number():
    out = preserve_query_constraints(
        "Di Biase 2023 图 4 中 44% 的低估发生在几岁？",
        "At what age does the underestimation occur?")
    assert "Figure 4" in out and "Biase" in out and "44" in out


def test_query_guard_negation_loss_rejected():
    assert preserve_query_constraints(
        "偏离程度与注意力不集中是否相关？",
        "Is deviation related to inattention?") is None
    ok = preserve_query_constraints(
        "偏离程度与注意力不集中是否相关？",
        "Is deviation not related to inattention?")
    assert ok


def test_query_constraints_extract():
    cons = query_constraints("Fortin 2018 图 2 的 ComBat 校正了多少站点？")
    assert cons["figures"] == ["2"]
    assert "Fortin" in cons["authors"]


def test_translate_guard_applied(monkeypatch):
    out = rag.translate_query_to_english(
        "Bethlehem 2022 图 3 展示了什么？",
        llm_call=lambda p: "What does the figure show?")
    assert "Figure 3" in out and "Bethlehem" in out


# ---- S3.3 证据与工具契约 --------------------------------------------------

def test_evidence_contract_fields_and_compat():
    ev = make_evidence(CHUNK, subtask_id="S1", document_version="v3",
                       quote="123,984 MRI scans")
    for field in ("evidence_id", "document_version", "chunk_id", "page",
                  "quote_span", "figure_no", "crop", "pmid", "source_type",
                  "subtask_id", "source", "text"):
        assert field in ev
    assert ev["quote_span"]["start"] >= 0
    assert ev["source"] == CHUNK["source"]  # 旧字段兼容


def test_tool_success_without_evidence_not_completed():
    rec = make_tool_execution(task_id="S1", tool="local_search",
                              status="success", evidence_ids=[])
    assert rec["status"] == "insufficient_evidence"
    rec2 = make_tool_execution(task_id="S1", tool="local_search",
                               status="success", evidence_ids=["ev-1"])
    assert rec2["status"] == "success"
    for field in ("task_id", "tool", "request_summary", "elapsed_ms",
                  "attempts", "status", "evidence_ids", "error_type"):
        assert field in rec2


def test_pubmed_fixed_sample_evidence_pool():
    pool = evidence_pool_from_pubmed(
        [{"pmid": "38395541", "title": "T", "abstract": "A"}], subtask_id="S2")
    assert pool[0]["source_type"] == "pubmed"
    assert pool[0]["pmid"] == "38395541"
    assert pool[0]["subtask_id"] == "S2"


def test_chart_evidence_unified_pool():
    ev = chart_evidence({"source": "a.pdf", "page": 3, "figure_no": "4",
                         "reading": "peak at 5.9", "crop": [0, 0, 10, 10]})
    assert ev["source_type"] == "chart"
    assert ev["figure_no"] == "4" and ev["crop"] == [0, 0, 10, 10]


# ---- S3.4 核查反例 --------------------------------------------------------

def test_verify_draft_ok_and_wrong_number():
    ok = "共 123,984 次扫描 [来源：2022-bethlehem-brain-charts.pdf p.1]。"
    assert verify_draft(ok, [CHUNK]) == []
    bad = "共 999,999 次扫描 [来源：2022-bethlehem-brain-charts.pdf p.1]。"
    kinds = {f["kind"] for f in verify_draft(bad, [CHUNK])}
    assert "number_not_in_evidence" in kinds


def test_verify_draft_wrong_paper_and_wrong_page():
    bad = "共 123,984 次 [来源：2020-other-paper.pdf p.1]。"
    kinds = {f["kind"] for f in verify_draft(bad, [CHUNK])}
    assert "fabricated_citation" in kinds
    bad2 = "共 123,984 次 [来源：2022-bethlehem-brain-charts.pdf p.9]。"
    kinds2 = {f["kind"] for f in verify_draft(bad2, [CHUNK])}
    assert "fabricated_citation" in kinds2


def test_verify_draft_same_page_wrong_figure():
    caption = {"source": "a.pdf", "page": 3,
               "text": "Figure 3. Growth charts for cortical volume."}
    draft = "图 4 显示峰值在 5.9 岁 [来源：a.pdf p.3]。"
    kinds = {f["kind"] for f in verify_draft(draft, [caption])}
    assert "figure_mismatch" in kinds


def test_verify_fact_number_unit_figure():
    ev = make_evidence(CHUNK)
    pool = {ev["evidence_id"]: ev}
    fact = {"fact_id": "F1", "conclusion": "123,984 例扫描", "value": 123984,
            "unit": "次", "citation_ids": [ev["evidence_id"]]}
    assert verify_fact(fact, pool)["ok"]
    bad = {**fact, "value": 123985}
    assert not verify_fact(bad, pool)["ok"]
    missing = {**fact, "citation_ids": ["ev-nope"]}
    kinds = {f["kind"] for f in verify_fact(missing, pool)["failures"]}
    assert "citation_not_in_pool" in kinds


def test_unit_synonyms():
    assert unit_present("次", "123,984例扫描")
    assert unit_present("人", "653名受试者")
    assert unit_present("人/岁", "101,457名，100岁")
    assert not unit_present("次", "653名受试者")


def test_terminal_status_semantics():
    assert terminal_status(verified_subtasks={"S1", "S2"},
                           all_subtasks=["S1", "S2"], has_evidence=True) == ("verified", [])
    status, gaps = terminal_status(verified_subtasks={"S1"},
                                   all_subtasks=["S1", "S2"], has_evidence=True)
    assert status == "partial" and gaps == ["S2"]
    assert terminal_status(verified_subtasks=set(), all_subtasks=["S1"],
                           has_evidence=False)[0] == "refused"
    assert terminal_status(verified_subtasks=set(), all_subtasks=[],
                           has_evidence=False, dependency_error=True)[0] == "error"


def test_scorer_unit_synonym_false_negative_fixed():
    fact = {"id": "F1", "text": "123,984 次 MRI 扫描", "units": "次",
            "tolerance": "exact", "evidence_groups": []}
    assert scoring._fact_content_covered(fact, "共123,984例MRI扫描") is True
    fact2 = {"id": "F2", "text": "纳入 653 名健康对照", "units": "人",
             "tolerance": "exact", "evidence_groups": []}
    assert scoring._fact_content_covered(fact2, "纳入653名认知正常者") is True


def test_scorer_qualitative_false_negative_fixed():
    fact = {"id": "F1", "text": "横断面推算显著低估纵向实测变化率",
            "units": "qualitative", "evidence_groups": []}
    assert scoring._fact_content_covered(
        fact, "横断面推算的年龄相关变化率显著低于纵向实测，即系统性低估") is True
    fact2 = {"id": "F2", "text": "群体变化率对个体轨迹预测的改善很小",
             "units": "qualitative", "evidence_groups": []}
    assert scoring._fact_content_covered(
        fact2, "这种改善总体上很小") is True
    # 反向不得通过
    fact3 = {"id": "F3", "text": "偏离与多动相关、与注意力不集中不相关",
             "units": "qualitative", "evidence_groups": []}
    assert scoring._fact_content_covered(
        fact3, "偏离与注意力不集中相关") is False


def test_verifier_s3_switch_catches_wrong_number(monkeypatch):
    state = {
        "draft": "共 999,999 次扫描 [来源：2022-bethlehem-brain-charts.pdf p.1]。",
        "chunks": [CHUNK], "pubmed_results": [], "subtasks": [],
        "retries": 2, "history": [], "query": "多少扫描？",
    }
    monkeypatch.setenv("MEDEV_S3_QUALITY", "true")
    out = agent.verifier_node(state)
    assert out["answer_status"] == "refused"
    assert out["verify_failures"][0]["reason"] == "number_not_in_evidence"
    monkeypatch.setenv("MEDEV_S3_QUALITY", "false")
    out2 = agent.verifier_node(state)
    # P2 逐条核查已接管数字核查：S3 开关关仍拦截；回退须关 MEDEV_P2
    assert out2["answer_status"] == "refused"
    monkeypatch.setenv("MEDEV_P2", "off")
    out3 = agent.verifier_node(state)
    assert out3["answer_status"] == "verified"  # P2+S3 全关恢复旧行为


# ---- S3.5 规划与工具 ------------------------------------------------------

def test_validate_plan_cycle_params_budget():
    tasks = [
        {"task_id": "S1", "query": "a", "depends_on": ["S2"]},
        {"task_id": "S2", "query": "b", "depends_on": ["S1"]},
    ]
    assert any("循环" in e for e in validate_plan(tasks))
    bad_tool = [{"task_id": "S1", "query": "a", "tool": "nope"}]
    assert validate_plan(bad_tool, known_tools={"local_search"})
    many = [{"task_id": f"S{i}", "query": "x"} for i in range(6)]
    assert any("上限" in e for e in validate_plan(many))
    ok = [{"task_id": "S1", "query": "a", "tool": "local_search",
           "params": {"query": "a"}}]
    assert validate_plan(ok, known_tools={"local_search"}) == []


def test_execute_plan_parallel_order_and_dependency():
    events = []
    lock = threading.Lock()

    def runner(task):
        with lock:
            events.append(("start", task["task_id"], time.time()))
        time.sleep(0.05)
        with lock:
            events.append(("end", task["task_id"], time.time()))
        return {"success": True, "evidence_ids": [f"ev-{task['task_id']}"]}

    tasks = [
        {"task_id": "S1", "query": "a", "tool": "local_search"},
        {"task_id": "S2", "query": "b", "tool": "local_search"},
        {"task_id": "S3", "query": "c", "tool": "local_search",
         "depends_on": ["S1", "S2"]},
    ]
    results, executions = execute_plan(tasks, runner, max_parallel=2)
    assert all(r["success"] for r in results.values())
    starts = {tid: t for kind, tid, t in events if kind == "start"}
    ends = {tid: t for kind, tid, t in events if kind == "end"}
    assert starts["S3"] >= max(ends["S1"], ends["S2"])  # 依赖等待
    assert starts["S2"] < ends["S1"]  # 无依赖并行
    assert len(executions) == 3


def test_execute_plan_failure_retry_once_success_not_reexecuted():
    calls = {"S1": 0, "S2": 0}

    def runner(task):
        calls[task["task_id"]] += 1
        if task["task_id"] == "S2" and calls["S2"] == 1:
            return {"success": False, "error": "boom", "evidence_ids": []}
        return {"success": True, "evidence_ids": ["ev"]}

    tasks = [{"task_id": "S1", "query": "a", "tool": "local_search"},
             {"task_id": "S2", "query": "b", "tool": "local_search"}]
    results, _ = execute_plan(tasks, runner)
    assert results["S1"]["success"] and results["S2"]["success"]
    assert calls == {"S1": 1, "S2": 2}  # 成功项不重执行，失败重试 1 次
    # 局部重规划：已完成项复用
    calls2 = {"S1": 0, "S2": 0}

    def runner2(task):
        calls2[task["task_id"]] += 1
        return {"success": True, "evidence_ids": ["ev"]}

    results2, _ = execute_plan(
        [{**tasks[0], "status": "completed", "evidence_ids": ["ev-old"]},
         tasks[1]], runner2)
    assert calls2 == {"S1": 0, "S2": 1}
    assert results2["S1"].get("reused")


def test_execute_plan_budget_exhausted_and_no_evidence():
    budget = SharedBudget(tool_limit=2)
    tasks = [{"task_id": f"S{i}", "query": "x", "tool": "local_search"}
             for i in range(1, 4)]
    results, _ = execute_plan(
        tasks, lambda t: {"success": True, "evidence_ids": ["ev"]},
        budget=budget, max_parallel=1)
    assert budget.tool_calls == 2
    assert sum(1 for r in results.values() if r["success"]) == 2
    # 工具成功无证据 -> insufficient_evidence，不算完成
    results2, exec2 = execute_plan(
        [{"task_id": "S1", "query": "x", "tool": "local_search"}],
        lambda t: {"success": True, "evidence_ids": []})
    assert not results2["S1"]["success"]
    assert exec2[0]["status"] == "insufficient_evidence"
    # 重答预算共享计数上限 2
    b = SharedBudget()
    assert b.reserve_reanswer() and b.reserve_reanswer()
    assert not b.reserve_reanswer()


def test_planner_invalid_plan_falls_back(monkeypatch):
    raw = json.dumps({"goal": "g", "subtasks": [
        {"query": "a", "depends_on": ["S2"]},
        {"query": "b", "depends_on": ["S1"]}]})
    monkeypatch.setattr(agent, "_call_llm", lambda p: raw)
    out = agent.planner_node({"query": "比较两篇论文", "degradations": []})
    assert len(out["subtasks"]) == 1
    assert any(d["kind"] == "plan_invalid_fallback_single"
               for d in out["degradations"])


# ---- 路由/拒答离线规则对照（开发 50，不调用 LLM 分类） -------------------

def test_dev50_rule_route_offline_check():
    path = Path("eval/datasets/dev_v3.jsonl")
    questions = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(questions) == 50
    rule_decided = 0
    rule_correct = 0
    needs_llm = []
    for q in questions:
        route = agent._classify_by_rules(q["question"])
        if route is None:
            needs_llm.append(q["id"])
            continue
        rule_decided += 1
        dest = agent._route_after_router({"route": route, "use_pubmed": False})
        label = {"planner": "planner", "chart_read": "chart_read",
                 "retriever": "retriever", "pubmed": "pubmed"}[dest]
        if label in (q.get("allowed_routes") or []):
            rule_correct += 1
    # 规则能定的题里不得有明显错分流；其余列待真实 LLM 路由验收
    assert rule_decided >= 20
    assert rule_correct == rule_decided, (
        f"规则路由 {rule_correct}/{rule_decided}，需 LLM {needs_llm}")


def test_response_s3_evidence_only_actual_citations(monkeypatch):
    monkeypatch.setenv("MEDEV_S3_QUALITY", "true")
    result = {
        "final": "共 123,984 次 [来源：2022-bethlehem-brain-charts.pdf p.1]。",
        "answer_status": "verified", "chunks": [CHUNK,
            {"source": "other.pdf", "page": 2, "text": "unused"}],
        "pubmed_results": [], "tool_calls": [], "verify_failures": [],
        "evidence_pool": [chart_evidence(
            {"source": "a.pdf", "page": 3, "figure_no": "4",
             "reading": "peak"})],
    }
    resp = agent._to_response(result)
    sources = {(e["source"], e["source_type"]) for e in resp["evidence"]}
    assert ("2022-bethlehem-brain-charts.pdf", "local") in sources
    assert ("other.pdf", "local") not in sources  # 候选未引用不展示
    assert ("a.pdf", "chart") in sources
