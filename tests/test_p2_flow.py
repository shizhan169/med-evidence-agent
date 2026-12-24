"""P2 完整流程：直检/规划/图表/响应转换、补检只一次、开关回退。

同一批合成证据对照 P1 原流程（MEDEV_P2=off）与 P2：记录草稿、
逐条核查决定与最终答案（见 P2 验证报告生成脚本）。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.agent as agent
from tests.test_p2_verify import CHUNKS, claim

Q = "Alpha 2021 和 Beta 2023 两篇研究的样本量分别是多少？"


def _state(**overrides):
    state = {
        "query": Q, "chunks": list(CHUNKS), "draft": "", "final": "",
        "answer_status": "", "route": {"task_type": "simple"}, "plan": {},
        "subtasks": [], "tool_calls": [], "figure": {}, "error": "",
        "history": [], "history_summary": "", "retrieval_query": Q,
        "retries": 0, "retry": False, "verify_failures": [],
        "retry_target": "", "pubmed_results": [], "use_pubmed": False,
        "offline": True, "allowed_tools": None, "forbidden_tools": [],
        "error_code": "", "retrieval_status": "ok", "degradations": [],
        "evidence_pool": [], "gap_ledger": {"entries": {}},
    }
    state.update(overrides)
    return state


def _structured(claims_by_doc):
    fields = []
    for doc, claims in claims_by_doc:
        fields.append({"task_id": "", "field": "sample_size",
                       "doc_id": doc,
                       "status": "answered" if claims else "missing",
                       "missing_reason": "" if claims else "no_evidence",
                       "claims": claims})
    return json.dumps({"fields": fields, "background": [],
                       "refusal": False}, ensure_ascii=False)


ALPHA = claim()
BETA = claim(claim_id="c2", doc_id="2023-beta-brain.pdf",
             object="Beta cohort", value=860, text="Beta 队列纳入 860 人。",
             evidence_ids=["E3"], quote="included 860 participants")


def test_direct_flow_structured_prompt_and_render(monkeypatch):
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return _structured([("2021-alpha-brain.pdf", [ALPHA]),
                            ("2023-beta-brain.pdf", [BETA])])

    monkeypatch.setattr(agent, "_call_llm", fake_llm)
    state = _state()
    out = agent.answerer_node(state)
    assert "E1" in prompts[0] and "evidence_ids" in prompts[0]
    state.update(out)
    result = agent.verifier_node(state)
    assert result["answer_status"] == "verified"
    assert "[来源：2021-alpha-brain.pdf p.3]" in result["final"]
    assert "[来源：2023-beta-brain.pdf p.5]" in result["final"]
    assert result["p2_result"]["render_check"]["ok"]
    assert result["p2_result"]["decisions"]


def test_p2_off_reproduces_legacy_flow(monkeypatch):
    monkeypatch.setenv("MEDEV_P2", "off")
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return ("Alpha 队列纳入 1240 人 [来源：2021-alpha-brain.pdf p.3]。"
                "Beta 队列纳入 860 人 [来源：2023-beta-brain.pdf p.5]。")

    monkeypatch.setattr(agent, "_call_llm", fake_llm)
    state = _state()
    out = agent.answerer_node(state)
    assert "evidence_ids" not in prompts[0]
    state.update(out)
    result = agent.verifier_node(state)
    assert result["answer_status"] == "verified"
    assert result["final"] == out["draft"]


def test_planning_flow_task_bound_claims(monkeypatch):
    subtasks = [
        {"task_id": "S1", "query": "Alpha 2021 样本量", "status": "completed",
         "evidence_ids": ["2021-alpha-brain.pdf p.3"], "result": "",
         "retry_count": 0},
        {"task_id": "S2", "query": "Beta 2023 样本量", "status": "completed",
         "evidence_ids": ["2023-beta-brain.pdf p.5"], "result": "",
         "retry_count": 0},
    ]
    a = dict(ALPHA, task_id="S1")
    b = dict(BETA, task_id="S2")
    monkeypatch.setattr(agent, "_call_llm",
                        lambda p: _structured(
                            [("2021-alpha-brain.pdf", [a]),
                             ("2023-beta-brain.pdf", [b])]))
    state = _state(subtasks=subtasks,
                   route={"task_type": "complex", "requires_planning": True})
    state.update(agent.answerer_node(state))
    result = agent.verifier_node(state)
    assert result["answer_status"] == "verified"


def test_chart_claim_and_response_conversion(monkeypatch):
    chunks = [{"source": "2023-beta-brain.pdf", "page": 9, "chunk_id": "b9",
               "text": "图注：Figure 2. Panel B shows hippocampal volume "
                       "in cm3 by age.\nVLM 读图：Panel B hippocampal "
                       "volume peaks at age 30 years."}]
    chart_claim = claim(
        field="figure", doc_id="2023-beta-brain.pdf", object="Figure 2",
        metric="hippocampal volume peak age", value=30, unit="岁",
        text="图 2 面板 B 中海马体积在 30 岁达到峰值。",
        evidence_ids=["E1"], quote="peaks at age 30 years",
        figure_no="2", panel="B")
    draft = json.dumps({"fields": [
        {"task_id": "", "field": "figure",
         "doc_id": "2023-beta-brain.pdf", "status": "answered",
         "claims": [chart_claim]}], "background": [], "refusal": False},
        ensure_ascii=False)
    monkeypatch.setattr(agent, "_call_llm", lambda p: draft)
    state = _state(query="Beta 2023 图 2 面板 B 海马体积几岁达到峰值？",
                   retrieval_query="Beta 2023 图 2 面板 B 海马体积几岁达到峰值？",
                   chunks=chunks,
                   figure={"paper": "2023-beta-brain.pdf", "page": 9,
                           "figure_no": "2", "caption": "Figure 2"})
    state.update(agent.answerer_node(state))
    result = agent.verifier_node(state)
    assert result["answer_status"] == "verified"
    state.update(result)
    resp = agent._to_response(state)
    assert resp["actual_citations"] == [
        {"source": "2023-beta-brain.pdf", "page": 9}]
    assert resp["trace"]["p2"]["render_check"]["ok"]


def test_refill_only_once_and_preserved_claims(monkeypatch):
    # 第一轮只有 Alpha 证据，Beta 缺失；账本未用过 → 补检一次并重答
    import app.rag as rag
    calls = {"search": 0}

    def fake_resolve(query):
        return [{"source": "2021-alpha-brain.pdf", "status": "resolved"},
                {"source": "2023-beta-brain.pdf", "status": "resolved"}]

    def fake_retrieve(doc, field, query):
        calls["search"] += 1
        if doc == "2023-beta-brain.pdf":
            return [CHUNKS[2]]
        return []

    monkeypatch.setattr(rag, "resolve_query_documents", fake_resolve)
    monkeypatch.setattr(rag, "retrieve_in_document", fake_retrieve)
    state = _state(chunks=[CHUNKS[0]])
    monkeypatch.setattr(agent, "_call_llm",
                        lambda p: _structured(
                            [("2021-alpha-brain.pdf", [ALPHA]),
                             ("2023-beta-brain.pdf", [])]))
    state.update(agent.answerer_node(state))
    result = agent.verifier_node(state)
    assert result["retry"] is True and result["retry_target"] == "answerer"
    assert calls["search"] >= 1
    ledger = result["gap_ledger"]["entries"]
    assert any("2023-beta-brain.pdf|sample_size" in k for k in ledger)
    state.update(result)
    # 第二轮：补检证据已进 chunks，模型只答 Beta；Alpha 已支持结论沿用
    beta2 = dict(BETA, evidence_ids=["E2"])
    monkeypatch.setattr(agent, "_call_llm",
                        lambda p: _structured(
                            [("2021-alpha-brain.pdf", []),
                             ("2023-beta-brain.pdf", [beta2])]))
    state.update(agent.answerer_node(state))
    result2 = agent.verifier_node(state)
    assert result2["answer_status"] == "verified"
    assert "1240" in result2["final"] and "860" in result2["final"]
    # 同一缺项不再二次补检：账本已占用时直接 partial
    state3 = _state(chunks=[CHUNKS[0]],
                    gap_ledger=result["gap_ledger"], retries=1)
    monkeypatch.setattr(agent, "_call_llm",
                        lambda p: _structured(
                            [("2021-alpha-brain.pdf", [ALPHA]),
                             ("2023-beta-brain.pdf", [])]))
    state3.update(agent.answerer_node(state3))
    before = calls["search"]
    result3 = agent.verifier_node(state3)
    assert result3["answer_status"] == "partial"
    assert calls["search"] == before
