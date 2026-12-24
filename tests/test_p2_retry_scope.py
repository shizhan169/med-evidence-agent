"""Synthetic P2 regression tests for request-local evidence and claim IDs."""

import json

import pytest

from app import agent, p2_verify as p2, rag


LINDEN = {
    "source": "2011-linden-study.pdf", "page": 7, "chunk_id": "linden-7",
    "text": "The Linden study enrolled 318 participants.",
}
MARSH = {
    "source": "2019-marsh-study.pdf", "page": 12, "chunk_id": "marsh-12",
    "text": "The Marsh study enrolled 427 participants.",
}


@pytest.fixture(autouse=True)
def p2_settings(monkeypatch):
    monkeypatch.setenv("MEDEV_P2", "on")
    monkeypatch.setenv("MEDEV_P2_VERIFY", "on")
    monkeypatch.setenv("MEDEV_P2_STRUCTURED", "on")
    monkeypatch.setenv("MEDEV_P2_REFILL", "off")


def _draft(chunk, author, count, eid="E1"):
    # Each independent generation starts its local numbering at c1.
    claim = {"claim_id": "c1", "text": f"{author} 研究纳入 {count} 人。",
             "object": f"{author} study", "metric": "participants",
             "value": count, "unit": "人", "quote": chunk["text"],
             "evidence_ids": [eid]}
    return json.dumps({"fields": [
        {"field": "sample_size", "doc_id": chunk["source"],
         "status": "answered", "claims": [claim]},
    ], "background": [], "refusal": False}, ensure_ascii=False)


def _state():
    return {"query": "研究样本量是多少？", "chunks": [dict(LINDEN), dict(MARSH)],
            "subtasks": [], "history": [], "pubmed_results": [],
            "degradations": [], "retries": 0}


def test_preserved_claim_uses_original_source_when_e1_is_reassigned():
    query = "Linden 2011 和 Marsh 2019 的样本量分别是多少？"
    first = p2.process_draft(
        _draft(LINDEN, "Linden", 318), query=query, subtasks=[],
        sent=p2.build_sent_evidence([LINDEN]))
    assert first["status"] == "partial"
    second = p2.process_draft(
        _draft(MARSH, "Marsh", 427), query=query, subtasks=[],
        sent=p2.build_sent_evidence([MARSH]), preserved_claims=first["claims"])

    assert second["status"] == "verified"
    claims = second["claims"]
    mapping = second["citation_mapping"]
    assert len(claims) == len(mapping) == 2
    by_id = {row["claim_id"]: row["citations"] for row in mapping}
    assert len(by_id) == len({c["claim_id"] for c in claims}) == 2
    assert {c["doc_id"] for c in claims} == {LINDEN["source"], MARSH["source"]}
    for chunk in (LINDEN, MARSH):
        claim = next(c for c in claims if c["doc_id"] == chunk["source"])
        assert by_id[claim["claim_id"]] == [
            {"source": chunk["source"], "page": chunk["page"]}]
        assert second["final"].count(chunk["source"]) == 1
    assert second["render_check"]["ok"]


def _assert_unseen_claim_blocked(state):
    # Disable another generation so this assertion checks the current draft.
    out = agent.verifier_node({**state, "retries": agent.MAX_RETRIES})
    assert out["answer_status"] == "refused"
    assert not out["p2_result"]["actual_citations"]
    assert "427" not in out["final"] and MARSH["source"] not in out["final"]


def _assert_visible_claim_accepted(state, draft):
    out = agent.verifier_node({**state, "draft": draft, "retries": agent.MAX_RETRIES})
    assert out["answer_status"] == "verified"
    assert out["p2_result"]["actual_citations"] == [
        {"source": LINDEN["source"], "page": LINDEN["page"]}]


def test_timeout_rebuilds_structured_instructions_and_sent_pool(monkeypatch):
    monkeypatch.setenv("MEDEV_ANSWERER_TIMEOUT_RETRY", "on")
    monkeypatch.setenv("MEDEV_CONTEXT_BUDGET_CHARS", "12000")
    prompts, budgets, instruction_sources = [], [], []
    original_instruction = p2.structured_instruction

    def instruction(units, sent, *args, **kwargs):
        # The compact instruction need not spell out every file name.
        instruction_sources.append([e["doc_id"] for e in sent])
        return original_instruction(units, sent, *args, **kwargs)

    def allocate(chunks, max_chars, query):
        budgets.append(max_chars)
        return (chunks if max_chars >= 12000 else chunks[:1]), None

    def answer(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise TimeoutError("synthetic timeout")
        return _draft(MARSH, "Marsh", 427, eid="E2")

    monkeypatch.setattr(rag, "apply_context_budget_with_report", allocate)
    monkeypatch.setattr(p2, "structured_instruction", instruction)
    monkeypatch.setattr(agent, "_call_llm", answer)
    state = _state()
    state.update(agent.answerer_node(state))
    assert len(prompts) == 2 and budgets[-1] < budgets[0]
    assert MARSH["source"] in prompts[0] and MARSH["text"] in prompts[0]
    assert LINDEN["text"] in prompts[1] and MARSH["text"] not in prompts[1]
    assert MARSH["source"] not in prompts[1]
    assert instruction_sources[-1] == [LINDEN["source"]]
    assert [(e["evidence_id"], e["doc_id"]) for e in state["p2_sent_evidence"]] == [
        ("E1", LINDEN["source"])]
    _assert_unseen_claim_blocked(state)
    _assert_visible_claim_accepted(state, _draft(LINDEN, "Linden", 318))


def test_free_text_mode_verifies_only_the_evidence_in_the_prompt(monkeypatch):
    monkeypatch.setenv("MEDEV_P2_STRUCTURED", "off")
    monkeypatch.setattr(rag, "apply_context_budget_with_report",
                        lambda chunks, max_chars, query: (chunks[:1], None))
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return "Marsh 研究纳入 427 人 [来源：2019-marsh-study.pdf p.12]。"

    monkeypatch.setattr(agent, "_call_llm", answer)
    state = _state()
    state.update(agent.answerer_node(state))
    assert len(prompts) == 1 and LINDEN["text"] in prompts[0]
    assert MARSH["source"] not in prompts[0]
    _assert_unseen_claim_blocked(state)
    assert [e["doc_id"] for e in state["p2_sent_evidence"]] == [LINDEN["source"]]
    _assert_visible_claim_accepted(
        state, "Linden 研究纳入 318 人 [来源：2011-linden-study.pdf p.7]。")


def test_explicit_empty_sent_pool_does_not_expose_candidates():
    state = _state()
    state.update(p2_sent_evidence=[], draft=_draft(MARSH, "Marsh", 427, eid="E2"))
    _assert_unseen_claim_blocked(state)
