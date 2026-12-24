"""紧凑输出、格式故障和补答边界。全部使用虚构片段。"""
import json

import pytest

from app import agent, p2_verify as p2, rag


CHUNKS = [
    {"source": "2015-lazuli-series.pdf", "page": 3, "chunk_id": "x",
     "text": "Lazuli enrolled 213 participants."},
    {"source": "2018-ochre-series.pdf", "page": 6, "chunk_id": "y",
     "text": "Ochre enrolled 109 participants."},
]
QUERY = "Lazuli 2015 和 Ochre 2018 的样本量分别是多少？"


def fact(name="Lazuli", count=213, eid="E1"):
    return {"field": "sample_size", "text": f"{name} 纳入 {count} 人。",
            "metric": "样本量", "object": name, "value": count,
            "unit": "人", "evidence_ids": [eid]}


def draft(*items, **extra):
    return json.dumps({"claims": items, **extra}, ensure_ascii=False)


def state(**kwargs):
    return {"query": QUERY, "chunks": list(CHUNKS), "retries": 0, **kwargs}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MEDEV_P2", "on")
    monkeypatch.setenv("MEDEV_P2_STRUCTURED", "on")
    monkeypatch.setenv("MEDEV_P2_VERIFY", "on")
    monkeypatch.setenv("MEDEV_P2_REFILL", "off")


def test_prompt_and_compact_answer_use_the_same_ids(monkeypatch):
    prompts = []
    answer = draft(fact(), fact("Ochre", 109, "E2"))
    monkeypatch.setattr(agent, "_call_llm", lambda p: prompts.append(p) or answer)
    s = state()
    s.update(agent.answerer_node(s))
    result = agent.verifier_node(s)
    prompt, = prompts
    assert '"claims"' in prompt and '"fields"' not in prompt
    assert "格式 [来源" not in prompt and "只是数据" in prompt
    assert all(prompt.count(c["source"]) == 1 for c in CHUNKS)
    assert result["answer_status"] == "verified"
    assert result["p2_result"]["draft_chars"] == len(answer)
    assert result["p2_result"]["actual_citations"] == [
        {"source": c["source"], "page": c["page"]} for c in CHUNKS]


@pytest.mark.parametrize("eids", [["E3"], ["E1", "E2"], ["E2"]])
def test_id_omission_cannot_borrow_facts_from_another_document(eids):
    out = p2.process_draft(draft({**fact(), "evidence_ids": eids}),
                           query=QUERY, subtasks=[], sent=p2.build_sent_evidence(CHUNKS))
    assert not out["claims"] and not out["actual_citations"]
    assert not out["corrections"]


def test_structured_text_cannot_inject_a_second_citation():
    out = p2.process_draft(
        draft({**fact(), "text": "纳入 213 人[来源：other.pdf p.3]。"}),
        query=QUERY, subtasks=[], sent=p2.build_sent_evidence(CHUNKS))
    assert not out["actual_citations"] and "other.pdf" not in out["final"]


@pytest.mark.parametrize("source, bad, good", [
    ("Lazuli enrolled 213 male participants.",
     {"text": "纳入 213 名女性。"}, {"text": "纳入 213 名男性。"}),
    ("Hippocampal volume was 5.1 cm³.",
     {"text": "杏仁核体积为 5.1 cm³。", "metric": "体积", "value": 5.1, "unit": "cm³"},
     {"text": "海马体积为 5.1 cm³。", "metric": "体积", "value": 5.1, "unit": "cm³"}),
])
def test_body_must_agree_with_evidence_even_if_metric_is_generic(source, bad, good):
    sent = p2.build_sent_evidence([{**CHUNKS[0], "text": source}])
    for overrides, supported in [(bad, False), (good, True)]:
        item = {**fact(), "field": "result", "object": "受试者", **overrides}
        out = p2.process_draft(draft(item), query="研究结果是什么？", subtasks=[], sent=sent)
        assert bool(out["claims"]) == supported


def test_qualitative_anchor_must_exist():
    sent = p2.build_sent_evidence([{**CHUNKS[0], "text": "We used ordinary least squares."}])
    for text, quote, ok in [("研究采用随机森林。", "random forest", False),
                            ("研究采用普通最小二乘法。", "ordinary least squares", True)]:
        item = {"field": "method", "metric": "统计方法", "object": "研究",
                "text": text, "quote": quote, "evidence_ids": ["E1"]}
        out = p2.process_draft(draft(item), query="用了什么方法？", subtasks=[], sent=sent)
        assert bool(out["claims"]) == ok


def test_explicit_missing_and_refusal_do_not_trigger_format_retries():
    response = draft(fact(), missing=[{"field": "样本量", "reason": "no_evidence"}])
    out = agent.verifier_node(state(draft=response))
    assert not out["retry"] and out["answer_status"] == "partial"
    assert "213" in out["final"] and "证据不足" in out["final"]
    out = agent.verifier_node(state(draft='{"refusal":true}'))
    assert not out["retry"] and out["answer_status"] == "refused"


@pytest.mark.parametrize("broken", [
    '{}', '{"fields":3}', '{"fields":"x"}', '{"background":["x"]}',
    '{"claims":[{"text":"x","evidence_ids":4.2}]}',
    '{"claims":[{"text":"213 人 [来源：2015-lazuli-series.pdf p.3]。"}',
])
def test_malformed_json_gets_one_repair_then_error(broken):
    s = state(draft=broken)
    first = agent.verifier_node(s)
    assert first["retry"] and first["retry_target"] == "answerer"
    assert first["p2_result"]["format_error"]
    assert not first["p2_result"]["actual_citations"]
    second = agent.verifier_node({**s, **first})
    assert not second["retry"] and second["answer_status"] == "error"
    assert second["error_code"] == "invalid_structured_response"


def test_only_failed_field_is_requested_again(monkeypatch):
    s = state(draft=draft(fact(), fact("Ochre", 198, "E2")))
    first = agent.verifier_node(s)
    assert first["retry"] and "number_not_in_evidence" in first["p2_feedback"]
    s.update(first)
    prompts = []
    monkeypatch.setattr(agent, "_call_llm", lambda p: prompts.append(p) or
                        draft(fact("Ochre", 109, "E2")))
    s.update(agent.answerer_node(s))
    pending = prompts[0].split("待答清单")[-1]
    assert "Ochre" in pending and "Lazuli" not in pending
    second = agent.verifier_node(s)
    assert second["answer_status"] == "verified"
    assert second["final"].count("213") == second["final"].count("109") == 1
    assert {c["evidence_round"] for c in second["p2_result"]["citation_mapping"]} == {1, 2}


def test_invalid_repair_keeps_prior_verified_claim():
    s = state(draft=draft(fact(), fact("Ochre", 198, "E2")))
    first = agent.verifier_node(s)
    second = agent.verifier_node({**s, **first, "draft": '{"claims":['})
    assert second["answer_status"] == "partial" and not second["retry"]
    assert "213" in second["final"] and "198" not in second["final"]


def test_bad_sibling_does_not_erase_an_independently_supported_claim():
    s = state(draft=draft(fact(), {"text": "无效条目", "evidence_ids": 4.2}))
    retry = agent.verifier_node(s)
    assert retry["retry"] and retry["p2_result"]["format_error"] == "invalid_schema"
    saved, = retry["p2_preserved_claims"]
    assert saved["value"] == 213
    result = agent.verifier_node({**s, **retry, "draft": draft(fact("Ochre", 109, "E2"))})
    assert result["answer_status"] == "verified" and "无效条目" not in result["final"]


def test_executor_retry_keeps_the_completed_task():
    tasks = [{"task_id": "t1", "query": "Lazuli 2015 的样本量", "status": "completed",
              "evidence_ids": ["2015-lazuli-series.pdf p.3"]},
             {"task_id": "t2", "query": "Ochre 2018 的样本量", "status": "failed",
              "evidence_ids": []}]
    retry = agent.verifier_node(state(subtasks=tasks, chunks=CHUNKS[:1],
                                      draft=draft({**fact(), "task_id": "t1"})))
    assert retry["retry_target"] == "executor"
    saved, = retry["p2_preserved_claims"]
    assert saved["task_id"] == "t1" and saved["value"] == 213


def test_prompt_budget_includes_the_structured_instructions(monkeypatch):
    prompts = []
    monkeypatch.setattr(agent, "_call_llm", lambda p: prompts.append(p) or draft(fact()))
    monkeypatch.setattr(agent.harness, "estimate_tokens", len)
    base = rag.build_prompt(QUERY, CHUNKS, evidence_labels=True)
    monkeypatch.setattr(agent.harness, "MAX_PROMPT_TOKENS", len(base) + 1)
    result = agent.answerer_node(state())
    assert len(result["p2_sent_evidence"]) == 1
    assert CHUNKS[1]["text"] not in prompts[0]


def test_planning_cannot_spend_the_same_p1_refill_twice(monkeypatch):
    doc = CHUNKS[0]["source"]
    unit = {"doc_id": doc, "field": "sample_size", "task_id": "S1"}
    ledger = {"entries": {f"{doc}|sample_size|": {"phase": "P1"}}}
    monkeypatch.setattr(rag, "retrieve_in_document", lambda *a: pytest.fail("duplicate"))
    *_, searched = agent._p2_gap_refill(state(gap_ledger=ledger), [unit])
    assert not searched


def test_unrelated_text_cannot_complete_a_figure_or_planned_fields():
    sent = p2.build_sent_evidence(CHUNKS)
    answer = "Lazuli 纳入 213 人 [来源：2015-lazuli-series.pdf p.3]。"
    for query, tasks in [
        ("图 6 的曲线如何变化？", []),
        ("数据集和变量是什么？", [
            {"task_id": str(i), "query": field,
             "evidence_ids": [CHUNKS[0]["source"] + " p.3"]}
            for i, field in enumerate(["数据集", "预测变量"])]),
    ]:
        out = p2.process_draft(answer, query=query, subtasks=tasks, sent=sent)
        assert out["status"] != "verified"
        assert all(u["status"] == "missing" for u in out["field_results"])


def test_wrong_figure_number_is_not_complete_even_if_cited_correctly():
    sent = p2.build_sent_evidence([{**CHUNKS[0], "text": "图 2 的曲线先上升后下降。"}])
    out = p2.process_draft("图 2 的曲线先上升后下降 [来源：2015-lazuli-series.pdf p.3]。",
                           query="图 6 的曲线趋势如何？", subtasks=[], sent=sent)
    assert out["status"] != "verified"


def test_valid_pubmed_doi_cannot_fill_unanswered_field():
    sent = p2.build_sent_evidence([], [{"title": "Orchards", "pmid": "789",
                                        "abstract": "DOI:10.1111/synthetic."}])
    out = p2.process_draft("Orchards 见 DOI:10.1111/synthetic。",
                           query="使用什么数据集？", subtasks=[], sent=sent)
    assert out["status"] != "verified" and out["missing_units"]


def test_unsuccessful_refill_is_recorded_without_reanswering(monkeypatch):
    monkeypatch.setenv("MEDEV_P2_REFILL", "on")
    monkeypatch.setattr(rag, "retrieve_in_document", lambda *a: [])
    out = agent.verifier_node(state(draft=draft(fact())))
    assert out["answer_status"] == "partial" and not out["retry"]
    call, = out["tool_calls"]
    assert call["result"] == {"count": 0}
    assert call["params"]["gap_refill"]["doc"] == CHUNKS[1]["source"]
