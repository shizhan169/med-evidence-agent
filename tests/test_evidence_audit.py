"""纯合成证据。只重放已有回答，不访问模型或文献库。"""
import json

import pytest

from eval import run_eval, scoring


def evidence(page, quote, source="fiction.pdf"):
    return {"source": source, "page": page, "quote": quote}


def question():
    return {"id": "trial", "question": "How many?", "primary_type": "single",
            "answerable": True, "required_facts": [
                {"id": "sample", "text": "12,345 人，来自 8 个中心", "units": "人",
                 "evidence_groups": [[evidence(4, "recruited 12,345"),
                                      evidence(4, "eight sites")]]}]}


def result():
    return {"answer_status": "verified",
            "answer": "共 12 345 名受试者 [来源：fiction.pdf p.4]。\n来自 8 个中心 [来源：fiction.pdf p.4]。",
            "candidate_chunks": [
                {"source": "fiction.pdf", "page": 4, "text": "We recruited\n12,345 people."},
                {"source": "fiction.pdf", "page": 4, "text": "Across eight sites."},
                {"source": "fiction.pdf", "page": 7, "text": "Across EIGHT sites."}],
            "trace": {"prompt_chunk_indices": [0, 2]}}


def test_same_page_missing_passage_and_split_numbers():
    q, r = question(), result()
    rec = run_eval.evaluate_result(q, r)
    assert rec["score"] == scoring.score_record(q, r)
    assert rec["local_page_hits"][0]["in_prompt"] is True
    hit = rec["local_quote_hits"][0]
    assert hit["retrieved"] is True and hit["in_prompt"] is False
    assert hit["candidate_indices"] == [0, 1] and hit["prompt_indices"] == [0]
    assert "numbers_across_sentences" in hit["review"]
    assert hit["alternate_cited_indices"] == []


def test_alternate_page_is_review_only_and_groups_are_alternatives():
    q, r = question(), result()
    r["answer"] = r["answer"].replace("p.4", "p.7")
    rec = run_eval.evaluate_result(q, r)
    assert not rec["local_page_hits"][0]["cited"]
    assert rec["local_quote_hits"][0]["alternate_cited_indices"] == [2]
    assert rec["score"]["required_facts"][0]["evidence_covered"] is False
    q["required_facts"][0]["evidence_groups"].append([evidence(7, "eight sites")])
    assert run_eval.evaluate_result(q, r)["local_quote_hits"][0]["in_prompt"]


def test_no_textual_verdict_for_unknowns_or_figure():
    q, r = question(), result()
    for invalid in (None, [-1], [0, 4], [True], [0, 0]):
        r["trace"]["prompt_chunk_indices"] = invalid
        assert run_eval.evaluate_result(q, r)["local_quote_hits"][0]["in_prompt"] is None
    for ev in [evidence(4, ""), {**evidence(4, "sites"), "figure": "A"}]:
        q["required_facts"][0]["evidence_groups"] = [[ev]]
        assert run_eval.evaluate_result(q, result())["local_quote_hits"][0]["retrieved"] is None


def test_numbers_in_citation_and_other_source_do_not_complete_a_fact():
    q, r = question(), result()
    r["answer"] = "共 12,345 人 [来源：fiction.pdf p.8]。8 个中心 [来源：elsewhere.pdf p.2]。"
    hit = run_eval.evaluate_result(q, r)["local_quote_hits"][0]
    assert "numbers_across_sentences" not in hit["review"]


@pytest.mark.parametrize("quote,wrong", [("12.3%", "−12.3%"), ("N=12", "N=120"),
                                         ("12.3%", "112.3%"), ("3 mg", "0.3 mg")])
def test_quote_does_not_match_inside_different_number(quote, wrong):
    q, r = question(), result()
    q["required_facts"][0]["evidence_groups"] = [[evidence(4, quote)]]
    r["candidate_chunks"][0]["text"] = wrong
    assert run_eval.evaluate_result(q, r)["local_quote_hits"][0]["in_prompt"] is False


def test_mixed_sources_and_detached_units_are_reviewed():
    q, r = question(), result()
    r["answer"] = "人群规模为 12345，涉及 8 个中心 [来源：fiction.pdf p.4]。"
    assert "check_unit" in run_eval.evaluate_result(q, r)["local_quote_hits"][0]["review"]
    r["answer"] = "12,345 名 [来源：fiction.pdf p.4]，8 个中心 [来源：extra.pdf p.5]。"
    assert run_eval.evaluate_result(q, r)["local_quote_hits"][0]["review"] == ["mixed_sources"]


def test_replay_nested_jsonl_without_model_and_keep_missing_in_denominator(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "run", lambda *a, **kw: pytest.fail("online call"))
    q, r = question(), result()
    bank, records = tmp_path / "questions.jsonl", tmp_path / "run.jsonl"
    bank.write_text(json.dumps({**q, "id": "missing"}) + "\n" + json.dumps(q), encoding="utf8")
    line = json.dumps({"id": q["id"], "question": q["question"], "result": {**r, "legacy_id": "missing"}})
    records.write_text(line, encoding="utf8")
    out = run_eval.recalculate_file(records, bank)
    assert out["metrics"]["total"] == 2 and out["metrics"]["status_counts"]["error"] == 1
    assert out["scores"][1] == scoring.score_record(q, r)
    assert out["evidence_summary"] == {
        "facts": 2, "page_in_prompt": 1, "page_unknown": 1, "quote_retrieved": 1,
        "quote_in_prompt": 0, "quote_unknown": 1, "quote_trimmed": 1}
    assert out["records"][1]["local_quote_hits"] == run_eval.evaluate_result(q, r)["local_quote_hits"]
    for invalid in (line + "\n" + line, line.replace("trial", "unknown"), line.replace("How many?", "Changed")):
        records.write_text(invalid, encoding="utf8")
        with pytest.raises(ValueError):
            run_eval.recalculate_file(records, bank)
