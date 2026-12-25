"""只用虚构的证据和回答验证各入口的评分与分母。"""
import json

import pytest

from eval import replay, run_eval, run_eval_auto, scoring


Q = {"id": "trial", "primary_type": "single", "question": "记录持续了几天？",
     "required_facts": [{"id": "duration", "text": "记录持续了 37 天", "units": "天",
                         "evidence_groups": [[{"source": "mock.pdf", "page": 7, "quote": "37 days"}]]}]}
R = {"answer_status": "verified", "answer": "记录持续了 37 天 [来源：mock.pdf p.7]。",
     "candidate_chunks": [{"source": "mock.pdf", "page": 7, "text": "37 days"}],
     "trace": {"prompt_chunk_indices": [0]}}


def test_json_jsonl_and_replay_use_same_score(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "run", lambda *a, **kw: pytest.fail("unexpected agent run"))
    expected = run_eval.evaluate_result(Q, R)
    question_file = tmp_path / "questions.jsonl"
    question_file.write_text(json.dumps(Q), encoding="utf8")
    raw = {"id": Q["id"], "question": Q["question"], "version": "mock", "result": R}
    recorded = {**expected, "score": {"fully_correct": False}}
    inputs = [("trial.jsonl", raw), ("trial.json", [raw]), ("full.json", {"records": [recorded]})]
    for name, payload in inputs:
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf8")
        out = run_eval.recalculate_file(path, question_file)
        assert out["scores"] == [expected["score"]]
        assert out["records"][0]["trace"] == R["trace"]
        assert out["evidence_summary"]["quote_in_prompt"] == 1
        assert out["metrics"] == scoring.summarize_scores([expected["score"]], [Q])
    assert replay.replay_one(Q, {**Q, **R, "draft": R["answer"]}, "smoke")["score"] == expected["score"]


def test_json_alignment_and_missing_answers():
    raw = {"id": Q["id"], "legacy_id": "old", "result": R}
    fact = Q["required_facts"][0]
    bank = [Q, {**Q, "id": "old", "required_facts": [fact, {**fact, "id": "other"}]}]
    out = scoring.recalculate_results({"records": [raw], "metrics": {"store_count": 4}}, bank)
    assert out["metrics"]["store_count"] == 4
    assert out["scores"][1]["status"] == "error"
    assert out["metrics"]["scorer_version"] == scoring.SCORER_VERSION
    assert out["metrics"]["facts_total"] == 3
    assert out["metrics"]["fact_coverage"] == 0.3333
    assert out["metrics"]["citation_pair_recall"] == 0.3333
    for rows in ([raw, raw], [{**raw, "question": "other"}], [{**raw, "id": "other"}],
                 [{**raw, "result": {**R, "id": "old"}}]):
        with pytest.raises(ValueError):
            scoring.recalculate_results(rows, bank)


def test_legacy_json_keeps_multiturn_outside_primary_metrics():
    case = run_eval.evaluate_result(Q, R)
    out = scoring.recalculate_results([case, {**case, "id": "dialog", "section": "multiturn"}])
    assert len(out["records"]) == 2
    assert out["metrics"]["total"] == 1
    assert out["scores"] == [case["score"]]


def test_conflicted_status_not_treated_as_fabrication_or_success():
    row = run_eval.evaluate_result({"id": "u", "answerable": False},
                                   {"answer_status": "verified", "answer": "根据现有文献无法回答。"})
    assert row["score"]["status_conflict"]
    report = run_eval.section_summary([row])
    assert report["should_refuse_correct"] == report["fabrication_count"] == 0
    assert run_eval_auto._question_change({"answer_status": "refused"}, row) == (None, "")


def test_runner_and_its_own_recalculation_agree(tmp_path, monkeypatch):
    bank, saved, md = (tmp_path / name for name in ("bank.jsonl", "out.json", "out.md"))
    bank.write_text(json.dumps(Q), encoding="utf8")
    monkeypatch.setattr(run_eval, "_store_preflight", lambda _: {"status": "ok", "store_count": 1})
    first = run_eval.main(questions_file=bank, output_json=saved, output_md=md, run_fn=lambda _: R)
    again = run_eval.recalculate_file(saved)
    assert again["scores"] == [first["records"][0]["score"]]
    assert scoring.SCORER_VERSION in md.read_text(encoding="utf8")
    assert all(first["metrics"][key] == value for key, value in again["metrics"].items())
