import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import run_eval_auto  # noqa: E402  (先导入：它会把 eval/ 移出 sys.path)
from eval import run_eval, scoring  # noqa: E402


def question(**over):
    q = {
        "id": "D001", "legacy_id": "Q01", "question": "A 和 B 分别是多少？",
        "primary_type": "cross_doc", "answerable": True,
        "required_facts": [
            {"id": "f-a", "text": "A 为 10 人", "units": "人", "tolerance": 0,
             "evidence_groups": [[{"source": "a.pdf", "page": 1, "quote": "10"}]]},
            {"id": "f-b", "text": "B 为 20 人", "units": "人", "tolerance": 0,
             "evidence_groups": [[{"source": "b.pdf", "page": 2, "quote": "20"}]]},
        ],
        "allowed_routes": ["planning"], "required_tools": ["local_search"],
        "forbidden_tools": ["pubmed_search", "chart_read"],
        "refusal_reason": "", "similarity_group": "g1",
        "source_papers": ["a.pdf", "b.pdf"],
    }
    q.update(over)
    return scoring.normalize_question(q)


def result(**over):
    r = {
        "answer": "A 为 10 人 [来源：a.pdf p.1]，B 为 20 人 [来源：b.pdf p.2]。",
        "answer_status": "verified", "verified": True,
        "actual_citations": [{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 2}],
        "candidate_citations": [{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 2}],
        "trace": {
            "route": {"task_type": "complex", "requires_planning": True,
                      "requires_external_search": False, "requires_vision": False},
            "tools": ["local_search"],
            "tool_calls": [{"tool": "local_search", "success": True}],
            "subtasks": [
                {"task_id": "S1", "status": "completed", "evidence_ids": ["a.pdf p.1"]},
                {"task_id": "S2", "status": "completed", "evidence_ids": ["b.pdf p.2"]},
            ],
            "retries": 0, "degradations": [],
        },
        "verify_failures": [],
    }
    r.update(over)
    return r


def test_missing_model_is_error_and_counts_in_denominator():
    q = question()
    score = scoring.score_record(q, {"answer": "[待接 LLM] no key", "answer_status": "error",
                                     "error": "missing_model", "trace": {}})
    assert score["status"] == "error"
    summary = scoring.summarize_scores([score], [q])
    assert summary["total"] == 1
    assert summary["status_counts"]["error"] == 1
    assert summary["error_rate"] == 1.0
    missing = scoring.recalculate_results({"records": []}, [q])
    assert missing["scores"][0]["status"] == "error"
    assert missing["metrics"]["total"] == 1


def test_true_unanswerable_refused_is_correct():
    q = question(answerable=False, required_facts=[], refusal_reason="no_evidence",
                 allowed_routes=["simple"])
    r = result(answer="根据现有文献无法回答。", answer_status="refused", verified=False,
               actual_citations=[])
    r["trace"]["route"] = {"task_type": "simple", "requires_planning": False,
                           "requires_external_search": False, "requires_vision": False}
    r["trace"]["subtasks"] = []
    score = scoring.score_record(q, r)
    assert score["status"] == "refused"
    assert score["refusal_correct"] is True
    assert score["fully_correct"] is True


def test_candidate_b_gets_no_citation_credit_when_body_only_cites_a():
    r = result(answer="A 为 10 人 [来源：a.pdf p.1]。",
               actual_citations=[{"source": "a.pdf", "page": 1}])
    score = scoring.score_record(question(), r)
    assert score["citation_pair_recall"] == 0.5
    assert score["citation_status"] == "partial"
    assert score["fully_correct"] is False
    by_fact = {f["id"]: f for f in score["required_facts"]}
    assert by_fact["f-a"]["evidence_covered"] is True
    assert by_fact["f-b"]["evidence_covered"] is False


def test_subtask_missing_evidence_not_fully_correct():
    r = result(answer_status="partial", verified=False,
               verify_failures=[{"subtask_id": "S2", "reason": "insufficient_evidence"}])
    r["trace"]["subtasks"][1] = {"task_id": "S2", "status": "insufficient_evidence",
                                 "evidence_ids": []}
    score = scoring.score_record(question(), r)
    assert score["status"] == "partial"
    assert score["subtask_complete"] is False
    assert score["fully_correct"] is False


def test_fact_content_needs_review_when_not_deterministically_checkable():
    q = question(required_facts=[{
        "id": "f-x", "text": "机制具有方向性", "units": "", "tolerance": None,
        "evidence_groups": [[{"source": "a.pdf", "page": 1, "quote": "directional"}]],
    }])
    r = result(answer="机制具有方向性 [来源：a.pdf p.1]。",
               actual_citations=[{"source": "a.pdf", "page": 1}])
    score = scoring.score_record(q, r)
    assert score["content_status"] == "needs_review"
    assert score["fully_correct"] is None


def test_jsonl_schema_and_legacy_markdown_compat(tmp_path):
    path = tmp_path / "dev.jsonl"
    raw = question()
    path.write_text(json.dumps(raw, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = scoring.load_questions(path)
    assert loaded[0]["id"] == "D001"
    assert loaded[0]["legacy_id"] == "Q01"
    assert loaded[0]["required_facts"][0]["evidence_groups"][0][0]["source"] == "a.pdf"

    legacy = scoring.parse_legacy_markdown(
        "### Q18\n问题：比较？\n类型：可回答\n预期答案：x\n"
        "预期来源：2018-fortin-harmonization-cortical-thickness.pdf p.1\n")
    assert legacy[0]["answerable"] is True
    assert legacy[0]["metadata_source"] == "legacy_migration"
    sources = {g[0]["source"] for f in legacy[0]["required_facts"] for g in f["evidence_groups"]}
    assert "2020-pomponio-harmonization-mri-datasets.pdf" in sources


def test_local_page_diagnostics_never_change_scores():
    q = question()
    r = result(answer="A 为 10 人 [来源：a.pdf p.1]。",
               actual_citations=[{"source": "a.pdf", "page": 1}])
    r["candidate_chunks"] = r["candidate_citations"]
    legacy = run_eval.evaluate_result(q, r)
    r["trace"]["prompt_chunk_indices"] = [0]
    rec = run_eval.evaluate_result(q, r)
    assert rec["score"] == legacy["score"]
    assert legacy["local_page_hits"] is None
    assert rec["local_page_hits"] == [
        {"id": "f-a", "retrieved": True, "in_prompt": True, "cited": True},
        {"id": "f-b", "retrieved": True, "in_prompt": False, "cited": False},
    ]
    r["trace"]["prompt_chunk_indices"] = [0, 1]
    both = run_eval.evaluate_result(q, r)
    assert both["local_page_hits"][1]["in_prompt"] is True
    assert both["local_page_hits"][1]["cited"] is False
    assert both["score"] == legacy["score"]


def test_eval_uses_trace_route_without_rerunning_router(monkeypatch):
    def boom(state):
        raise AssertionError("router must not rerun for scoring")

    monkeypatch.setattr(run_eval, "router_node", boom, raising=False)
    rec = run_eval.evaluate_result(question(), result())
    assert rec["route_correct"] is True
    assert rec["score"]["status"] == "verified"
    assert rec["actual_citations"] == result()["actual_citations"]


def test_recalculate_old_record_uses_body_citations_not_candidate_list():
    old = {
        "id": "Q01", "section": "original", "type": "可回答", "question": "q",
        "expected_source": "a.pdf p.1; b.pdf p.2",
        "answer": "A 为 10 人 [来源：a.pdf p.1]。",
        "answer_status": "verified", "verified": True,
        "citations": [{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 2}],
        "route": {"task_type": "simple", "requires_planning": False,
                  "requires_external_search": False, "requires_vision": False},
        "error": "",
    }
    out = scoring.recalculate_results({"records": [old]})
    assert out["scores"][0]["citation_pair_recall"] == 0.5
    assert out["metrics"]["status_counts"]["verified"] == 1


def test_auto_baseline_has_no_12_of_15_rule():
    summary = {"metrics": {
        "total": 2, "status_counts": {"verified": 1, "partial": 0, "refused": 1, "error": 0},
        "fabrication_count": 0, "forbidden_tool_violations": 0,
        "needs_review_count": 0,
    }}
    passed, reasons = run_eval_auto.baseline_verdict(summary, [])
    assert passed is True and reasons == []
    assert not hasattr(run_eval_auto, "STOP_MIN_ANSWERED")


def test_allowed_routes_node_names_from_coordinator_schema():
    q = question(allowed_routes=["planner", "retriever"])
    assert scoring.score_record(q, result())["route_correct"] is True
    q2 = question(allowed_routes=["retriever", "chart_read"])
    r = result()
    r["trace"]["route"] = {"task_type": "simple", "requires_planning": False,
                           "requires_external_search": False, "requires_vision": True}
    assert scoring.score_record(q2, r)["route_correct"] is True


def test_fact_content_tolerance_string_and_unicode_minus():
    # 金标准 U+2212 负号 + 字符串容差；答案 ASCII 负号、容差内读数
    fact = {"id": "F1", "text": "颞叶约 −0.65%/年", "units": "%/年",
            "tolerance": "±0.15 (figure reading)", "evidence_groups": []}
    assert scoring._fact_content_covered(fact, "颞叶约 -0.6%/年") is True
    assert scoring._fact_content_covered(fact, "颞叶约 -0.3%/年") is False
    assert scoring._fact_content_covered(fact, "颞叶约 0.65%/年") is False


def test_fact_content_qualitative_units_and_exact_tolerance():
    fact = {"id": "F1", "text": "共 33 项研究", "units": "qualitative",
            "tolerance": "exact", "evidence_groups": []}
    assert scoring._fact_content_covered(fact, "共 33 项") is True
    assert scoring._fact_content_covered(fact, "共 34 项") is False
