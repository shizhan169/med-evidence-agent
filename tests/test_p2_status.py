"""P2 统一终态真值表 + 负对照联合验收（合成样例）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import p2_verify as p2
from tests.test_p2_verify import CHUNKS, claim, sent

Q = "Alpha 2021 和 Beta 2023 两篇研究的样本量分别是多少？"


def structured(fields, background=None, refusal=False):
    return json.dumps({"fields": fields, "background": background or [],
                       "refusal": refusal}, ensure_ascii=False)


def field(doc, claims, status="answered", reason=""):
    return {"task_id": "", "field": "sample_size", "doc_id": doc,
            "status": status, "missing_reason": reason, "claims": claims}


ALPHA = claim()
BETA = claim(claim_id="c2", doc_id="2023-beta-brain.pdf",
             object="Beta cohort", value=860, text="Beta 队列纳入 860 人。",
             evidence_ids=["E3"], quote="included 860 participants")


def run(draft, **kw):
    return p2.process_draft(draft, query=Q, subtasks=[], sent=sent(), **kw)


def test_all_answered_verified():
    r = run(structured([field("2021-alpha-brain.pdf", [ALPHA]),
                        field("2023-beta-brain.pdf", [BETA])]))
    assert r["status"] == "verified"
    assert "1240" in r["final"] and "860" in r["final"]
    assert r["render_check"]["ok"]
    assert r["status_detail"]["evidence_status"] == "sufficient"


def test_half_answered_partial_with_gap_named():
    r = run(structured([field("2021-alpha-brain.pdf", [ALPHA]),
                        field("2023-beta-brain.pdf", [],
                              status="missing", reason="no_evidence")]))
    assert r["status"] == "partial"
    assert "部分回答" in r["final"] and "样本量" in r["final"]
    assert r["missing_units"]


def test_no_evidence_refused_no_citations():
    r = run(structured([field("2021-alpha-brain.pdf", [],
                              status="missing", reason="no_evidence"),
                        field("2023-beta-brain.pdf", [],
                              status="missing", reason="no_evidence")],
                       refusal=True))
    assert r["status"] == "refused"
    assert r["actual_citations"] == []
    assert "[来源" not in r["final"]


def test_background_only_is_refused_not_answered():
    bg = claim(claim_id="b1", field="background")
    r = run(structured([field("2021-alpha-brain.pdf", [],
                              status="missing", reason="no_evidence"),
                        field("2023-beta-brain.pdf", [],
                              status="missing", reason="no_evidence")],
                       background=[bg], refusal=True))
    assert r["status"] == "refused"
    assert r["actual_citations"] == []


def test_missing_user_input_refused():
    r = p2.process_draft(structured([], refusal=True),
                         query="我的脑体积在常模里处于什么水平？",
                         subtasks=[], sent=sent(),
                         missing_user_input=True)
    assert r["status"] == "refused"
    assert r["status_detail"]["reason"] == "missing_user_input"


def test_first_sentence_refusal_then_valid_answer_not_refused():
    draft = ("根据现有文献无法回答。Alpha 队列纳入 1240 人 "
             "[来源：2021-alpha-brain.pdf p.3]。Beta 队列纳入 860 人 "
             "[来源：2023-beta-brain.pdf p.5]。")
    r = run(draft)
    assert r["status"] == "verified"
    assert "无法回答" not in r["final"]


def test_last_sentence_refusal_with_valid_part_is_partial_or_verified():
    draft = ("Alpha 队列纳入 1240 人 [来源：2021-alpha-brain.pdf p.3]。"
             "根据现有文献无法回答。")
    r = run(draft)
    assert r["status"] == "partial"  # Beta 侧缺失标缺项，不误判整题拒答
    assert "1240" in r["final"]


def test_tool_empty_result_refused_but_tool_success_recorded():
    r = p2.process_draft("根据现有文献无法回答。", query=Q, subtasks=[],
                         sent=[], tool_status="success_empty")
    assert r["status"] == "refused"
    assert r["status_detail"]["tool_status"] == "success_empty"
    assert r["status_detail"]["evidence_status"] == "empty"


def test_timeout_is_error_not_refused():
    r = run(structured([field("2021-alpha-brain.pdf", [ALPHA])]),
            dependency_error="timeout")
    assert r["status"] == "error"
    assert r["actual_citations"] == []


def test_illegal_citation_dropped_and_gap_marked():
    bad = claim(evidence_ids=["E99"], quote="")
    r = run(structured([field("2021-alpha-brain.pdf", [bad]),
                        field("2023-beta-brain.pdf", [BETA])]))
    assert r["status"] == "partial"
    assert "1240" not in r["final"] and "860" in r["final"]


def test_unverified_additional_assertion_not_released():
    draft = ("Alpha 队列纳入 1240 人 [来源：2021-alpha-brain.pdf p.3]。"
             "Beta 队列纳入 860 人 [来源：2023-beta-brain.pdf p.5]。"
             "该研究还纳入了 5555 名儿童。")
    r = run(draft)
    assert "5555" not in r["final"]
    assert r["status"] in ("partial", "verified")
    if r["status"] == "verified":
        raise AssertionError("未核实附加断言存在时不得 verified")


def test_truth_table_direct():
    cases = [
        # (core_total, core_covered, dependency_error, missing_input, want)
        (2, 2, "", False, "verified"),
        (2, 1, "", False, "partial"),
        (2, 0, "", False, "refused"),
        (1, 0, "", True, "refused"),
        (2, 2, "timeout", False, "error"),
        (2, 0, "dependency", False, "error"),
        (0, 0, "", False, "refused"),
    ]
    for total, covered, err, missing, want in cases:
        got = p2.decide_status(core_total=total, core_covered=covered,
                               dependency_error=err,
                               missing_user_input=missing)
        assert got == want, (total, covered, err, missing, got)


def test_negative_controls_fail_joint_acceptance():
    base = {"fact_coverage": (34, 79), "fully_correct": (15, 50),
            "citation_hit": (30, 73), "refusal_correct": (9, 10),
            "false_refusal": (3, 40)}
    # 全拒：拒答满分但事实/整题崩塌
    all_refuse = {"fact_coverage": (0, 79), "fully_correct": (10, 50),
                  "citation_hit": (0, 0), "refusal_correct": (10, 10),
                  "false_refusal": (40, 40)}
    # 少答：引用命中率升但事实覆盖降
    answer_less = {"fact_coverage": (20, 79), "fully_correct": (12, 50),
                   "citation_hit": (20, 25), "refusal_correct": (10, 10),
                   "false_refusal": (2, 40)}
    # 删引：事实在但引用全删
    drop_cites = {"fact_coverage": (34, 79), "fully_correct": (15, 50),
                  "citation_hit": (0, 0), "refusal_correct": (10, 10),
                  "false_refusal": (2, 40)}
    for cand in (all_refuse, answer_less, drop_cites):
        ok, _reasons = p2.joint_acceptance(base, cand)
        assert not ok
    good = {"fact_coverage": (40, 79), "fully_correct": (16, 50),
            "citation_hit": (40, 80), "refusal_correct": (10, 10),
            "false_refusal": (2, 40)}
    ok, _ = p2.joint_acceptance(base, good)
    assert ok
