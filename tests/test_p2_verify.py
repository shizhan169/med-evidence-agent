"""P2 结构化回答与逐条核查（合成证据，虚拟论文/作者/数值）。

覆盖：只选送模 ID、归属/单位/符号/时间/分母/面板成对替换识别、
引用错局部纠错重选、跨页组、共用页映射、重复页合并、背景另引、
候选不进正式引用、反向解析一致。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import p2_verify as p2

CHUNKS = [
    {"source": "2021-alpha-brain.pdf", "page": 3, "chunk_id": "a3",
     "text": "The Alpha cohort included 1,240 participants with a mean age "
             "of 52.4 years. After quality control, total brain volume "
             "declined by 0.42% per year at follow-up."},
    {"source": "2021-alpha-brain.pdf", "page": 4, "chunk_id": "a4",
     "text": "In the reference group, hippocampal volume was not "
             "associated with age. In the control group, the correlation "
             "was 0.18."},
    {"source": "2023-beta-brain.pdf", "page": 5, "chunk_id": "b5",
     "text": "The Beta cohort included 860 participants and 1,240 scans. "
             "Total brain volume declined by 0.31% per year."},
    {"source": "2023-beta-brain.pdf", "page": 9, "chunk_id": "b9",
     "text": "Figure 2. Panel A shows cortical thickness in mm by age. "
             "Panel B shows hippocampal volume in cm3 by age."},
    {"source": "2023-beta-brain.pdf", "page": 12, "chunk_id": "b12",
     "text": "References. Alpha A et al. Brain aging. 2021. "
             "The value 9,999 appears in a cited title."},
]


def sent():
    return p2.build_sent_evidence(CHUNKS)


def claim(**kw):
    base = {"claim_id": "c1", "task_id": "", "field": "sample_size",
            "doc_id": "2021-alpha-brain.pdf", "text": "Alpha 队列纳入 1240 人。",
            "object": "Alpha cohort", "metric": "participants",
            "value": 1240, "unit": "人", "time": "", "qualifiers": "",
            "relation": "", "evidence_ids": ["E1"],
            "quote": "included 1,240 participants"}
    base.update(kw)
    return base


def verify_one(c, evidence=None):
    out = p2.verify_claims([c], evidence or sent(), [])
    return out


def test_correct_claim_verified_and_rendered_with_citation():
    out = verify_one(claim())
    assert len(out["verified"]) == 1 and not out["dropped"]
    text, actual, mapping, check = p2.render_answer(
        out["verified"], [], [], "verified")
    assert "1240 人" in text
    assert "[来源：2021-alpha-brain.pdf p.3]" in text
    assert actual == [{"source": "2021-alpha-brain.pdf", "page": 3}]
    assert check["ok"] and mapping[0]["evidence_ids"] == ["E1"]


def test_illegal_evidence_id_not_in_sent_pool_dropped():
    out = verify_one(claim(evidence_ids=["E99"], quote=""))
    assert not out["verified"]
    assert out["dropped"][0]["reasons"]


def test_wrong_citation_locally_corrected_to_supporting_sent_evidence():
    # 引用错页（引到 Beta 篇），送模池内有直接支持片段：只重选并复核
    out = verify_one(claim(evidence_ids=["E3"]))
    assert len(out["verified"]) == 1
    assert out["verified"][0]["verified_evidence_ids"] == ["E1"]
    assert out["corrections"] and out["corrections"][0]["from"] == ["E3"]


def test_no_support_anywhere_dropped_not_hard_page_swapped():
    out = verify_one(claim(value=7777, text="Alpha 队列纳入 7777 人。",
                           quote=""))
    assert not out["verified"]


def test_paired_entity_swap_detected():
    # 数值属于 Alpha，结论却归到 Beta 队列/文献
    out = verify_one(claim(
        doc_id="2023-beta-brain.pdf", object="Beta cohort",
        text="Beta 队列纳入 1240 人。", evidence_ids=["E3"],
        quote="included 860 participants"))
    assert not out["verified"]


def test_paired_unit_swap_participants_vs_scans():
    bad = claim(doc_id="2023-beta-brain.pdf", object="Beta cohort",
                text="Beta 队列纳入 1240 人。", evidence_ids=["E3"],
                quote="1,240 scans")
    assert not verify_one(bad)["verified"]
    good = claim(doc_id="2023-beta-brain.pdf", object="Beta cohort",
                 metric="scans", text="Beta 队列共有 1240 次扫描。",
                 unit="次扫描", evidence_ids=["E3"], quote="1,240 scans")
    assert verify_one(good)["verified"]


def test_paired_sign_and_direction_swap():
    base = dict(field="result", metric="total brain volume change",
                value=0.42, unit="%/年", time="随访",
                qualifiers="质控后", evidence_ids=["E1"],
                quote="declined by 0.42% per year")
    good = claim(text="质控后随访期总脑体积每年下降 0.42%。", **base)
    assert verify_one(good)["verified"]
    bad = claim(text="质控后随访期总脑体积每年增加 0.42%。",
                relation="增加", **base)
    assert not verify_one(bad)["verified"]


def test_paired_time_swap_baseline_vs_followup():
    c = claim(field="result", metric="total brain volume change",
              value=0.42, unit="%/年", time="基线", qualifiers="质控后",
              text="质控后基线总脑体积每年下降 0.42%。",
              evidence_ids=["E1"], quote="declined by 0.42% per year")
    assert not verify_one(c)["verified"]


def test_paired_qualifier_reference_vs_control():
    bad = claim(field="result", doc_id="2021-alpha-brain.pdf",
                object="reference group", metric="correlation",
                value=0.18, unit="", text="参考群体的相关系数为 0.18。",
                evidence_ids=["E2"],
                quote="In the control group, the correlation was 0.18")
    assert not verify_one(bad)["verified"]
    good = claim(field="result", object="control group",
                 metric="correlation", value=0.18, unit="",
                 text="对照组的相关系数为 0.18。", evidence_ids=["E2"],
                 quote="In the control group, the correlation was 0.18")
    assert verify_one(good)["verified"]


def test_qualitative_negation_must_match():
    bad = claim(field="result", object="reference group",
                metric="hippocampal volume association", value=None,
                unit="", relation="相关",
                text="参考群体海马体积与年龄相关。", evidence_ids=["E2"],
                quote="hippocampal volume was not associated with age")
    assert not verify_one(bad)["verified"]
    good = claim(field="result", object="reference group",
                 metric="hippocampal volume association", value=None,
                 unit="", relation="不相关",
                 text="参考群体海马体积与年龄不相关。", evidence_ids=["E2"],
                 quote="hippocampal volume was not associated with age")
    assert verify_one(good)["verified"]


def test_references_section_cannot_support_result():
    c = claim(doc_id="2023-beta-brain.pdf", value=9999,
              text="Beta 研究数值为 9999 人。", evidence_ids=["E5"],
              quote="The value 9,999 appears")
    assert not verify_one(c)["verified"]


def test_paired_panel_swap_detected():
    bad = claim(field="figure", doc_id="2023-beta-brain.pdf",
                object="Figure 2", metric="hippocampal volume",
                value=None, unit="cm3", text="图 2 面板 A 显示海马体积（cm3）随年龄变化。",
                evidence_ids=["E4"], quote="Panel A shows cortical thickness",
                figure_no="2", panel="A")
    assert not verify_one(bad)["verified"]
    good = claim(field="figure", doc_id="2023-beta-brain.pdf",
                 object="Figure 2", metric="hippocampal volume",
                 value=None, unit="cm3",
                 text="图 2 面板 B 显示海马体积（cm3）随年龄变化。",
                 evidence_ids=["E4"],
                 quote="Panel B shows hippocampal volume in cm3",
                 figure_no="2", panel="B")
    assert verify_one(good)["verified"]


def test_comparison_claim_needs_both_sides():
    comp = claim(
        field="sample_size", doc_id="", text="Alpha 队列纳入 1240 人，Beta 队列纳入 860 人。",
        value=None, unit="人", evidence_ids=["E1", "E3"], quote="",
        sides=[{"doc_id": "2021-alpha-brain.pdf", "value": 1240,
                "unit": "人", "evidence_ids": ["E1"]},
               {"doc_id": "2023-beta-brain.pdf", "value": 860,
                "unit": "人", "evidence_ids": ["E3"]}])
    out = verify_one(comp)
    assert out["verified"]
    text, actual, _m, check = p2.render_answer(out["verified"], [], [],
                                               "verified")
    assert {a["source"] for a in actual} == {
        "2021-alpha-brain.pdf", "2023-beta-brain.pdf"} and check["ok"]
    one_side = dict(comp, sides=comp["sides"][:1],
                    evidence_ids=["E1"])
    assert not verify_one(one_side)["verified"]


def test_cross_page_group_and_shared_page_mapping():
    chunks = [
        {"source": "2020-gamma.pdf", "page": 2, "chunk_id": "g2",
         "text": "Gamma participants were recruited from two sites."},
        {"source": "2020-gamma.pdf", "page": 3, "chunk_id": "g3",
         "text": "The final Gamma sample included 512 participants."},
    ]
    ev = p2.build_sent_evidence(chunks)
    c = claim(doc_id="2020-gamma.pdf", object="Gamma", value=512,
              text="Gamma 最终样本纳入 512 人。", evidence_ids=["E1", "E2"],
              quote="included 512 participants")
    out = p2.verify_claims([c], ev, [])
    assert out["verified"]
    text, actual, mapping, check = p2.render_answer(
        out["verified"], [], [], "verified")
    # 跨页组完整：两页都保留
    assert [a["page"] for a in actual] == [2, 3] and check["ok"]
    # 两断言共用同页：各自映射保留，正文引用去重合并
    c2 = claim(claim_id="c2", field="age", value=52.4, unit="岁",
               text="Alpha 队列平均年龄 52.4 岁。", evidence_ids=["E1"],
               quote="mean age of 52.4 years")
    out2 = p2.verify_claims([claim(), c2], sent(), [])
    text2, actual2, mapping2, check2 = p2.render_answer(
        out2["verified"], [], [], "verified")
    assert len(mapping2) == 2 and len(actual2) == 1 and check2["ok"]
    assert text2.count("[来源：2021-alpha-brain.pdf p.3]") == 2


def test_candidate_not_sent_never_in_citations():
    # 候选里有但未送模的片段不能被引用/纠错选中
    ev = sent()[:1]
    out = p2.verify_claims(
        [claim(doc_id="2023-beta-brain.pdf", object="Beta cohort",
               value=860, text="Beta 队列纳入 860 人。",
               evidence_ids=["E3"], quote="")], ev, [])
    assert not out["verified"]


def test_structured_parse_and_missing_field():
    draft = json.dumps({"fields": [
        {"task_id": "", "field": "sample_size",
         "doc_id": "2021-alpha-brain.pdf", "status": "answered",
         "claims": [claim()]},
        {"task_id": "", "field": "age", "doc_id": "2023-beta-brain.pdf",
         "status": "missing", "missing_reason": "no_evidence",
         "claims": []}],
        "background": [], "refusal": False}, ensure_ascii=False)
    parsed = p2.parse_structured(draft)
    assert parsed["ok"] and len(parsed["claims"]) == 1
    assert parsed["declared_missing"][0]["field"] == "age"
    assert not p2.parse_structured("这不是 JSON")["ok"]
