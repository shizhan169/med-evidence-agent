"""P2 配对后通用缺陷修复（独立合成样例，不针对开发题）。

配对验收暴露的通用故障类：非图表结论误填 figure_no 被图号核查误杀；
歧义文献有已核查结论却整题拒答丢弃；字段标签同义（中文）不覆盖；
限定标记在正文顺带提及被误判错配。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import p2_verify as p2
from tests.test_p2_verify import claim, sent


def test_incidental_figure_no_on_text_claim_not_chart_checked():
    c = claim(figure_no="2", panel="A")
    out = p2.verify_claims([c], sent(), [])
    assert out["verified"]


def test_chart_claim_still_panel_checked():
    bad = claim(field="figure", doc_id="2023-beta-brain.pdf",
                object="Figure 2", metric="hippocampal volume",
                value=None, unit="cm3",
                text="图 2 面板 A 显示海马体积（cm3）随年龄变化。",
                evidence_ids=["E4"],
                quote="Panel A shows cortical thickness",
                figure_no="2", panel="A")
    assert not p2.verify_claims([bad], sent(), [])["verified"]


def test_ambiguous_doc_with_verified_claim_is_partial_not_refused():
    chunks = [
        {"source": "2022-rutherford-a.pdf", "page": 1, "chunk_id": "r1",
         "text": "The Rutherford sample included 58,836 participants."},
        {"source": "2022-rutherford-b.pdf", "page": 1, "chunk_id": "r2",
         "text": "Another Rutherford analysis included 1,000 participants."},
    ]
    ev = p2.build_sent_evidence(chunks)
    c = claim(doc_id="2022-rutherford-a.pdf", object="Rutherford",
              value=58836, text="Rutherford 样本纳入 58836 人。",
              evidence_ids=["E1"], quote="included 58,836 participants")
    draft = json.dumps({"fields": [
        {"field": "sample_size", "doc_id": "2022-rutherford-a.pdf",
         "status": "answered", "claims": [c]}],
        "background": [], "refusal": False}, ensure_ascii=False)
    r = p2.process_draft(draft, query="Rutherford 2022 的样本量是多少？",
                         subtasks=[], sent=ev)
    assert r["status"] == "partial"
    assert "58836" in r["final"]
    assert "部分回答" in r["final"]


def test_chinese_field_label_covers_unit():
    c = claim(field="样本量")
    draft = json.dumps({"fields": [
        {"field": "样本量", "doc_id": "2021-alpha-brain.pdf",
         "status": "answered", "claims": [c]},
        {"field": "样本量", "doc_id": "2023-beta-brain.pdf",
         "status": "answered",
         "claims": [claim(claim_id="c2", field="样本量",
                          doc_id="2023-beta-brain.pdf",
                          object="Beta cohort", value=860,
                          text="Beta 队列纳入 860 人。",
                          evidence_ids=["E3"],
                          quote="included 860 participants")]}],
        "background": [], "refusal": False}, ensure_ascii=False)
    r = p2.process_draft(
        draft, query="Alpha 2021 和 Beta 2023 两篇研究的样本量分别是多少？",
        subtasks=[], sent=sent())
    assert r["status"] == "verified"


def test_incidental_qualifier_mention_in_text_not_mismatch():
    # 正文顺带提及健康人群，结论本身是样本量；证据句含患者词不算错配
    chunks = [{"source": "2021-alpha-brain.pdf", "page": 3,
               "chunk_id": "a3",
               "text": "The Alpha cohort included 1,240 participants; "
                       "patients with dementia were excluded."}]
    ev = p2.build_sent_evidence(chunks)
    c = claim(text="Alpha 健康队列纳入 1240 人。", qualifiers="",
              evidence_ids=["E1"], quote="included 1,240 participants")
    out = p2.verify_claims([c], ev, [])
    assert out["verified"]
