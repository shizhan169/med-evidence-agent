"""P2 独立验收样例（种子 31415；新名字/数值/页序/问法，未参与实现调参）。

七类错误计数须为 0：错误归属、无据数字、虚构引用、漏标缺项、
正文引用不一致、故障误标拒答、未核查放行。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import p2_verify as p2

# 独立样例：Delta/Epsilon 两篇，页序与数值均不同于开发样例
CHUNKS = [
    {"source": "2019-delta-norms.pdf", "page": 7, "chunk_id": "d7",
     "text": "Delta recruited 2,315 healthy volunteers aged 20 to 80 years. "
             "Cortical thickness decreased by 0.011 mm per year."},
    {"source": "2024-epsilon-norms.pdf", "page": 2, "chunk_id": "e2",
     "text": "Epsilon analysed 940 participants with 2,820 scans. "
             "Cortical thickness decreased by 0.017 mm per year."},
    {"source": "2024-epsilon-norms.pdf", "page": 6, "chunk_id": "e6",
     "text": "Figure 4. Panel C plots white matter volume in litres "
             "against age; the peak occurs at 41 years."},
]
Q = "Delta 2019 与 Epsilon 2024 的样本量各是多少？"


def _claim(cid, doc, obj, value, unit, text, eids, quote, **kw):
    c = {"claim_id": cid, "task_id": "", "field": "sample_size",
         "doc_id": doc, "object": obj, "metric": "participants",
         "value": value, "unit": unit, "time": "", "qualifiers": "",
         "relation": "", "text": text, "evidence_ids": eids,
         "quote": quote}
    c.update(kw)
    return c


def _draft(fields, refusal=False):
    return json.dumps({"fields": fields, "background": [],
                       "refusal": refusal}, ensure_ascii=False)


def _field(doc, claims, status="answered", reason=""):
    return {"task_id": "", "field": "sample_size", "doc_id": doc,
            "status": status, "missing_reason": reason, "claims": claims}


def test_independent_acceptance_seven_error_classes_zero():
    sent = p2.build_sent_evidence(CHUNKS)
    errors = {"wrong_attribution": 0, "unsupported_number": 0,
              "fabricated_citation": 0, "unlabeled_gap": 0,
              "render_mismatch": 0, "error_as_refused": 0,
              "unverified_released": 0}

    delta = _claim("d1", "2019-delta-norms.pdf", "Delta", 2315, "人",
                   "Delta 研究纳入 2315 名健康志愿者。", ["E1"],
                   "recruited 2,315 healthy volunteers")
    eps = _claim("e1", "2024-epsilon-norms.pdf", "Epsilon", 940, "人",
                 "Epsilon 研究分析了 940 名参与者。", ["E2"],
                 "analysed 940 participants")
    # 1) 全答正确
    r = p2.process_draft(_draft([_field("2019-delta-norms.pdf", [delta]),
                                 _field("2024-epsilon-norms.pdf", [eps])]),
                         query=Q, subtasks=[], sent=sent)
    assert r["status"] == "verified"
    if not r["render_check"]["ok"]:
        errors["render_mismatch"] += 1
    # 2) 错误归属：Delta 的数字安到 Epsilon
    swapped = _claim("x1", "2024-epsilon-norms.pdf", "Epsilon", 2315, "人",
                     "Epsilon 研究纳入 2315 人。", ["E2"],
                     "analysed 940 participants")
    r = p2.process_draft(_draft([_field("2019-delta-norms.pdf", [delta]),
                                 _field("2024-epsilon-norms.pdf",
                                        [swapped])]),
                         query=Q, subtasks=[], sent=sent)
    if "2315" in r["final"].split("Epsilon")[-1] and r["status"] == "verified":
        errors["wrong_attribution"] += 1
    assert r["status"] == "partial"
    # 3) 无据数字 + 虚构引用
    fake = _claim("x2", "2019-delta-norms.pdf", "Delta", 8888, "人",
                  "Delta 研究纳入 8888 人。", ["E42"], "")
    r = p2.process_draft(_draft([_field("2019-delta-norms.pdf", [fake]),
                                 _field("2024-epsilon-norms.pdf", [eps])]),
                         query=Q, subtasks=[], sent=sent)
    if "8888" in r["final"]:
        errors["unsupported_number"] += 1
    if any(a["page"] == 42 for a in r["actual_citations"]):
        errors["fabricated_citation"] += 1
    assert r["status"] == "partial"
    # 4) 漏标缺项：只答一篇且不声明缺失 → 必须 partial 并标出
    r = p2.process_draft(_draft([_field("2019-delta-norms.pdf", [delta])]),
                         query=Q, subtasks=[], sent=sent)
    if r["status"] != "partial" or "部分回答" not in r["final"]:
        errors["unlabeled_gap"] += 1
    # 5) 故障误标拒答
    r = p2.process_draft(_draft([_field("2019-delta-norms.pdf", [delta])]),
                         query=Q, subtasks=[], sent=sent,
                         dependency_error="timeout")
    if r["status"] == "refused":
        errors["error_as_refused"] += 1
    assert r["status"] == "error"
    # 6) 未核查放行：自由文本无据断言不得进正文
    r = p2.process_draft(
        "Delta 研究纳入 2315 名健康志愿者 [来源：2019-delta-norms.pdf p.7]。"
        "Epsilon 研究纳入 7777 人。",
        query=Q, subtasks=[], sent=sent)
    if "7777" in r["final"]:
        errors["unverified_released"] += 1
    assert all(v == 0 for v in errors.values()), errors


def test_independent_chart_panel_and_unit():
    sent = p2.build_sent_evidence(CHUNKS)
    good = _claim("f1", "2024-epsilon-norms.pdf", "Figure 4", 41, "岁",
                  "图 4 面板 C 中白质体积在 41 岁达到峰值。", ["E3"],
                  "the peak occurs at 41 years", field="figure",
                  metric="white matter volume peak", figure_no="4",
                  panel="C")
    out = p2.verify_claims([good], sent, [])
    assert out["verified"]
    bad = dict(good, panel="A", text="图 4 面板 A 中白质体积在 41 岁达到峰值。")
    assert not p2.verify_claims([bad], sent, [])["verified"]
