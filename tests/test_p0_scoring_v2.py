"""P0 新评分器开发样例（虚拟论文/作者/数值，与开发题无关）。

覆盖执行书正反例清单：单位同义、方向反转、区间端点、容差边界内外、
页码碰撞、跨篇借数、工具包名错误但时长正确、同页错段、非指定页
等价支持（待复核）、定性漏否定、仅答半题、同页多次引用、同名同年、
共用数字、证据不全、错误单位、技术故障、真实年份与样本量保留。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import scoring_v2  # noqa: E402


def q(facts, **over):
    base = {
        "id": "V001", "question": "虚拟问题？", "primary_type": "single",
        "answerable": True, "required_facts": facts,
        "allowed_routes": ["retriever"], "required_tools": [],
        "forbidden_tools": [], "source_papers": [],
    }
    base.update(over)
    return base


def fact(fid, text, source="2099-virt-alpha.pdf", page=3, units="", tol="exact",
         groups=None):
    return {"id": fid, "text": text, "units": units, "tolerance": tol,
            "evidence_groups": groups or [[{"source": source, "page": page,
                                            "quote": "virtual quote"}]]}


def res(answer, status="verified"):
    return {"answer": answer, "answer_status": status,
            "verified": status == "verified",
            "trace": {"route": {"task_type": "simple"}, "tool_calls": []}}


def verdict(question, answer, status="verified"):
    out = scoring_v2.score_record_v2(question, res(answer, status))
    return out, out["facts"][0]


# ---- 单位同义 / 人数归一 ----

def test_person_unit_synonyms_pass():
    for ans in ["该队列共纳入 456 名参与者 [来源：2099-virt-alpha.pdf p.3]。",
                "该队列共纳入 456 名受试者 [来源：2099-virt-alpha.pdf p.3]。",
                "该队列样本量为 456 人 [来源：2099-virt-alpha.pdf p.3]。"]:
        _, f = verdict(q([fact("f1", "队列共纳入 456 名参与者", units="人")]), ans)
        assert f["verdict"] == "pass", (ans, f)


def test_bare_n_not_auto_person():
    _, f = verdict(q([fact("f1", "队列共纳入 456 名参与者", units="人")]),
                   "该队列 N=456 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "needs_review"
    assert "n_ambiguous" in f["reasons"]


def test_person_vs_scan_unit_mismatch_fails():
    _, f = verdict(q([fact("f1", "共汇集 789 次 MRI 扫描", units="次")]),
                   "共汇集 789 名参与者 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"
    assert "unit_mismatch" in f["reasons"]


def test_scan_vs_visit_distinguished():
    _, f = verdict(q([fact("f1", "每人完成 4 次访视", units="次")]),
                   "每人完成 4 次扫描 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"


def test_bare_li_ambiguous_review():
    _, f = verdict(q([fact("f1", "共纳入 456 名参与者", units="人")]),
                   "共纳入 456 例 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "needs_review"


# ---- 方向 / 负号 ----

def test_direction_word_matches_negative():
    _, f = verdict(q([fact("f1", "颞叶体积变化率约 -0.6%/年", units="%/年",
                           tol="±0.15")]),
                   "颞叶体积每年下降约 0.6% [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f


def test_direction_reversed_fails():
    _, f = verdict(q([fact("f1", "颞叶体积变化率约 -0.6%/年", units="%/年",
                           tol="±0.15")]),
                   "颞叶体积每年上升约 0.6% [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"
    assert "direction_reversed" in f["reasons"]


def test_unicode_minus_normalized():
    _, f = verdict(q([fact("f1", "变化率 −0.65%/年", units="%/年")]),
                   "变化率为 -0.65%/年 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f


# ---- 区间 / 界限 / 容差 ----

def test_interval_endpoints_required():
    qq = q([fact("f1", "年龄范围 18 至 21 岁", units="岁")])
    _, ok = verdict(qq, "年龄范围为 18-21 岁 [来源：2099-virt-alpha.pdf p.3]。")
    assert ok["verdict"] == "pass", ok
    _, inside = verdict(qq, "年龄为 19 岁 [来源：2099-virt-alpha.pdf p.3]。")
    assert inside["verdict"] == "fail"


def test_bound_fact():
    qq = q([fact("f1", "同一脑区偏离比例不到 7%", units="%")])
    _, ok = verdict(qq, "同一脑区偏离比例不到 7% [来源：2099-virt-alpha.pdf p.3]。")
    assert ok["verdict"] == "pass", ok
    _, inside = verdict(qq, "同一脑区偏离比例为 6.5% [来源：2099-virt-alpha.pdf p.3]。")
    assert inside["verdict"] == "needs_review"
    _, over = verdict(qq, "同一脑区偏离比例不到 9% [来源：2099-virt-alpha.pdf p.3]。")
    assert over["verdict"] == "fail"


def test_tolerance_boundary_inclusive_and_outside():
    qq = q([fact("f1", "峰值年龄约 30.0 岁", units="岁", tol="±0.5")])
    _, edge = verdict(qq, "峰值年龄约 30.5 岁 [来源：2099-virt-alpha.pdf p.3]。")
    assert edge["verdict"] == "pass", edge
    _, out = verdict(qq, "峰值年龄约 30.6 岁 [来源：2099-virt-alpha.pdf p.3]。")
    assert out["verdict"] == "fail"


def test_relative_tolerance_only_when_explicit():
    # ±0.5 是绝对容差：100 的 0.5% 是 0.5，恰在界内；101 超出绝对容差，
    # 若误按相对（50%）会放行——必须判失败。
    qq = q([fact("f1", "样本量 100 人", units="人", tol="±0.5")])
    _, f = verdict(qq, "样本量 101 人 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"
    qq2 = q([fact("f1", "样本量 100 人", units="人", tol="±5%")])
    _, f2 = verdict(qq2, "样本量 104 人 [来源：2099-virt-alpha.pdf p.3]。")
    assert f2["verdict"] == "pass", f2


# ---- 页码碰撞 / 跨篇借数 / 同指 ----

def test_page_number_not_counted_as_value():
    # 答案只有引用页码 p.3 与文件名年份，没有真实数值 3 人
    _, f = verdict(q([fact("f1", "亚组共 3 人", units="人")]),
                   "亚组规模见原文 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"


def test_list_ordinal_not_counted():
    _, f = verdict(q([fact("f1", "亚组共 2 人", units="人")]),
                   "1. 亚组情况如下 [来源：2099-virt-alpha.pdf p.3]\n"
                   "2. 其他说明 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"


def test_cross_paper_number_borrowing_fails_joint():
    qq = q([
        fact("fa", "甲队列纳入 111 名参与者", source="2099-virt-alpha.pdf",
             page=3, units="人"),
        fact("fb", "乙队列纳入 222 名参与者", source="2099-virt-beta.pdf",
             page=5, units="人"),
    ], primary_type="cross")
    out = scoring_v2.score_record_v2(qq, res(
        "甲队列纳入 222 名参与者 [来源：2099-virt-alpha.pdf p.3]；"
        "乙队列纳入 111 名参与者 [来源：2099-virt-beta.pdf p.5]。"))
    assert [f["verdict"] for f in out["facts"]] == ["fail", "fail"], out


def test_content_and_citation_must_share_claim():
    qq = q([fact("f1", "队列纳入 456 名参与者", units="人")])
    _, f = verdict(qq, "队列纳入 456 名参与者。方法细节见原文 "
                       "[来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"
    assert "split_assertion" in f["reasons"]
    assert f["content"] == "pass" and f["strict_page_hit"] is False


def test_same_page_multiple_citations_and_facts():
    qq = q([
        fact("f1", "患者组 300 名", units="人"),
        fact("f2", "对照组 280 名", units="人"),
    ])
    out = scoring_v2.score_record_v2(qq, res(
        "患者组 300 名 [来源：2099-virt-alpha.pdf p.3]，"
        "对照组 280 名 [来源：2099-virt-alpha.pdf p.3]。"))
    assert [f["verdict"] for f in out["facts"]] == ["pass", "pass"], out
    assert out["citation_strict"] == {"hit": 1, "total": 1}


def test_same_page_wrong_segment_group_conflict():
    # 同页两个群体共用页码，数值绑错组别
    qq = q([fact("f1", "患者组 300 名", units="人")])
    _, f = verdict(qq, "对照组 300 名 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] in ("fail", "needs_review")
    assert f["verdict"] != "pass"


def test_shared_number_two_groups():
    qq = q([
        fact("f1", "患者组 300 名", units="人"),
        fact("f2", "对照组 300 名", units="人"),
    ])
    out = scoring_v2.score_record_v2(qq, res(
        "患者组与对照组各 300 名 [来源：2099-virt-alpha.pdf p.3]。"))
    assert all(f["verdict"] == "pass" for f in out["facts"]), out


def test_non_designated_page_is_semantic_candidate_not_pass():
    qq = q([fact("f1", "队列纳入 456 名参与者", units="人", page=3)])
    _, f = verdict(qq, "队列纳入 456 名参与者 [来源：2099-virt-alpha.pdf p.7]。")
    assert f["verdict"] == "fail"
    assert f["strict_page_hit"] is False
    assert f["semantic_support"] == "needs_review"


def test_multi_page_group_must_be_complete_in_claim():
    qq = q([fact("f1", "队列纳入 456 名参与者", units="人",
                 groups=[[{"source": "2099-virt-alpha.pdf", "page": 3, "quote": ""},
                          {"source": "2099-virt-alpha.pdf", "page": 4, "quote": ""}]])])
    _, half = verdict(qq, "队列纳入 456 名参与者 [来源：2099-virt-alpha.pdf p.3]。")
    assert half["verdict"] == "fail"
    _, full = verdict(qq, "队列纳入 456 名参与者 [来源：2099-virt-alpha.pdf p.3] "
                          "[来源：2099-virt-alpha.pdf p.4]。")
    assert full["verdict"] == "pass", full


# ---- 定性事实 ----

def test_qualitative_negation():
    qq = q([fact("f1", "偏离模式与诊断类别不相关", units="qualitative")])
    _, ok = verdict(qq, "偏离模式与诊断类别不相关 [来源：2099-virt-alpha.pdf p.3]。")
    assert ok["verdict"] == "pass", ok
    _, flipped = verdict(qq, "偏离模式与诊断类别相关 [来源：2099-virt-alpha.pdf p.3]。")
    assert flipped["verdict"] == "fail"


def test_qualitative_undecidable_is_review_not_pass():
    qq = q([fact("f1", "该方法对站点差异做了校正", units="qualitative")])
    _, f = verdict(qq, "该研究处理了多站点数据 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "needs_review"
    assert f["missing"]


def test_half_answer_fails_fully_correct():
    qq = q([
        fact("f1", "患者组 300 名", units="人"),
        fact("f2", "对照组 280 名", units="人"),
    ])
    out = scoring_v2.score_record_v2(
        qq, res("患者组 300 名 [来源：2099-virt-alpha.pdf p.3]。"))
    assert out["fully_correct"] is False
    assert out["facts"][1]["verdict"] == "fail"


# ---- 工具包名错误但时长正确（内容分开定位）----

def test_wrong_tool_name_right_duration_located():
    qq = q([fact("f1", "使用 VirtTool 处理耗时 12 小时", units="小时")])
    _, f = verdict(qq, "使用 OtherTool 处理耗时 12 小时 "
                       "[来源：2099-virt-alpha.pdf p.3]。")
    # 数值与单位对，但实体（工具名）不对：不得自动通过，须定位到实体缺项
    assert f["verdict"] == "needs_review"
    assert any("entity" in r for r in f["reasons"])


# ---- 真实年份与样本量保留 ----

def test_real_year_and_sample_size_kept():
    qq = q([fact("f1", "2020 年队列纳入 2022 名参与者", units="人")])
    _, ok = verdict(qq, "Virt 2020 年队列纳入 2022 名参与者 "
                        "[来源：2099-virt-alpha.pdf p.3]。")
    assert ok["verdict"] == "pass", ok
    # 只有作者年份 2020、样本量写错：不能拿年份补样本量
    _, bad = verdict(qq, "Virt 2020 的队列纳入 2020 名参与者 "
                         "[来源：2099-virt-alpha.pdf p.3]。")
    assert bad["verdict"] == "fail"


def test_author_year_masked_not_value():
    qq = q([fact("f1", "随访时长 2020 天", units="天")])
    _, f = verdict(qq, "Virt 2020 报告了随访结果 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "fail"


# ---- 状态 / 技术故障 / 证据不全 ----

def test_error_status_not_refusal():
    out = scoring_v2.score_record_v2(
        q([fact("f1", "队列 456 人", units="人")]),
        res("[系统故障] 超时", status="error"))
    assert out["status"] == "error"
    assert out["fully_correct"] is False


def test_missing_terminal_is_error():
    out = scoring_v2.score_record_v2(
        q([fact("f1", "队列 456 人", units="人")]),
        {"answer": "队列 456 人。", "trace": {}})
    assert out["status"] == "error"


def test_refused_answerable_is_false_refusal():
    out = scoring_v2.score_record_v2(
        q([fact("f1", "队列 456 人", units="人")]),
        res("无法回答，证据不足。", status="refused"))
    assert out["refusal_correct"] is False
    assert out["facts"][0]["verdict"] == "fail"


def test_needs_review_kept_in_denominator():
    qq = q([fact("f1", "该方法对站点差异做了校正", units="qualitative"),
            fact("f2", "队列 456 人", units="人")])
    out = scoring_v2.score_record_v2(qq, res(
        "该研究处理了多站点数据 [来源：2099-virt-alpha.pdf p.3]；"
        "队列 456 人 [来源：2099-virt-alpha.pdf p.3]。"))
    summary = scoring_v2.summarize_v2([out], [qq])
    assert summary["facts"] == "1/2"
    assert summary["facts_needs_review"] == 1
    assert out["fully_correct"] is None


def test_four_state_historical_not_observable():
    _, f = verdict(q([fact("f1", "队列 456 人", units="人")]),
                   "队列 456 人 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["four_state"]["candidate_present"] == "not_observable"
    assert f["four_state"]["sent_to_model"] == "not_observable"
    assert f["four_state"]["cited"] is True
    assert f["four_state"]["supported"] == "strict_page"


def test_claim_spans_are_half_open_and_locatable():
    ans = "队列 456 人 [来源：2099-virt-alpha.pdf p.3]。对照 280 人。"
    claims = scoring_v2.parse_claims(ans)
    for c in claims:
        assert ans[c["span"][0]:c["span"][1]] == c["text"]
    assert claims[0]["citations"] == [
        {"source": "2099-virt-alpha.pdf", "page": 3}]


def test_comma_clause_same_sentence_is_one_claim():
    qq = q([fact("f1", "皮层厚度低估最多 44%（60 岁）", units="%")])
    _, f = verdict(qq, "皮层厚度最多低估44%，出现在60岁 "
                       "[来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f


def test_citation_terminated_clauses_are_separate_claims():
    qq = q([fact("fa", "甲队列纳入 111 名参与者",
                 source="2099-virt-alpha.pdf", page=3, units="人"),
            fact("fb", "乙队列纳入 222 名参与者",
                 source="2099-virt-beta.pdf", page=5, units="人")],
           primary_type="cross")
    out = scoring_v2.score_record_v2(qq, res(
        "甲队列纳入 222 名参与者 [来源：2099-virt-alpha.pdf p.3]，"
        "乙队列纳入 111 名参与者 [来源：2099-virt-beta.pdf p.5]。"))
    assert [f["verdict"] for f in out["facts"]] == ["fail", "fail"], out


def test_adjacent_same_citation_claims_form_assertion_group():
    qq = q([fact("f1", "队列 456 人、15 个脑结构", units="人")])
    _, f = verdict(qq, "队列纳入 456 人 [来源：2099-virt-alpha.pdf p.3]。\n"
                       "分析了 15 个脑结构 [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f


def test_ci_interval_endpoints_inherit_fact_unit():
    qq = q([fact("f1", "GMV 在 5.9 岁达峰（95% CI 5.8–6.1）", units="岁",
                 tol="±0.1")])
    _, f = verdict(qq, "GMV 在 5.9 岁达峰（95% CI 5.8–6.1）"
                       "[来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f


def test_annual_average_rate_marker():
    qq = q([fact("f1", "全脑体积年均下降 0.4%", units="%/年", tol="±0.05")])
    _, f = verdict(qq, "全脑体积每年下降 0.4% [来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f


def test_qualitative_dual_polarity_two_claims():
    qq = q([fact("f1", "偏离程度与多动相关、与注意力不集中不相关",
                 units="qualitative")])
    out, f = verdict(qq, "偏离程度与多动症状相关 "
                         "[来源：2099-virt-alpha.pdf p.3]；"
                         "偏离程度与注意力不集中症状不相关 "
                         "[来源：2099-virt-alpha.pdf p.3]。")
    assert f["verdict"] == "pass", f
    _, half = verdict(qq, "偏离程度与多动症状相关 "
                          "[来源：2099-virt-alpha.pdf p.3]。")
    assert half["verdict"] != "pass"
