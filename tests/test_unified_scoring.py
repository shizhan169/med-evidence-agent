"""独立虚构记录。只验证规则的不变性和反例，不使用真实题库。"""
import pytest

from eval import scoring


def fact(text, unit="人", source="red.pdf", page=7, **extra):
    return dict(text=text, units=unit, evidence_groups=[[dict(source=source, page=page)]], **extra)


def score(facts, answer, **extra):
    return scoring.score_record({"id": "toy", "required_facts": facts},
                                {"answer_status": "verified", "answer": answer, **extra})


A, B = "[来源：red.pdf p.7]", "[来源：blue.pdf p.8]"


@pytest.mark.parametrize("target,unit,answer,expected", [
    ("21 人", "人", "21 名志愿者", "pass"),
    ("21 人", "人", "21 次，另有人工复查", "fail"),
    ("21 人", "人", "数量为 21，另有人工复查", "needs_review"),
    ("11 次", "次", "十一次采集", "pass"),
    ("7 天", "天", "见附录", "fail"),
    ("7 次", "次", "使用 XR7 传感器", "fail"),
    ("7 次", "次", "7. 记录次数未知", "fail"),
    ("2011 人", "人", "试验于 2011 年结束", "fail"),
    ("2011 人", "人", "共 2,011 名", "pass"),
    ("7–12 天", "天", "持续 7-12 日", "pass"),
    ("2.5 小时", "小时", "2.5 h", "pass"),
    ("误差下降 12%", "%", "误差上升 12%", "fail"),
    ("误差下降 12%", "%", "误差降低了百分之12", "pass"),
    ("完成 47 次，涉及 18 人", "人/次", "涉及47人，完成18次", "fail"),
    ("红组 13 人，蓝组 13 人", "人", "只有13人", "fail"),
    ("样本间差异显著", "qualitative", "样本间差异不显著", "fail"),
    ("甲组共 9 人", "人", "甲组共7人，乙组共9人", "fail"),
    ("甲组31人，乙组47人", "人", "甲组纳入47人，乙组纳入31人", "fail"),
    ("甲组31人", "人", "纳入31人", "needs_review"),
    ("合格率超过63%", "%", "合格率不到63%", "fail"),
    ("噪声不超过17%", "%", "噪声至多17%", "pass"),
    ("噪声不超过17%", "%", "噪声为17%", "needs_review"),
    ("一个桶表示一次试验", "qualitative", "一个灯亮表示一次故障", "needs_review"),
    ("站点A 41台，站点B 67台", "台", "站点A用了67台，站点B用了41台", "fail"),
    ("工作时长 63 天", "天", "时长并非63天，而是32天", "fail"),
    ("工作时长 32 天", "天", "时长并非63天，而是32天", "pass"),
])
def test_local_quantities(target, unit, answer, expected):
    row = score([fact(target, unit)], answer + A)
    assert row["required_facts"][0]["verdict"] == expected


def test_absolute_tolerance_does_not_expand_with_magnitude():
    f = fact("耗时 80 小时", "小时", tolerance="±0.1")
    assert score([f], "80.09小时" + A)["fully_correct"]
    assert not score([f], "81小时" + A)["fully_correct"]
    relative = fact("耗时35小时", "小时", tolerance="±5%")
    assert score([relative], "36小时" + A)["fully_correct"]
    assert not score([relative], "40小时" + A)["fully_correct"]


def test_no_credit_for_value_swaps_cached_citations_or_borrowed_pages():
    facts = [fact("37 人"), fact("62 人", source="blue.pdf", page=8)]
    assert score(facts, f"37人{A}，62人{B}")["fully_correct"]
    swapped = score(facts, f"62人{A}，37人{B}")
    assert swapped["citation_status"] == "full"
    assert swapped["fact_coverage"] == 0 and not swapped["fully_correct"]
    assert not score(facts[:1], f"37人{B}。其他说明{A}")["fully_correct"]
    assert not score(facts[:1], f"37人。其他说明{A}")["fully_correct"]
    stale = score(facts[:1], "37人", actual_citations=[{"source": "red.pdf", "page": 7}])
    assert stale["citation_status"] == "miss"


def test_split_claims_need_linked_evidence_and_can_be_reordered():
    f = fact("51 人，94 次", "人/次")
    for s in (f"51名。{A}\n共94次{A}", f"94次{A}。另有51人{A}"):
        assert score([f], s)["fully_correct"]
    assert not score([f], f"51人{A}。94次{B}")["fully_correct"]
    assert not score([f], f"51人{A}。无关{B}。94次{A}")["fully_correct"]
    later = score([fact("94 次", "次")], f"51人{A}。94次{A}")
    left, right = later["required_facts"][0]["claim_span"]
    assert f"51人{A}。94次{A}"[left:right] == "94次"


def test_complete_alternative_group_and_ambiguous_citations():
    both = [{"source": "red.pdf", "page": 7}, {"source": "blue.pdf", "page": 8}]
    f = dict(text="6 人", units="人", evidence_groups=[both, [{"source": "z.pdf", "page": 1}]])
    assert score([f], f"6人{A}{B}")["fully_correct"]
    assert score([f], "6人[来源：z.pdf p.1]")["fully_correct"]
    assert not score([f], f"6人{A}")["fully_correct"]
    assert not score([fact("6 人")], f"6人{A}{B}")["fully_correct"]


def test_fixed_denominator_includes_unknowns_missing_errors_and_refusals():
    q = {"id": "one", "required_facts": [fact("5 人"), fact("仪器稳定", "qualitative")]}
    bank = [q, {"id": "two", "required_facts": [fact("3 人")]}, {**q, "id": "three"}]
    ok = scoring.score_record(q, {"answer_status": "verified", "answer": f"5人{A}"})
    refused = scoring.score_record(bank[1], {"answer_status": "refused", "answer": "无法回答。"})
    metrics = scoring.summarize_scores([ok, refused], bank)
    assert (metrics["facts_total"], metrics["facts_pass"], metrics["facts_needs_review"],
            metrics["facts_fail"], metrics["fact_coverage"]) == (5, 1, 1, 3, 0.2)
    assert metrics["status_counts"]["error"] == 1 and metrics["false_refusals"] == 1
    with pytest.raises(ValueError):
        scoring.summarize_scores([{**ok, "scorer_version": "other"}], bank)


def test_conflicting_terminal_is_separate_from_refusal_and_fabrication():
    result = scoring.score_record({"id": "unknown", "answerable": False},
                                  {"answer_status": "verified", "answer": "无法回答这个问题。"})
    assert result["status"] == "verified" and result["status_conflict"]
    assert result["fully_correct"] is result["fabrication"] is result["refusal_correct"] is None


def test_partial_refusal_order_does_not_erase_the_supported_fact():
    valid, refused = f"使用了41台仪器{A}", f"无法回答是否有17个零件{B}"
    for text in (valid + "。" + refused, refused + "。" + valid):
        result = score([fact("41台", "台"), fact("17个", "个", "blue.pdf", 8)], text)
        assert result["status_conflict"] and result["fully_correct"] is None
        assert [f["verdict"] for f in result["required_facts"]] == ["pass", "fail"]
