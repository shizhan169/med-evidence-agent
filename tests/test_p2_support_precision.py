"""虚构的双语证据，逐个替换单位、位置、方向和对象。"""
import pytest

from app.p2_verify import _supports


def supported(source, text, *, metadata=None, **fields):
    ev = dict(doc_id="2028-nivora.pdf", evidence_id="E1", text=source)
    ev.update(metadata or {})
    ok, reasons, ids = _supports(
        dict(doc_id=ev["doc_id"], text=text, **fields), [ev])
    assert (ids == ["E1"] and not reasons) if ok else (not ids and reasons)
    return ok


def test_plural_and_grouped_integer():
    source = "There were 4,681 participants."
    args = dict(field="sample_size", metric="受试者人数", unit="名", value=4681)
    assert supported(source, "受试者共4681名。", **args)
    assert not supported("There were 4,681 scans.", "受试者共4681名。", **args)
    assert not supported("There were 46.81 participants.", "受试者共4681名。", **args)


def test_all_numeric_targets_must_keep_their_units():
    source = "The cohort included 71 participants and 183 scans."
    assert not supported(source, "共71人，另有183人。", unit="人", value=71)
    assert not supported(source, "共7100人。", unit="人", value=7100)
    assert supported(source, "共71人。", unit="人", value=71)


@pytest.mark.parametrize("group", ["adults", "patients", "healthy controls"])
def test_population_terms_can_supply_a_count_but_an_age_cannot(group):
    args = dict(field="sample_size", metric="样本量", unit="名", value=65)
    assert supported(f"There were 65 {group}.", "共有65名受试者。", **args)
    assert not supported(f"The {group} were 65 years old.", "共有65名受试者。", **args)
    assert supported(f"The {group} were 65 years old.", "年龄为65岁。",
                     field="age", metric="年龄", unit="岁", value=65)


def test_age_range_and_units():
    args = dict(field="age", metric="年龄", unit="岁", value="12–37")
    assert supported("Ages ranged from 12 to 37 years.", "年龄为12–37岁。", **args)
    assert supported("Ages ranged between 12 and 37 years.", "年龄为12–37岁。", **args)
    assert not supported("Ages ranged from 12 to 37 months.", "年龄为12–37岁。", **args)
    assert not supported("Ages ranged between 12 and 37 months.", "年龄为12–37岁。", **args)


def test_time_and_group_in_same_sentence():
    source = "At baseline there were 87 patients; at follow-up there were 52 patients."
    assert supported(source, "随访时有52名患者。", object="患者", time="随访",
                     value=52, unit="人")
    assert not supported(source, "基线有52名患者。", object="患者", time="基线",
                         value=52, unit="人")
    assert not supported("58 controls and 32 patients.", "患者58人。",
                         object="患者", value=58, unit="人")


@pytest.mark.parametrize("number", ["−1.7", "-1.70"])
def test_signed_annual_rate(number):
    source = f"Annual hippocampal volume change was {number}%."
    args = dict(metric="海马体积", field="result", unit="%/年", value=1.7)
    assert supported(source, "海马体积每年下降1.7%。", **args)
    assert not supported(source, "海马体积每年上升1.7%。", **args)
    assert not supported(source.replace("Annual", "Monthly"),
                         "海马体积每年下降1.7%。", **args)


def test_same_number_different_metric_and_missing_original():
    source = "Hippocampal volume was 6.7 cm³."
    args = dict(field="result", value=6.7, unit="cm³", quote=source)
    assert supported(source, "海马体积为6.7 cm³。", metric="海马体积", **args)
    assert not supported(source, "杏仁核体积为6.7 cm³。", metric="杏仁核体积", **args)
    assert not supported(source, "海马体积为6.7 mm³。", metric="海马体积",
                         value=6.7, unit="mm³")


def test_panel_scoped_by_value_and_metric():
    source = "Figure 7. (A) Hippocampal volume 4.8 cm³. (B) Amygdala volume 1.2 cm³."
    args = dict(field="figure", figure_no="7", panel="A", metric="海马体积", unit="cm³")
    assert supported(source, "图7A 海马体积4.8 cm³。", value=4.8, **args)
    assert not supported(source, "图7A 海马体积1.2 cm³。", value=1.2, **args)
    assert not supported(source, "图7B 海马体积4.8 cm³。", value=4.8, **args)


def test_metadata_panel_and_curve():
    source = "Blue curve: mean age 31 years. Red curve: mean age 42 years."
    args = dict(field="figure", figure_no="8", panel="B", metric="平均年龄",
                object="蓝线", unit="岁", value=31)
    meta = dict(figure_no=8, panel="B", source_type="chart")
    assert supported(source, "图8B 蓝线平均年龄31岁。", metadata=meta, **args)
    assert not supported(source, "图8B 蓝线平均年龄31岁。",
                         metadata=dict(meta, panel="C"), **args)
    assert not supported(source, "图8B 蓝线平均年龄42岁。",
                         metadata=meta, **dict(args, value=42))


def test_different_time_cannot_supply_missing_value():
    source = "Participants reached a mean score of 81 at 6 months."
    assert not supported(source, "12个月时评分81分。", value=81, time="12个月")
    source += " The score was 94 at 12 months."
    assert not supported(source, "12个月时评分81分。", value=81, time="12个月")
    assert not supported(source, "6年时评分81分。", value=81, time="6年")
    assert supported(source, "6个月时评分81分。", value=81, time="6个月")


def test_conversion_only_for_explicit_fraction():
    args = dict(unit="%", value=23)
    assert supported("The proportion was 0.23.", "比例为23%。", **args)
    assert not supported("The proportion was 0.23%.", "比例为23%。", **args)
    assert not supported("The coefficient was 0.23.", "比例为23%。", **args)


def test_same_document_two_named_cohorts():
    source = "Orvio cohort included 241 people. Pelora cohort included 97 participants."
    args = dict(object="Orvio cohort", field="sample_size", unit="人")
    assert supported(source, "Orvio队列纳入241人。", value=241, **args)
    assert not supported(source, "Orvio队列纳入97人。", value=97, **args)


def test_qualitative_relation_requires_target_and_relation():
    source = "Hippocampal volume was not associated with age."
    assert supported(source, "海马体积与年龄无相关。", metric="海马体积", relation="不相关")
    assert not supported(source, "杏仁核体积与年龄无相关。", metric="杏仁核体积", relation="不相关")
    assert not supported("Hippocampal volume was measured.",
                         "海马体积与年龄相关。", metric="海马体积", relation="相关")
