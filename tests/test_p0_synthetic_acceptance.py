"""P0 独立验收样例：与开发样例分离的新名字/数值/页序/问法。

生成规则：种子 77123 确定性生成数值；虚拟作者 Zorblat/Quenby（同名
同年两篇）、页序打乱。实现完成后运行，不参与调参。另含隔离测试：
换外部 ID、调换评测顺序，运行侧请求与评分不变。
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import rescore, scoring_v2  # noqa: E402

_rng = random.Random(77123)
N1 = _rng.randrange(300, 900)          # 队列人数
N2 = _rng.randrange(100, 299)          # 对照人数
RATE = round(_rng.uniform(0.2, 0.9), 2)
PAGE_A = _rng.choice([7, 9, 11])
PAGE_B = _rng.choice([2, 4, 6])


def fact(fid, text, source, page, units="", tol="exact", groups=None):
    return {"id": fid, "text": text, "units": units, "tolerance": tol,
            "evidence_groups": groups or [[{"source": source, "page": page,
                                            "quote": "virtual"}]]}


def q(facts, **over):
    base = {"id": "A001", "question": "验收虚拟问题？",
            "primary_type": "single", "answerable": True,
            "required_facts": facts, "allowed_routes": ["retriever"],
            "required_tools": [], "forbidden_tools": [], "source_papers": []}
    base.update(over)
    return base


def res(answer, status="verified"):
    return {"answer": answer, "answer_status": status,
            "verified": status == "verified",
            "trace": {"route": {"task_type": "simple"}, "tool_calls": []}}


ALPHA = "2098-zorblat-cohort-alpha.pdf"
BETA = "2098-zorblat-cohort-beta.pdf"   # 同名同年不同篇


def test_same_author_same_year_two_papers_not_mixed():
    qq = q([fact("fa", f"Alpha 队列纳入 {N1} 名参与者", ALPHA, PAGE_A, "人"),
            fact("fb", f"Beta 队列纳入 {N2} 名参与者", BETA, PAGE_B, "人")],
           primary_type="cross")
    good = scoring_v2.score_record_v2(qq, res(
        f"Alpha 队列纳入 {N1} 名参与者 [来源：{ALPHA} p.{PAGE_A}]；"
        f"Beta 队列纳入 {N2} 名参与者 [来源：{BETA} p.{PAGE_B}]。"))
    assert [f["verdict"] for f in good["facts"]] == ["pass", "pass"], good
    swapped = scoring_v2.score_record_v2(qq, res(
        f"Alpha 队列纳入 {N2} 名参与者 [来源：{ALPHA} p.{PAGE_A}]；"
        f"Beta 队列纳入 {N1} 名参与者 [来源：{BETA} p.{PAGE_B}]。"))
    assert [f["verdict"] for f in swapped["facts"]] == ["fail", "fail"]


def test_cross_page_group_and_shared_number():
    qq = q([fact("f1", f"两组各 {N2} 名参与者完成随访", ALPHA, PAGE_A, "人",
                 groups=[[{"source": ALPHA, "page": PAGE_A, "quote": ""},
                          {"source": ALPHA, "page": PAGE_A + 1, "quote": ""}]])])
    out = scoring_v2.score_record_v2(qq, res(
        f"患者组与对照组各 {N2} 名参与者完成随访 "
        f"[来源：{ALPHA} p.{PAGE_A}] [来源：{ALPHA} p.{PAGE_A + 1}]。"))
    assert out["facts"][0]["verdict"] == "pass", out
    half = scoring_v2.score_record_v2(qq, res(
        f"两组各 {N2} 名参与者完成随访 [来源：{ALPHA} p.{PAGE_A}]。"))
    assert half["facts"][0]["verdict"] == "fail"


def test_insufficient_evidence_and_wrong_unit_and_fault():
    qq = q([fact("f1", f"队列纳入 {N1} 名参与者", ALPHA, PAGE_A, "人")])
    refused = scoring_v2.score_record_v2(
        qq, res("无法回答，现有片段未给出样本量。", status="refused"))
    assert refused["refusal_correct"] is False
    wrong_unit = scoring_v2.score_record_v2(qq, res(
        f"队列完成 {N1} 次扫描 [来源：{ALPHA} p.{PAGE_A}]。"))
    assert wrong_unit["facts"][0]["verdict"] == "fail"
    fault = scoring_v2.score_record_v2(
        qq, res("[系统故障] 检索超时", status="error"))
    assert fault["status"] == "error" and fault["fully_correct"] is False


def test_direction_bound_qualitative_half():
    qq = q([fact("f1", f"白质体积年均下降 {RATE}%", ALPHA, PAGE_A, "%/年",
                 tol="±0.05"),
            fact("f2", "偏离与症状严重程度不相关", ALPHA, PAGE_A,
                 "qualitative")])
    good = scoring_v2.score_record_v2(qq, res(
        f"白质体积每年下降 {RATE}% [来源：{ALPHA} p.{PAGE_A}]；"
        f"偏离与症状严重程度不相关 [来源：{ALPHA} p.{PAGE_A}]。"))
    assert [f["verdict"] for f in good["facts"]] == ["pass", "pass"], good
    half = scoring_v2.score_record_v2(qq, res(
        f"白质体积每年下降 {RATE}% [来源：{ALPHA} p.{PAGE_A}]。"))
    assert half["fully_correct"] is False
    flipped = scoring_v2.score_record_v2(qq, res(
        f"白质体积每年上升 {RATE}% [来源：{ALPHA} p.{PAGE_A}]；"
        f"偏离与症状严重程度相关 [来源：{ALPHA} p.{PAGE_A}]。"))
    assert [f["verdict"] for f in flipped["facts"]] == ["fail", "fail"]


def test_isolation_eval_order_and_external_id():
    """调换评测文件顺序、换外部 ID：评分不变。"""
    qs = [q([fact("f1", f"队列 {N1} 人", ALPHA, PAGE_A, "人")], id="A001",
            question="甲题？"),
          q([fact("f2", f"对照 {N2} 人", BETA, PAGE_B, "人")], id="A002",
            question="乙题？")]
    recs = [{"id": "A001", "question": "甲题？",
             "result": res(f"队列 {N1} 人 [来源：{ALPHA} p.{PAGE_A}]。")},
            {"id": "A002", "question": "乙题？",
             "result": res(f"对照 {N2} 人 [来源：{BETA} p.{PAGE_B}]。")}]
    forward = rescore.rescore(qs, recs)
    shuffled = rescore.rescore(list(reversed(qs)), list(reversed(recs)))
    assert forward["legacy_summary"] == shuffled["legacy_summary"]
    assert forward["v2_summary"] == shuffled["v2_summary"]
    # 换外部 ID（题号/事实号）不改变判定
    qs2 = [dict(qs[0], id="X999",
                required_facts=[dict(qs[0]["required_facts"][0], id="X-F")])]
    recs2 = [dict(recs[0], id="X999")]
    renamed = rescore.rescore(qs2, recs2)
    assert renamed["cases"][0]["v2"]["facts"][0]["verdict"] == "pass"
    assert renamed["legacy_summary"]["facts"] == "1/1"
