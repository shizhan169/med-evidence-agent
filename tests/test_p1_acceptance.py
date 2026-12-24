"""P1 独立验收样例（新名字/数值/页序）+ A-D 对照 + 隔离检查。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.p1_isolated import build_scenarios, run_abcd


def test_abcd_acceptance_criteria():
    for variant in ("dev", "acceptance"):
        results = run_abcd(variant)
        for name, groups in results.items():
            for group in "BCD":
                m = groups[group]
                assert m["attribution_loss"] == 0, (variant, name, group)
                assert m["main_demotions"] == 0, (variant, name, group)
                assert not m["over_budget"], (variant, name, group)
                assert m["duplicate_selected"] == 0, (variant, name, group)
            # 双侧证据：A 被重复段挤掉一侧，B/C/D 双侧到达
            if name == "cross_doc_duplicates":
                assert groups["A"]["gold_sent"] == 1
                assert groups["B"]["gold_sent"] == 2
                assert groups["D"]["gold_sent"] == 2
            if name == "budget_unsatisfiable":
                assert groups["D"]["uncovered"][0]["reason"] == "budget_exhausted"
            if name in ("author_only_page", "other_cohort_number"):
                # 错页/作者页/错误队列不标支持，未覆盖有原因
                for group in "CD":
                    assert groups[group]["uncovered"], (variant, name, group)
                    assert not any(v["supported_claimed"]
                                   for v in groups[group]["fields"].values())
            if name == "same_year_ambiguous":
                docs = groups["C"]["documents"]
                assert docs and all(d["status"] == "ambiguous" for d in docs)
                assert groups["D"]["skipped"][0]["reason"] == "ambiguous_document"
            if name == "refill_deep_gold":
                assert groups["C"]["gold_sent"] == 0
                assert groups["D"]["gold_sent"] == 1
                assert groups["D"]["calls"] == 1  # 只补检一次


def test_order_independence():
    # 调换文献/片段顺序、文件名顺序，C 组覆盖不变
    from eval.p1_isolated import _run_c
    for scenario in build_scenarios("acceptance"):
        sel1, _ = _run_c(scenario)
        shuffled = dict(scenario)
        shuffled["chunks"] = list(reversed(scenario["chunks"]))
        sel2, _ = _run_c(shuffled)
        assert {c["chunk_id"] for c in sel1} == {c["chunk_id"] for c in sel2}, \
            scenario["name"]


def test_runtime_does_not_read_question_bank():
    # 运行侧不得读题库/金标准/冻结集（延续 P0 静态检查口径）
    for path in (ROOT / "app").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for forbidden in ("dev_v3", "test_questions_frozen", "gold_answer",
                          "agg.CAND", "agg.BASE"):
            assert forbidden not in text, (path.name, forbidden)
