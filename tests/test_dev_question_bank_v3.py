"""v3 S1 开发题库校验：dev 50 题 + 专项回归 6 题 + 迁移表。

只校验数据文件本身（计数/字段/证据/覆盖/拒答理由），不跑评测器、
不调用 LLM/VLM/PubMed。证据 quote 用 PyMuPDF 提取的 PDF 文本做
归一化子串校验（忽略大小写、标点、空白、连字），页码为 PDF 页码。
"""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "eval" / "datasets"
PAPERS = ROOT / "data" / "papers"

FIELDS = {
    "id", "legacy_id", "question", "primary_type", "answerable",
    "required_facts", "allowed_routes", "required_tools", "forbidden_tools",
    "refusal_reason", "similarity_group", "source_papers", "review",
}
EVIDENCE_FIELDS = {"source", "page", "quote", "figure", "panel",
                   "caption_page", "figure_page"}
TYPES = {"single", "cross", "chart", "refusal"}


def _load_jsonl(name):
    lines = (DATASETS / name).read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _dev_papers():
    return [line.strip() for line in
            (DATASETS / "dev.txt").read_text(encoding="utf-8").splitlines()
            if line.strip().endswith(".pdf")]


DEV = _load_jsonl("dev_v3.jsonl")
SPECIAL = _load_jsonl("special_regression_v3.jsonl")
MIGRATION = json.loads(
    (DATASETS / "dev_v3_migration.json").read_text(encoding="utf-8"))
DEV_PAPERS = _dev_papers()


def _all_evidence(item):
    for fact in item["required_facts"]:
        for group in fact["evidence_groups"]:
            yield from group


def test_counts_and_type_distribution():
    assert len(DEV) == 50
    assert len(SPECIAL) == 6
    assert Counter(q["primary_type"] for q in DEV) == {
        "single": 28, "cross": 8, "chart": 4, "refusal": 10}
    # 专项回归 = 移出的 4 道图表可答 + FR01/FR02 涉图拒答
    assert [q["id"] for q in SPECIAL] == [
        "F01", "F04", "F07", "F08", "FR01", "FR02"]
    assert all(q["primary_type"] == "chart" for q in SPECIAL)
    assert [q["answerable"] for q in SPECIAL] == [True] * 4 + [False] * 2


def test_ids_unique_and_legacy_mapping():
    ids = [q["id"] for q in DEV + SPECIAL]
    assert len(ids) == len(set(ids)) == 56
    # 保留 34 + 新增 16；新增题 legacy_id == id（无旧题对应时以新 id 占位）
    old_ids = ([f"Q{i:02d}" for i in range(1, 24)]
               + [f"R{i:02d}" for i in range(1, 8)]
               + [f"F{i:02d}" for i in range(1, 9)] + ["FR01", "FR02"])
    assert len(old_ids) == 40
    assert {q["legacy_id"] for q in DEV + SPECIAL} >= set(old_ids)
    retained = [q for q in DEV if q["legacy_id"] in old_ids]
    new = [q for q in DEV if q["legacy_id"] not in old_ids]
    assert len(retained) == 34
    assert len(new) == 16
    assert Counter(q["primary_type"] for q in new) == {
        "single": 7, "cross": 6, "refusal": 3}
    # MT01 多轮不凑入 50
    assert "MT01" not in ids


def test_field_completeness():
    for q in DEV + SPECIAL:
        assert set(q) == FIELDS, q["id"]
        assert q["primary_type"] in TYPES
        assert q["question"].strip()
        assert isinstance(q["answerable"], bool)
        assert q["allowed_routes"]
        # 图注可答题 local_search/chart_read 二选一，required_tools=[] 表示
        # 至少其一（见 migration scoring_rules.chart_tools）；其余题必填
        if q["id"] in ("F03", "F05"):  # 开发集图注可答二选一
            assert q["required_tools"] == []
        else:
            assert q["required_tools"]
        assert "pubmed_search" in q["forbidden_tools"], q["id"]
        assert "pubmed" not in q["allowed_routes"], q["id"]
        assert q["review"]["status"] == "verified"
        assert q["review"]["method"]
        fact_ids = [f["id"] for f in q["required_facts"]]
        assert len(fact_ids) == len(set(fact_ids))
        for fact in q["required_facts"]:
            assert set(fact) == {"id", "text", "evidence_groups",
                                 "units", "tolerance"}
            assert fact["text"].strip() and fact["tolerance"]
            assert fact["evidence_groups"], (q["id"], fact["id"])
            for group in fact["evidence_groups"]:
                assert group, (q["id"], fact["id"])
                for ev in group:
                    assert set(ev) == EVIDENCE_FIELDS
                    assert ev["source"] in DEV_PAPERS, (q["id"], ev["source"])
                    assert isinstance(ev["page"], int) and ev["page"] >= 1
                    assert ev["quote"].strip()


def test_answerable_and_refusal_shape():
    for q in DEV + SPECIAL:
        if q["answerable"]:
            assert q["required_facts"], q["id"]
            assert q["refusal_reason"] is None
            assert q["source_papers"], q["id"]
            assert set(q["source_papers"]) <= set(DEV_PAPERS)
            # source_papers 与证据来源一致
            assert {ev["source"] for ev in _all_evidence(q)} == \
                set(q["source_papers"]), q["id"]
            if q["primary_type"] == "cross":
                assert len(q["source_papers"]) >= 2, q["id"]
            if q["primary_type"] in ("single", "chart"):
                assert len(q["source_papers"]) == 1, q["id"]
        else:
            assert q["required_facts"] == [], q["id"]
            assert q["refusal_reason"] and len(q["refusal_reason"]) > 20
            # 拒答理由须含全库无依据核查说明
            assert "全库" in q["refusal_reason"], q["id"]
    # 开发集 10 道拒答全部不依赖图片：无图表证据、无 chart_read
    for q in DEV:
        if q["primary_type"] == "refusal":
            assert not q["answerable"]
            assert "chart_read" in q["forbidden_tools"]
            assert q["source_papers"] == []


def test_chart_classification():
    chart = [q for q in DEV if q["primary_type"] == "chart"]
    classes = Counter(q["review"].get("chart_class") for q in chart)
    assert classes == {"caption_answerable": 2, "must_read_figure": 2}
    for q in chart + SPECIAL:
        assert q["review"].get("chart_class") in (
            "caption_answerable", "must_read_figure", "figure_refusal")
        if q["answerable"]:
            for ev in _all_evidence(q):
                assert ev["figure"], q["id"]
                assert isinstance(ev["caption_page"], int)
                assert isinstance(ev["figure_page"], int)
        if q["review"]["chart_class"] == "must_read_figure":
            assert "chart_read" in q["required_tools"], q["id"]
    # 开发集图表工具语义（第二复核 M8）：必读图只允许 chart_read 首分支；
    # 图注可答 retriever/chart_read 二选一
    for q in chart:
        if q["review"]["chart_class"] == "must_read_figure":
            assert q["allowed_routes"] == ["chart_read"], q["id"]
        else:
            assert q["allowed_routes"] == ["retriever", "chart_read"], q["id"]
            assert q["required_tools"] == [], q["id"]


def test_coverage_all_25_dev_papers():
    assert len(DEV_PAPERS) == 25
    covered = {paper for q in DEV if q["answerable"]
               for paper in q["source_papers"]}
    assert covered == set(DEV_PAPERS)
    cov = MIGRATION["coverage_25_dev_papers"]
    assert set(cov) == set(DEV_PAPERS)
    for paper, entry in cov.items():
        assert entry["answerable_fact_coverage"], paper
        assert entry["primary_question_ids"] or \
            entry["secondary_question_ids"], paper


def test_similarity_groups():
    by_id = {q["id"]: q for q in DEV}
    # Q07/Q20 相近事实同组（MT01 在迁移表中同组注明）
    assert by_id["Q07"]["similarity_group"] == \
        by_id["Q20"]["similarity_group"] == "fujita_sample_visits"
    assert "MT01" in json.dumps(MIGRATION["similarity_groups"],
                                 ensure_ascii=False)
    assert MIGRATION["mt01"]["disposition"].startswith("not_in_dev_50")
    # 第二复核 M6：开发集内无单例组；迁移表组员与题库标注一致
    groups = {}
    for q in DEV:
        if q["similarity_group"]:
            groups.setdefault(q["similarity_group"], set()).add(q["id"])
    assert all(len(members) >= 2 for members in groups.values()), groups
    for name, members in MIGRATION["similarity_groups"].items():
        dev_members = {m for m in members if m in by_id}
        assert dev_members == groups.get(name, set()), name
    # 跨题完全相同 quote 复用必须同 similarity_group（去重敏感性可计算）
    quote_owners = {}
    for q in DEV:
        for ev in _all_evidence(q):
            quote_owners.setdefault(ev["quote"], set()).add(q["id"])
    for quote, owners in quote_owners.items():
        if len(owners) > 1:
            assert len({by_id[o]["similarity_group"] for o in owners}) == 1, \
                (owners, quote[:60])


def test_second_review_fix_invariants():
    by_id = {q["id"]: q for q in DEV}
    # F02 金标准：最慢为顶叶/边缘叶/枕叶近似并列，小脑不是最慢
    f02 = {f["id"]: f["text"] for f in by_id["F02"]["required_facts"]}
    assert "−0.65" in f02["F02-F1"]
    assert "顶叶" in f02["F02-F2"] and "边缘叶/小脑" not in f02["F02-F2"]
    # Q26 不再用无比较证据的最高级
    assert "最明显" not in by_id["Q26"]["question"]
    assert all("最明显" not in f["text"]
               for f in by_id["Q26"]["required_facts"])
    # Q27-F2 两个替代证据组（p1/p2 任一即可）
    q27f2 = next(f for f in by_id["Q27"]["required_facts"]
                 if f["id"] == "Q27-F2")
    assert len(q27f2["evidence_groups"]) == 2
    assert {g[0]["page"] for g in q27f2["evidence_groups"]} == {1, 2}
    # 定性事实 units 显式标注，不再为 null
    for q in DEV:
        for fact in q["required_facts"]:
            assert fact["units"], (q["id"], fact["id"])
    # 评分等价/工具语义规则已写入迁移表
    rules = MIGRATION["scoring_rules"]
    for key in ("evidence_groups", "equivalent_page", "packed_facts",
                "chart_tools", "similarity_dedup"):
        assert rules[key], key


def test_migration_table_consistency():
    counts = MIGRATION["counts"]
    assert counts["dev_total"] == 50 and counts["special_total"] == 6
    assert counts["dev_by_type"] == {
        "single": 28, "cross": 8, "chart": 4, "refusal": 10}
    assert counts["retained_from_old_40"] == 34
    assert counts["new_questions"] == 16
    assert counts["moved_to_special"] == 6
    old = MIGRATION["old_40_disposition"]
    assert len(old) == 40
    assert Counter(o["disposition"] for o in old)[
        "moved_to_special_regression"] == 6
    assert {o["legacy_id"] for o in old
            if o["disposition"] == "moved_to_special_regression"} == \
        {q["id"] for q in SPECIAL}
    assert len(MIGRATION["new_16"]) == 16
    assert MIGRATION["chart_classification"]["caption_answerable"] == \
        ["F03", "F05"]
    assert MIGRATION["chart_classification"]["must_read_figure"] == \
        ["F02", "F06"]


def _norm(text):
    text = text.lower().replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"[^a-z0-9]", "", text)


def test_evidence_quotes_exist_in_pdfs():
    fitz = pytest.importorskip("fitz")
    needed = {}
    for q in DEV + SPECIAL:
        for ev in _all_evidence(q):
            needed.setdefault(ev["source"], []).append((q["id"], ev))
    for source, items in needed.items():
        path = PAPERS / source
        if not path.exists():
            pytest.skip(f"paper not synced locally: {source}")
        doc = fitz.open(path)
        page_text = {}
        for qid, ev in items:
            assert 1 <= ev["page"] <= len(doc), (qid, source, ev["page"])
            if ev["page"] not in page_text:
                page_text[ev["page"]] = _norm(doc[ev["page"] - 1].get_text())
            assert _norm(ev["quote"]) in page_text[ev["page"]], (
                qid, source, ev["page"], ev["quote"][:80])
            for key in ("caption_page", "figure_page"):
                if ev[key] is not None:
                    assert 1 <= ev[key] <= len(doc), (qid, key)
