"""P1 检索：解析所问、作者年份过滤+同年消歧、意图保护、规划覆盖。虚拟样例。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.p1_retrieval import (build_field_queries, parse_question,
                              plan_coverage, repair_plan, resolve_documents,
                              searchable_text)

SOURCES = [
    "2020-alpha-brain-cohort.pdf",
    "2020-alpha-psychiatry-framework.pdf",
    "2023-alpha-brain-cohort.pdf",
    "2021-beta-longitudinal-study.pdf",
]


def test_parse_fields_objects_time_unit_comparison():
    q = parse_question("比较 Alpha 2020 和 Beta 2021 在基线时的样本量和平均年龄（岁）有何差异？")
    assert [r["author"] for r in q["paper_refs"]] == ["alpha", "beta"]
    assert [r["year"] for r in q["paper_refs"]] == ["2020", "2021"]
    fields = {f["field"] for f in q["fields"]}
    assert {"sample_size", "age"} <= fields
    assert "method" not in fields  # 泛化词不覆盖所问
    assert q["comparison"]["is_comparison"]
    assert q["timepoints"] and q["units"]


def test_author_year_filter_excludes_other_year():
    q = parse_question("Alpha 2023 的样本量是多少？")
    docs = resolve_documents(q, SOURCES)
    assert [d["source"] for d in docs] == ["2023-alpha-brain-cohort.pdf"]
    assert docs[0]["status"] == "resolved"


def test_same_year_disambiguate_by_topic():
    q = parse_question("Alpha 2020 脑队列研究的样本量是多少？")
    docs = resolve_documents(q, SOURCES)
    resolved = [d for d in docs if d["status"] == "resolved"]
    assert [d["source"] for d in resolved] == ["2020-alpha-brain-cohort.pdf"]


def test_ambiguous_same_year_marked_not_spliced():
    q = parse_question("Alpha 2020 的样本量是多少？")
    docs = resolve_documents(q, SOURCES)
    assert len(docs) == 2
    assert all(d["status"] == "ambiguous" for d in docs)
    assert len({d["ref_id"] for d in docs}) == 1  # 同一指代的备选，不触发多篇比较
    assert not q["comparison"]["is_comparison"]


def test_field_queries_chinese_intent_plus_english():
    q = parse_question("Alpha 2020 脑队列的样本量和年龄是多少？")
    queries = build_field_queries(q)
    by_field = {x["field"]: x for x in queries}
    assert "participants" in by_field["sample_size"]["english_query"]
    assert "age" in by_field["age"]["english_query"]
    assert by_field["sample_size"]["original_query"].startswith("Alpha 2020")
    # 问样本/年龄时不生成泛化方法查询
    assert "method" not in by_field


def test_searchable_text_repairs_broken_words_keeps_original():
    text = "The norma-\ntive model included 412 partici pants."
    s = searchable_text(text)
    assert "norma-\ntive" in s  # 原文保留可回指
    assert "normative" in s
    assert "participants" in s  # 断词拼接形


def test_plan_coverage_missing_and_extra_limits():
    query = "比较 Alpha 2020 和 Beta 2021 的样本量"
    subtasks = [
        {"task_id": "S1", "query": "Alpha 2020 仅限健康老年人的样本量",
         "depends_on": []},
        {"task_id": "S2", "query": "比较两篇样本量差异", "depends_on": []},
    ]
    cov = plan_coverage(query, subtasks)
    assert any("beta" in m.lower() or "2021" in m for m in cov["missing"])
    assert cov["extra_limits"]
    repaired, notes = repair_plan(query, subtasks)
    queries = " ".join(t["query"] for t in repaired)
    assert "Beta 2021" in queries
    assert "仅限健康老年人" not in queries  # 不加未给出的限定
    compare = [t for t in repaired if "比较" in t["query"]][0]
    assert compare["depends_on"]  # 比较依赖列明
    assert notes


def test_retrieve_field_path_tags_attributions(monkeypatch):
    import app.rag as rag

    def fake_vector(collection, query, limit, where=None):
        src = (where or {}).get("source", "")
        return [{"id": f"v-{src}", "text": "The cohort included 412 participants.",
                 "source": src, "page": 2, "chunk_start": 0, "type": "text"}]

    def fake_keyword(collection, tokens, limit=5, exclude_ids=None, source=None):
        return [{"id": f"k-{source}", "text": "Mean age was 11.2 years.",
                 "source": source, "page": 3, "chunk_start": 0, "type": "text"}]

    monkeypatch.setattr(rag, "get_collection", lambda: object())
    monkeypatch.setattr(rag, "_distinct_sources", lambda c: SOURCES)
    monkeypatch.setattr(rag, "_vector_chunks", fake_vector)
    monkeypatch.setattr(rag, "_keyword_chunks", fake_keyword)
    monkeypatch.setattr(rag, "_get_reranker", lambda: None)
    monkeypatch.setattr(rag, "_adjacent_chunks", lambda c, chunks, head=10: [])
    out = rag.retrieve("Alpha 2023 的样本量是多少？", top_k=10)
    assert out
    assert all(c["source"] == "2023-alpha-brain-cohort.pdf" for c in out)
    assert any(a["field"] == "sample_size"
               for c in out for a in c.get("attributions", []))
