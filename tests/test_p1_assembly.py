"""P1 组装：合并保留归属、先直接证据后上下文、预算含标签。虚拟样例。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.p1_retrieval import (allocate_evidence, merge_evidence,
                              minimal_sentence_group, p1_enabled)


def _c(cid, source, page, text, task="", field="", rank=1, hit="main",
       start=0, adjacent=False):
    c = {"chunk_id": cid, "source": source, "page": page, "text": text,
         "chunk_start": start, "type": "text"}
    if adjacent:
        c["adjacent"] = True
    c["attributions"] = [{"task_id": task, "field": field, "doc_id": source,
                          "rank": rank, "hit_type": hit, "route": "direct"}]
    return c


def test_merge_preserves_all_attributions_and_main_hit():
    # 同一段先作为邻接到达、后作为另一子问主命中：不能降级为纯邻接
    a = _c("x1", "2020-alpha-cohort.pdf", 3, "The cohort included 412 participants.",
           task="S1", field="sample_size", rank=4, hit="adjacent", adjacent=True)
    b = _c("x1", "2020-alpha-cohort.pdf", 3, "The cohort included 412 participants.",
           task="S2", field="sample_size", rank=1, hit="main")
    merged = merge_evidence([a, b])
    assert len(merged) == 1
    m = merged[0]
    assert m["hit_type"] == "main" and not m.get("adjacent")
    assert {(x["task_id"], x["rank"], x["hit_type"]) for x in m["attributions"]} == {
        ("S1", 4, "adjacent"), ("S2", 1, "main")}
    # 到达顺序调换结果一致
    assert merge_evidence([b, a]) == merged


def test_merge_identical_content_keeps_all_locations():
    a = _c("x1", "2020-alpha-cohort.pdf", 2, "Age ranged from 6 to 18 years.",
           task="S1", field="age", rank=1)
    b = _c("x9", "2020-alpha-cohort.pdf", 7, "Age ranged from 6 to 18 years.",
           task="S1", field="age", rank=3)
    merged = merge_evidence([b, a])
    assert len(merged) == 1
    assert [(loc["page"], loc["chunk_id"]) for loc in merged[0]["locations"]] == [
        (2, "x1"), (7, "x9")]
    # 不同论文相同内容不合并成一篇
    c = _c("y1", "2021-beta-cohort.pdf", 2, "Age ranged from 6 to 18 years.",
           task="S2", field="age", rank=1)
    assert len(merge_evidence([a, c])) == 2


def test_allocation_both_sides_despite_duplicates():
    # 第一篇大量重复段，两篇核心证据合计可放入预算：双侧必须都到达
    chunks = []
    for i in range(8):
        chunks.append(_c(f"a{i}", "2020-alpha-cohort.pdf", 2,
                         "The Alpha cohort included 412 participants. " + "Filler. " * 60,
                         task="S1", field="sample_size", rank=i + 1, start=i))
    chunks.append(_c("b1", "2021-beta-cohort.pdf", 2,
                     "The Beta cohort included 287 participants.",
                     task="S2", field="sample_size", rank=1))
    out = allocate_evidence(chunks, budget_chars=12000)
    sources = {c["source"] for c in out["selected"]}
    assert sources == {"2020-alpha-cohort.pdf", "2021-beta-cohort.pdf"}
    assert out["uncovered"] == []
    assert out["report"]["evidence_chars"] <= 12000
    # 顺序调换覆盖不变
    out2 = allocate_evidence(list(reversed(chunks)), budget_chars=12000)
    assert [c["chunk_id"] for c in out2["selected"]] == \
        [c["chunk_id"] for c in out["selected"]]


def test_allocation_budget_includes_labels_and_no_half_sentence():
    long_text = ("Background sentence about methods. " * 40
                 + "The cohort included 412 participants aged 6 to 18 years. "
                 + "Discussion sentence. " * 40)
    chunks = [_c("a1", "2020-alpha-cohort.pdf", 2, long_text,
                 task="S1", field="sample_size", rank=1)]
    out = allocate_evidence(chunks, budget_chars=300)
    assert out["report"]["evidence_chars"] <= 300
    assert len(out["selected"]) == 1
    text = out["selected"][0]["text"]
    assert "412 participants" in text and text.rstrip().endswith(".")
    assert "Background sentence" not in text  # 更短完整句组


def test_budget_unsatisfiable_records_uncovered_reason():
    chunks = [
        _c("a1", "2020-alpha-cohort.pdf", 2,
           "The Alpha cohort included 412 participants in the study sample.",
           task="S1", field="sample_size", rank=1),
        _c("b1", "2021-beta-cohort.pdf", 2,
           "The Beta cohort included 287 participants in the study sample.",
           task="S2", field="sample_size", rank=1),
    ]
    out = allocate_evidence(chunks, budget_chars=120)
    assert out["report"]["evidence_chars"] <= 120
    assert len(out["uncovered"]) == 1
    assert out["uncovered"][0]["reason"] == "budget_exhausted"


def test_author_only_page_not_direct_support():
    chunks = [_c("a1", "2020-alpha-cohort.pdf", 1,
                 "Jane Alpha, John Beta. Department of Neurology, "
                 "Example University. Corresponding author: jane@example.org. "
                 "412 participants were mentioned in the affiliation footnote.",
                 task="S1", field="sample_size", rank=1)]
    out = allocate_evidence(chunks, budget_chars=12000)
    assert out["selected"] == []
    assert out["uncovered"][0]["reason"] == "only_non_direct_section"


def test_other_cohort_number_not_supported():
    chunks = [_c("a1", "2020-alpha-cohort.pdf", 4,
                 "The Gamma cohort included 412 participants.",
                 task="S1", field="sample_size", rank=1)]
    chunks[0]["attributions"][0]["objects"] = ["Alpha"]
    out = allocate_evidence(chunks, budget_chars=12000)
    assert out["selected"] == []
    assert out["uncovered"][0]["reason"] == "object_mismatch"


def test_adjacent_only_completes_broken_sentence():
    main = _c("a1", "2020-alpha-cohort.pdf", 4,
              "The cohort included 412 participants and the mean age was",
              task="S1", field="sample_size", rank=1, start=0)
    adj = _c("a2", "2020-alpha-cohort.pdf", 5,
             "11.2 years at baseline. Other results followed.",
             task="S1", field="sample_size", rank=2, hit="adjacent",
             start=100, adjacent=True)
    filler_adj = _c("a3", "2020-alpha-cohort.pdf", 6,
                    "Unrelated complete sentence about funding.",
                    task="S1", field="sample_size", rank=3, hit="adjacent",
                    start=200, adjacent=True)
    out = allocate_evidence([filler_adj, adj, main], budget_chars=12000)
    ids = [c["chunk_id"] for c in out["selected"]]
    assert ids == ["a1", "a2"]  # 邻接补断句（含跨页），无关邻接不占预算
    assert {d["chunk_id"]: d["reason"] for d in out["dropped"]}["a3"] == \
        "adjacent_not_needed"


def test_minimal_sentence_group_keeps_header_and_condition():
    text = ("Table 2. Cohort characteristics\n"
            "Group | N | Age\n"
            "Alpha | 412 | 11.2\n"
            "The values apply only to healthy participants at baseline. "
            "Unrelated sentence about scanners.")
    group = minimal_sentence_group(text, ["participants", "n", "cohort"])
    assert group is not None
    assert "Table 2" in group and "412" in group


def test_switches(monkeypatch):
    monkeypatch.delenv("MEDEV_P1", raising=False)
    monkeypatch.delenv("MEDEV_P1_ASSEMBLY", raising=False)
    assert p1_enabled("assembly")
    monkeypatch.setenv("MEDEV_P1_ASSEMBLY", "off")
    assert not p1_enabled("assembly")
    monkeypatch.setenv("MEDEV_P1_ASSEMBLY", "on")
    monkeypatch.setenv("MEDEV_P1", "off")
    assert not p1_enabled("assembly")
