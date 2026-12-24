"""P1 补检：只补缺项一次、消歧先行、无线索不盲目补检、P1/P2 共用账本。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.p1_retrieval import GapLedger, refill_missing


def _chunk(cid, source, text, field="sample_size", rank=1):
    return {"chunk_id": cid, "source": source, "page": 2, "text": text,
            "chunk_start": 0,
            "attributions": [{"task_id": "", "field": field, "doc_id": source,
                              "rank": rank, "hit_type": "main",
                              "route": "field_retrieval"}]}


def test_ledger_shared_p1_p2_only_once():
    ledger = GapLedger()
    assert ledger.try_reserve("doc.pdf", "age", "", phase="P1")
    assert not ledger.try_reserve("doc.pdf", "age", "", phase="P2")
    assert not ledger.try_reserve("doc.pdf", "age", "", phase="P1")
    assert ledger.try_reserve("doc.pdf", "sample_size", "", phase="P2")
    # 账本可序列化进 state，P2 从同一份恢复后仍不能叠加轮数
    restored = GapLedger.from_dict(ledger.to_dict())
    assert not restored.try_reserve("doc.pdf", "age", "", phase="P2")


def test_refill_only_missing_field_in_target_doc():
    chunks = [_chunk("a1", "2020-alpha.pdf",
                     "The cohort included 412 participants.")]
    calls = []

    def search(doc, field, query):
        calls.append((doc, field))
        return [_chunk("a2", doc, "Mean age was 11.2 years.", field=field)]

    out = refill_missing(
        query="Alpha 2020 的样本量和年龄是多少？", chunks=chunks,
        documents=[{"source": "2020-alpha.pdf", "status": "resolved",
                    "ref_id": "ref1"}],
        search_fn=search, ledger=GapLedger())
    assert calls == [("2020-alpha.pdf", "age")]  # 已覆盖的样本量不重检
    assert {c["chunk_id"] for c in out["chunks"]} == {"a1", "a2"}
    assert out["refilled"] and not out["uncovered"]


def test_refill_no_second_time_and_reuses_passed_evidence():
    chunks = [_chunk("a1", "2020-alpha.pdf",
                     "The cohort included 412 participants.")]
    ledger = GapLedger()
    calls = []

    def search(doc, field, query):
        calls.append(field)
        return []  # 补检无收益

    kwargs = dict(query="Alpha 2020 的样本量和年龄是多少？", chunks=chunks,
                  documents=[{"source": "2020-alpha.pdf", "status": "resolved",
                              "ref_id": "ref1"}],
                  search_fn=search, ledger=ledger)
    out1 = refill_missing(**kwargs)
    out2 = refill_missing(**kwargs)
    assert calls == ["age"]  # 同一缺项不二次补检
    assert out1["uncovered"][0]["reason"] == "refill_no_direct_evidence"
    assert out2["skipped"][0]["reason"] == "already_refilled"
    assert {c["chunk_id"] for c in out2["chunks"]} == {"a1"}


def test_refill_ambiguous_disambiguate_first_no_blind():
    calls = []
    out = refill_missing(
        query="Alpha 2020 的年龄是多少？", chunks=[],
        documents=[{"source": "2020-alpha-brain.pdf", "status": "ambiguous",
                    "ref_id": "ref1"},
                   {"source": "2020-alpha-psych.pdf", "status": "ambiguous",
                    "ref_id": "ref1"}],
        search_fn=lambda d, f, q: calls.append(d) or [],
        ledger=GapLedger())
    assert calls == []
    assert out["skipped"][0]["reason"] == "ambiguous_document"


def test_refill_no_clue_or_dependency_error_or_missing_input():
    docs = [{"source": "2020-alpha.pdf", "status": "resolved", "ref_id": "r"}]
    calls = []
    search = lambda d, f, q: calls.append(d) or []
    out = refill_missing(query="今天天气怎么样？", chunks=[], documents=[],
                         search_fn=search, ledger=GapLedger())
    assert out["skipped"][0]["reason"] == "no_document_clue"
    out = refill_missing(query="Alpha 2020 的年龄是多少？", chunks=[],
                         documents=docs, search_fn=search,
                         ledger=GapLedger(), dependency_error=True)
    assert out["skipped"][0]["reason"] == "dependency_error"
    out = refill_missing(query="我的脑体积和同龄人比怎么样？", chunks=[],
                         documents=docs, search_fn=search, ledger=GapLedger())
    assert out["skipped"][0]["reason"] == "missing_user_input"
    assert calls == []
