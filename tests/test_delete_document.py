"""3.3 文档删除一致性：删一篇文档后，检索不再返回它的片段；
BM25 索引、Chroma、元数据一起清。真 Chroma 上跑（temp_chroma 模式），
不用假集合——删没删干净，只有真库能验出来。
"""
import hashlib

import pytest

from app import rag


class _FakeEmbeddingFunction:
    """不用下载模型的假 embedding：按文本 md5 生成 8 维向量。
    只测"删没删干净、查不查得到"，不测语义好坏。"""

    def __call__(self, input):
        out = []
        for text in input:
            h = hashlib.md5(text.encode("utf-8")).digest()
            out.append([b / 255.0 for b in h[:8]])
        return out

    def name(self):
        return "fake-test-embedding"


@pytest.fixture
def temp_chroma(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    monkeypatch.setattr(rag, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag, "get_embedding_function", lambda: _FakeEmbeddingFunction())
    monkeypatch.setattr(rag, "_BM25_CACHE", {"count": -1, "index": None, "chunks": None})
    return tmp_path


GE = "2024-ge-centilebrain.pdf"
BAYER = "2022-bayer-site-variation.pdf"

GE_TEXTS = [
    "CentileBrain normative modelling builds brain charts from healthy participants using Gaussian process regression.",
    "The CentileBrain reference cohort includes 37407 healthy individuals across 87 datasets from 20 countries.",
]
BAYER_TEXTS = [
    "Bayer hierarchical Bayesian regression handles site variation in multi-center neuroimaging data with partial pooling.",
    "The Bayer 2022 experiments used 570 healthy individuals from the ABIDE dataset.",
]


def _chunks(source, texts):
    return [
        {"source": source, "page": 1, "chunk_start": i * 100, "text": t}
        for i, t in enumerate(texts)
    ]


def _ingest_two_papers():
    n_ge = rag.add_chunks(_chunks(GE, GE_TEXTS))
    n_bayer = rag.add_chunks(_chunks(BAYER, BAYER_TEXTS))
    return n_ge, n_bayer


def test_delete_removes_only_that_paper(temp_chroma):
    n_ge, n_bayer = _ingest_two_papers()
    assert rag.get_collection().count() == n_ge + n_bayer == 4
    deleted = rag.delete_document(GE)
    assert deleted == n_ge == 2
    assert rag.get_collection().count() == n_bayer == 2
    # 检索再也查不到被删那篇，另一篇还能正常检索到
    found = rag.retrieve("hierarchical Bayesian site variation", top_k=10)
    assert len(found) > 0
    assert all(c["source"] != GE for c in found)
    assert any(c["source"] == BAYER for c in found)
    # 向量和 BM25 两路单独查也查不到被删那篇
    collection = rag.get_collection()
    assert all(
        c["source"] != GE
        for c in rag._vector_chunks(collection, "Gaussian process brain charts", limit=10)
    )
    assert all(
        c["source"] != GE
        for c in rag._keyword_chunks(
            collection, rag._query_tokens("Gaussian process brain charts"), limit=10
        )
    )


def test_delete_nonexistent_source_is_noop(temp_chroma):
    _ingest_two_papers()
    before = rag.get_collection().count()
    assert rag.delete_document("2099-nobody-missing.pdf") == 0
    assert rag.delete_document("") == 0
    assert rag.get_collection().count() == before
    found = rag.retrieve("hierarchical Bayesian site variation", top_k=10)
    assert len(found) > 0
    assert any(c["source"] == BAYER for c in found)


def test_delete_returns_zero_when_chroma_unavailable(monkeypatch):
    monkeypatch.setattr(
        rag, "get_collection",
        lambda: (_ for _ in ()).throw(RuntimeError("no chroma")))
    assert rag.delete_document(GE) == 0


def test_delete_clears_bm25_cache(temp_chroma):
    _ingest_two_papers()
    # 先检索一次，让 BM25 缓存建起来
    rag.retrieve("hierarchical Bayesian site variation", top_k=5)
    assert rag._BM25_CACHE["index"] is not None
    rag.delete_document(GE)
    # 删完缓存必须已失效，不能只等 count 变化
    assert rag._BM25_CACHE["index"] is None
    assert rag._BM25_CACHE["chunks"] is None
    # 删后又入库同样数量的片段：count 回到删除前，缓存不能是旧的——
    # 旧缓存里是被删那篇的原文，新检索必须拿到新入库的文本
    rag.add_chunks(_chunks(GE, [
        "CentileBrain second version uses a completely different zebrafish method for brain charts.",
        "Zebrafish brain charts show a new pattern never seen in the old version.",
    ]))
    assert rag.get_collection().count() == 4
    found = rag.retrieve("zebrafish brain charts", top_k=10)
    assert any("zebrafish" in c["text"].lower() for c in found)
    assert all("37407" not in c["text"] for c in found)
