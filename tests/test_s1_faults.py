import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import agent, rag  # noqa: E402
from app.main import app  # noqa: E402


class FakeCollection:
    def __init__(self, count=3, metadata=None):
        self._count = count
        self.metadata = metadata or {"index_version": "idx-v1"}

    def count(self):
        return self._count


def test_retrieve_distinguishes_empty_store_dependency_and_zero_hit(monkeypatch):
    monkeypatch.setattr(rag, "_get_reranker", lambda: None)
    monkeypatch.setattr(rag, "get_collection", lambda: FakeCollection(0))
    with pytest.raises(rag.EmptyStoreError):
        rag.retrieve("anything")

    def boom():
        raise RuntimeError("chroma down")

    monkeypatch.setattr(rag, "get_collection", boom)
    with pytest.raises(rag.RetrievalDependencyError):
        rag.retrieve("anything")

    monkeypatch.setattr(rag, "get_collection", lambda: FakeCollection(5))
    monkeypatch.setattr(rag, "_distinct_sources", lambda collection: [])
    monkeypatch.setattr(rag, "_vector_chunks", lambda collection, query, limit, where=None: [])
    monkeypatch.setattr(rag, "_keyword_chunks", lambda collection, tokens, limit=5, exclude_ids=None, source=None: [])
    assert rag.retrieve("no match") == []
    status = rag.retrieve_with_status("no match")
    assert status["status"] == "zero_hit"
    assert status["store_count"] == 5


def test_health_is_liveness_only_and_ready_reports_dependency_failure(monkeypatch):
    monkeypatch.setattr(
        "app.main._readiness_status",
        lambda: {"status": "error", "error_code": "empty_store", "store_count": 0,
                 "expected_chunk_count": 10, "index_version": None, "dependencies": {}},
    )
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["error_code"] == "empty_store"
    assert ready.json()["store_count"] == 0


def test_ready_ok(monkeypatch):
    monkeypatch.setattr(
        "app.main._readiness_status",
        lambda: {"status": "ok", "error_code": None, "store_count": 10,
                 "expected_chunk_count": 10, "index_version": "idx-v1", "dependencies": {}},
    )
    resp = TestClient(app).get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_dependency_fault_is_error_not_refusal_and_not_written_to_history(monkeypatch):
    def boom(query, top_k=10, llm_call=None):
        raise rag.RetrievalDependencyError("store down")

    monkeypatch.setattr("app.rag.retrieve", boom)
    monkeypatch.setattr("app.agent._call_llm", lambda prompt: "should not answer")
    result = agent.run("总白质体积在几岁达到峰值？", use_pubmed=False, offline=True)
    assert result["answer_status"] == "error"
    assert result["verified"] is False
    assert result["actual_citations"] == []
    assert result["trace"]["error_code"] == "retrieval_dependency_error"
    assert result["trace"]["degradations"]

    state = {
        "query": "q", "chunks": [], "draft": "[待接 LLM] no key", "final": "",
        "answer_status": "", "route": {}, "plan": {}, "subtasks": [],
        "tool_calls": [], "figure": {}, "error": "", "history": [],
        "history_summary": "", "retrieval_query": "q", "retries": 0,
        "retry": False, "verify_failures": [], "retry_target": "",
        "pubmed_results": [], "use_pubmed": False,
    }
    out = agent.verifier_node(state)
    assert out["answer_status"] == "error"
    assert "history" not in out


def test_actual_vs_candidate_citations_and_trace():
    result = agent._to_response({
        "final": "A 的结论 [来源：a.pdf p.1]。",
        "answer_status": "verified",
        "verify_failures": [],
        "chunks": [
            {"source": "a.pdf", "page": 1, "text": "A"},
            {"source": "b.pdf", "page": 2, "text": "B"},
        ],
        "pubmed_results": [],
        "route": {"task_type": "simple", "requires_planning": False,
                  "requires_external_search": False, "requires_vision": False},
        "tool_calls": [{"tool": "local_search", "success": True, "error": None}],
        "retries": 1,
        "degradations": [{"kind": "reranker_unavailable"}],
        "subtasks": [],
    }, request_id="rid-1", elapsed_ms=12.5)
    assert [(c["source"], c["page"]) for c in result["actual_citations"]] == [("a.pdf", 1)]
    assert result["citations"] == result["actual_citations"]
    assert [(c["source"], c["page"]) for c in result["candidate_citations"]] == [("a.pdf", 1), ("b.pdf", 2)]
    assert len(result["candidate_chunks"]) == 2
    assert result["trace"]["request_id"] == "rid-1"
    assert result["trace"]["elapsed_ms"] == 12.5
    assert result["trace"]["route"]["task_type"] == "simple"
    assert result["trace"]["tools"] == ["local_search"]
    assert result["trace"]["retries"] == 1
    assert result["trace"]["fallbacks"] == result["trace"]["degradations"]


def test_stream_done_carries_actual_candidate_and_trace(monkeypatch):
    chunks = [
        {"text": "A", "source": "a.pdf", "page": 1},
        {"text": "B", "source": "b.pdf", "page": 2},
    ]
    monkeypatch.setattr("app.rag.retrieve", lambda query, top_k=10, llm_call=None: chunks)
    monkeypatch.setattr("app.agent._call_llm", lambda prompt: "结论 [来源：a.pdf p.1]。")
    resp = TestClient(app).post("/ask/stream", json={"query": "总白质体积在几岁达到峰值？"})
    events = [json.loads(line[5:]) for line in resp.iter_lines() if line.startswith("data:")]
    done = [e for e in events if e["type"] == "done"][0]
    assert [c["source"] for c in done["actual_citations"]] == ["a.pdf"]
    assert [c["source"] for c in done["candidate_citations"]] == ["a.pdf", "b.pdf"]
    assert done["trace"]["request_id"] == done["request_id"]
    assert done["trace"]["tools"] == ["local_search"]


def test_empty_store_agent_error_code(monkeypatch):
    def boom(query, top_k=10, llm_call=None):
        raise rag.EmptyStoreError("empty")

    monkeypatch.setattr("app.rag.retrieve", boom)
    result = agent.run("总白质体积在几岁达到峰值？", use_pubmed=False, offline=True)
    assert result["answer_status"] == "error"
    assert result["trace"]["error_code"] == "empty_store"
    assert result["trace"]["elapsed_ms"] is not None
    assert result["trace"]["request_id"]


def test_store_status_count_and_version(monkeypatch):
    monkeypatch.setattr(rag, "get_api_key", lambda: "sk-test")
    monkeypatch.setattr(rag, "EMBED_MODEL", "BAAI/bge-m3")
    ok = rag.get_store_status(3, collection=FakeCollection(3))
    assert ok["status"] == "ok" and ok["index_version"] == "idx-v1"
    bad = rag.get_store_status(10, collection=FakeCollection(3))
    assert bad["status"] == "error"
    assert bad["error_code"] == "store_count_mismatch"
    empty = rag.get_store_status(None, collection=FakeCollection(0))
    assert empty["error_code"] == "empty_store"
