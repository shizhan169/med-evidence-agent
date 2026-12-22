import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import agent, mcp_tools, tools, vision  # noqa: E402


def test_offline_tool_registry_blocks_pubmed_and_chart_read_before_func(monkeypatch):
    calls = []
    monkeypatch.setattr("app.mcp_tools.search_pubmed", lambda *a, **k: calls.append("pubmed") or [])
    monkeypatch.setattr("app.vision._default_vlm_call", lambda *a, **k: calls.append("vlm") or "x")
    with tools.tool_permission_context(offline=True):
        pub = tools.call_tool("pubmed_search", query="brain")
        chart = tools.call_tool("chart_read", image_path="x.png", question="q")
    assert pub["success"] is False and pub["error_code"] == "tool_forbidden"
    assert chart["success"] is False and chart["error_code"] == "tool_forbidden"
    assert calls == []
    listed = {t["name"]: t for t in tools.list_tools()}
    assert listed["pubmed_search"]["network"] is True
    assert listed["chart_read"]["network"] is True
    assert listed["local_search"]["network"] is False


def test_allowed_and_forbidden_policy_checked_before_execution(monkeypatch):
    calls = []
    monkeypatch.setattr("app.rag.retrieve", lambda query, top_k=10: calls.append(query) or [])
    out = tools.call_tool("local_search", query="q", _forbidden_tools=["local_search"])
    assert out["success"] is False and out["error_code"] == "tool_forbidden"
    out = tools.call_tool("local_search", query="q", _allowed_tools=["chart_locate"])
    assert out["success"] is False and out["error_code"] == "tool_forbidden"
    assert calls == []


def test_direct_pubmed_and_vlm_entrypoints_block_offline(monkeypatch):
    called = []
    monkeypatch.setattr(mcp_tools, "_search_pubmed_async",
                        lambda *a, **k: called.append("pubmed"))
    monkeypatch.setattr(vision, "_default_vlm_call",
                        lambda *a, **k: called.append("vlm") or "x")
    with tools.tool_permission_context(offline=True):
        with pytest.raises(tools.ToolPermissionError):
            mcp_tools.search_pubmed("brain")
        with pytest.raises(tools.ToolPermissionError):
            vision.call_vlm(b"png", "q")
    assert called == []


def test_planner_executor_retry_and_degradation_share_policy(monkeypatch):
    # Executor is told to pick pubmed on every attempt; policy blocks before
    # the (monkeypatched) tool function can run, including the retry.
    calls = []
    monkeypatch.setattr("app.agent._call_llm",
                        lambda prompt: '{"tool":"pubmed_search","params":{"query":"brain"}}')
    monkeypatch.setattr("app.agent.call_tool",
                        lambda name, **kw: calls.append(name) or {"success": True, "data": {}, "error": None})
    state = {
        "query": "比较", "subtasks": [{"task_id": "S1", "query": "x", "status": "pending",
                                      "evidence_ids": [], "result": "", "retry_count": 0}],
        "tool_calls": [], "chunks": [], "pubmed_results": [],
        "offline": True, "allowed_tools": None,
        "forbidden_tools": ["pubmed_search", "chart_read"], "degradations": [],
    }
    out = agent.executor_node(state)
    assert calls == []
    assert out["tool_calls"]
    assert all(tc["blocked"] for tc in out["tool_calls"])
    assert out["subtasks"][0]["status"] in ("failed", "insufficient_evidence")
    assert out["degradations"]


def test_eval_entrypoint_defaults_offline_and_store_preflight(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval

    qfile = tmp_path / "dev.jsonl"
    qfile.write_text(
        '{"id":"D1","legacy_id":"Q01","question":"q","primary_type":"fact",'
        '"answerable":false,"required_facts":[],"allowed_routes":["simple"],'
        '"required_tools":[],"forbidden_tools":[],"refusal_reason":"none",'
        '"similarity_group":"g","source_papers":[]}\n', encoding="utf-8")
    seen = {}

    def fake_run(question, history=None, **kwargs):
        seen.update(kwargs)
        return {"answer": "根据现有文献无法回答。", "answer_status": "refused",
                "verified": False, "actual_citations": [], "candidate_citations": [],
                "candidate_chunks": [], "citations": [], "verify_failures": [],
                "trace": {"route": {"task_type": "simple", "requires_planning": False,
                                    "requires_external_search": False, "requires_vision": False},
                          "tools": ["local_search"], "tool_calls": [], "subtasks": [],
                          "retries": 0, "degradations": [], "elapsed_ms": 1}}

    monkeypatch.setattr(run_eval, "_store_preflight",
                        lambda expected=None: {"status": "ok", "store_count": 7,
                                               "expected_chunk_count": 7,
                                               "index_version": "idx-v1"})
    out_json = tmp_path / "results.json"
    out_md = tmp_path / "results.md"
    run_eval.main(questions_file=qfile, run_fn=fake_run,
                  output_json=out_json, output_md=out_md, expected_chunk_count=7)
    assert seen["use_pubmed"] is False
    assert seen["offline"] is True
    assert "chart_read" in seen["forbidden_tools"]
    payload = __import__("json").loads(out_json.read_text(encoding="utf-8"))
    assert payload["metrics"]["store_count"] == 7
    assert payload["metrics"]["expected_chunk_count"] == 7
    assert payload["records"][0]["score"]["status"] == "refused"

    monkeypatch.setattr(run_eval, "_store_preflight",
                        lambda expected=None: {"status": "error", "error_code": "empty_store",
                                               "store_count": 0, "expected_chunk_count": 7})
    with pytest.raises(RuntimeError, match="empty_store|store"):
        run_eval.main(questions_file=qfile, run_fn=fake_run,
                      output_json=tmp_path / "x.json", output_md=tmp_path / "x.md",
                      expected_chunk_count=7)


def test_direct_vision_route_offline_degrades_with_trace(monkeypatch):
    calls = []
    monkeypatch.setattr("app.agent.call_tool",
                        lambda name, **kw: calls.append(name) or {"success": True, "data": {}, "error": None})
    monkeypatch.setattr("app.rag.retrieve",
                        lambda q, top_k=10, llm_call=None: [
                            {"source": "a.pdf", "page": 1, "text": "caption"}])
    state = {"query": "Fujita 2023 的图 4 展示的是什么？", "chunks": [],
             "tool_calls": [], "degradations": [], "offline": True,
             "allowed_tools": None, "forbidden_tools": ["chart_read"],
             "retrieval_query": "Fujita 2023 的图 4 展示的是什么？"}
    out = agent.chart_read_node(state)
    assert calls == []  # chart_read 函数未执行
    assert out["chunks"]
    assert out["tool_calls"][0]["blocked"] is True
    assert any(d["kind"] == "chart_read_fallback_to_retriever"
               for d in out["degradations"])


def test_frozen_eval_requires_explicit_acceptance_authorization():
    import pytest
    from eval.run_eval import main
    with pytest.raises(RuntimeError, match="冻结集只在正式阶段验收"):
        main(frozen=True)
