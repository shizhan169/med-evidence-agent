"""回放链路只使用虚构数据，不连接模型、外部工具或生产文献库。"""
import json

import pytest

from app import agent, rag
from eval import replay, scoring


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected external dependency")

    monkeypatch.setattr(agent, "_call_llm", forbidden)
    monkeypatch.setattr(rag, "get_collection", forbidden)
    monkeypatch.setattr(agent, "_call_tool_for_state", forbidden)
    monkeypatch.setattr(agent, "tracing_enabled", lambda: False)
    monkeypatch.setenv("MEDEV_CONTEXT_BUDGET_CHARS", "12000")
    monkeypatch.setenv("MEDEV_S3_RETRIEVAL", "rrf10")


def test_smoke_has_fixed_coverage_and_no_live_calls(tmp_path):
    path = tmp_path / "synthetic.json"
    assert replay.main(["--output", str(path)]) == 0
    data = json.loads(path.read_text(encoding="utf8"))
    rows = data["records"]
    assert len({r["id"] for r in rows}) == len(rows) == 10
    assert {r["primary_type"] for r in rows} == {"single", "cross", "chart", "refusal"}
    assert all(r["score"]["fully_correct"] is True for r in rows)
    assert all(len(r["actual_citations"]) == 2 for r in rows if r["primary_type"] == "cross")
    assert sum(r["status"] == "refused" for r in rows) == 2
    with pytest.raises(SystemExit):
        replay.main(["--output", str(path)])


def test_smoke_rejects_swapped_values_even_with_both_references(tmp_path, monkeypatch):
    case = scoring.load_questions(replay.SMOKE)[4]
    case["draft"] = case["draft"].replace("48 人", "XX 人").replace("63 人", "48 人").replace("XX 人", "63 人")
    bad = tmp_path / "swapped.jsonl"
    bad.write_text(json.dumps(case), encoding="utf8")
    monkeypatch.setattr(replay, "SMOKE", bad)
    out = tmp_path / "out.json"
    assert replay.main(["--output", str(out)]) == 1
    row = json.loads(out.read_text(encoding="utf8"))["records"][0]
    assert row["smoke_issues"]


def test_record_run_then_retrieve_preserves_actual_vector_and_drafts(monkeypatch, tmp_path):
    case = scoring.load_questions(replay.SMOKE)[0]
    seen = []

    def vector(collection, query, **kw):
        seen.append(query)
        return [dict(case["candidate_chunks"][1], id="sample")]

    replies = iter(["Which value was reported?", "wrong [other.pdf p.1]", case["draft"]])
    monkeypatch.setattr(rag, "get_collection", object)
    monkeypatch.setattr(rag, "_distinct_sources", lambda _: [])
    monkeypatch.setattr(rag, "_vector_chunks", vector)
    monkeypatch.setattr(rag, "_keyword_chunks", lambda *a, **kw: [])
    monkeypatch.setattr(agent, "_classify_by_rules", lambda q: agent._empty_route())
    monkeypatch.setattr(agent, "_call_llm", lambda _: next(replies))
    before = agent._run_node
    answer = replay.record_run(case["question"], offline=True, use_pubmed=False)
    assert agent._run_node is before and rag._vector_chunks is vector
    tape = answer["trace"]["replay"]
    assert tape["retrieval_query"] == case["question"]
    vector_query = tape["searches"][0]["vector_query"]
    assert vector_query.startswith("Which value was reported?") and seen == [vector_query]
    assert [d["draft"] for d in tape["drafts"]] == ["wrong [other.pdf p.1]", case["draft"]]
    assert next(replies, None) is None
    case["required_tools"] = ["local_search"]
    assert answer["trace"]["tools"] == ["local_search"]
    assert replay.replay_one(case, answer, "verify")["score"]["fully_correct"]
    projected = replay.replay_one(case, answer, "retrieve", collection=object())
    assert projected["local_quote_hits"][0]["in_prompt"]
    assert seen == [vector_query] * 2
    assert "answer" not in projected
    bank, records = tmp_path / "bank.jsonl", tmp_path / "cases.jsonl"
    bank.write_text(json.dumps(case), encoding="utf8")
    records.write_text(json.dumps({"id": case["id"], "result": answer}), encoding="utf8")
    out = tmp_path / "coverage.json"
    assert replay.main(["context", "--records", str(records), "--questions", str(bank),
                        "--output", str(out)]) == 0
    summary = json.loads(out.read_text(encoding="utf8"))["summary"]
    assert summary["original_evidence"] == summary["evidence"]
    assert summary["evidence"]["quote_in_prompt"] == 1


def test_replay_clipping_and_missing_draft_do_not_reuse_final_answer(monkeypatch):
    q = scoring.load_questions(replay.SMOKE)[0]
    stored = {"answer": q["draft"], "candidate_chunks": q["candidate_chunks"],
              "trace": {"prompt_chunk_indices": [0]}}
    monkeypatch.setenv("MEDEV_CONTEXT_BUDGET_CHARS", "1")
    out = replay.replay_one(q, stored, "context")
    assert out["prompt_chunk_indices"] == [0]
    assert not out["local_quote_hits"][0]["in_prompt"]
    with pytest.raises(ValueError, match="草稿"):
        replay.replay_one(q, stored, "verify")
    stored["trace"]["replay"] = {"drafts": [{"draft": q["draft"], "indices": [0]}]}
    failure = replay.replay_one(q, stored, "verify")
    assert failure["status"] == "retry" and failure["target"] == "answerer"
    assert failure["verify_failures"][0]["reason"] == "fabricated_citation"


def test_answer_requires_opt_in_and_only_passes_selected_evidence(monkeypatch):
    q = scoring.load_questions(replay.SMOKE)[0]
    stored = {"candidate_chunks": q["candidate_chunks"], "trace": {"prompt_chunk_indices": [1]}}
    with pytest.raises(SystemExit):
        replay.main(["answer"])
    with pytest.raises(ValueError):
        replay.replay_one(q, stored, "answer")
    prompts = []
    monkeypatch.setattr(agent, "_call_llm", lambda prompt: prompts.append(prompt) or q["draft"])
    row = replay.replay_one(q, stored, "answer", live=True)
    assert row["status"] == "verified" and len(prompts) == 1
    assert q["candidate_chunks"][1]["text"] in prompts[0]
    assert q["candidate_chunks"][0]["text"] not in prompts[0]
    assert q["draft"] not in prompts[0]
    stored["trace"]["prompt_chunk_indices"] = [0, 1]
    monkeypatch.setattr(agent.harness, "MAX_PROMPT_TOKENS", 1)
    with pytest.raises(ValueError, match="token"):
        replay.replay_one(q, stored, "answer", live=True)
    assert len(prompts) == 1


def test_planner_replay_uses_executed_queries_and_keeps_first_task_on_duplicates(monkeypatch):
    calls = [{"tool": "local_search", "success": True, "params": {"query": name},
              "execution": {"task_id": name}} for name in ("left", "right")]
    trace = {"tool_calls": calls, "subtasks": [{"query": "not the executed query"}]}
    with pytest.raises(ValueError, match="检索记录"):
        replay._retrieve(trace, False, object())
    queries = []

    def search(query, top_k, llm_call):
        assert llm_call is None
        queries.append(query)
        return {"status": "ok", "chunks": [{"source": x, "page": 1, "text": x}
                                            for x in ("shared", query)]}

    monkeypatch.setattr(rag, "retrieve_with_status", search)
    chunks = replay._retrieve(trace, True, object())
    assert queries == ["left", "right"]
    assert [c["subtask_id"] for c in chunks] == ["left", "left", "right"]


def test_replay_aggregate_and_missing_record(tmp_path):
    path = tmp_path / "captured.json"
    assert replay.main(["--id", "smoke-05", "--output", str(path)]) == 0
    args = ["verify", "--records", str(path), "--questions", str(replay.SMOKE)]
    assert replay.main(args + ["--id", "smoke-05"]) == 0
    assert replay.main(args + ["--id", "smoke-06"]) == 1
    with pytest.raises(SystemExit):
        replay.main(args + ["--live"])
    with pytest.raises(SystemExit):
        replay.main(["retrieve", "--records", str(path), "--questions", str(replay.SMOKE)])
