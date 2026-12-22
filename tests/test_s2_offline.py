"""S2 离线测试（T21-T26 mock/离线版）：不调真实 LLM/Qwen-VL、不联网
PubMed、不跑冻结题。全部用假 LLM/假检索/假 run + 临时 checkpointer DB。

覆盖：统一运行上下文、取消检查点、有界执行器/准入 429、SSE 事件
契约、前端停止/断连/超时、会话串行与版本/清空、幂等、Streamlit
解析逻辑、回退开关。真浏览器 T26 与真实模型冒烟不在离线范围。
"""
import asyncio
import json
import threading
import time
import uuid

import pytest
from fastapi.testclient import TestClient

import app.agent as agent
import app.execution as execution
import app.harness as harness
import app.main as main
from app.main import app
from app.streamlit_client import (
    StreamState, apply_event, build_ask_payload, cancel_path, clear_path,
    cleared_state, display_kind, new_state, parse_sse_line,
)

CHUNKS = [{"text": "总白质体积在 28.7 岁达到峰值。",
           "source": "2022-bethlehem-brain-charts.pdf", "page": 3}]
ANSWER = "总白质体积在 28.7 岁达到峰值 [来源：2022-bethlehem-brain-charts.pdf p.3]"
QUERY = "总白质体积在几岁达到峰值？"


@pytest.fixture(autouse=True)
def _reset_execution():
    execution.reset_for_tests()
    yield
    execution.reset_for_tests()


@pytest.fixture()
def tmp_db(monkeypatch, tmp_path):
    monkeypatch.setattr("app.agent.CHECKPOINTS_DB",
                        str(tmp_path / "ckpt.db"))
    return tmp_path


def _fake_agent(monkeypatch, answer=ANSWER):
    monkeypatch.setattr("app.rag.retrieve",
                        lambda query, top_k=10, llm_call=None: CHUNKS)
    monkeypatch.setattr("app.agent._call_llm", lambda prompt: answer)


def _result(answer=ANSWER, status="verified"):
    return {"answer": answer, "verified": status == "verified",
            "answer_status": status,
            "citations": [{"source": "2022-bethlehem-brain-charts.pdf",
                           "page": 3}],
            "actual_citations": [{"source": "2022-bethlehem-brain-charts.pdf",
                                  "page": 3}],
            "candidate_citations": [], "candidate_chunks": [],
            "trace": {}, "error_code": ""}


def _read_sse(resp):
    return [json.loads(line[5:].strip()) for line in resp.iter_lines()
            if line.startswith("data:")]


def _session():
    return f"s-{uuid.uuid4().hex[:8]}"


# ---------------- T21：/ask 与 SSE 一致 ----------------

def test_t21_ask_and_stream_consistent(monkeypatch):
    _fake_agent(monkeypatch)
    client = TestClient(app)
    ask = client.post("/ask", json={"query": QUERY}).json()
    resp = client.post("/ask/stream",
                       json={"query": QUERY, "progress_events": True})
    assert resp.status_code == 200
    events = _read_sse(resp)
    types = [e["type"] for e in events]
    # 正文拼接无损、引用/状态一致、终态恰好一个
    assert "".join(e["text"] for e in events if e["type"] == "token") \
        == ask["answer"] == ANSWER
    done = [e for e in events if e["type"] == "done"]
    assert len(done) == 1 and "error" not in types
    assert done[0]["citations"] == ask["citations"]
    assert done[0]["answer_status"] == ask["answer_status"] == "verified"
    # request_id 全程一致、seq 单调、阶段顺序正确、token 在核查之后
    rid = resp.headers["X-Request-ID"]
    assert all(e["request_id"] == rid for e in events)
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    for stage in ("started", "planning", "retrieving", "tool_started",
                  "tool_finished", "verifying"):
        assert stage in types, types
    assert types.index("verifying") < types.index("token")
    assert types[-1] == "done"
    tool_events = [e for e in events if e["type"].startswith("tool_")]
    assert all(set(e) <= {"type", "request_id", "seq", "stage", "tool",
                          "status", "elapsed_ms"} for e in tool_events)


def test_t21_retrying_event_and_verified_before_token(monkeypatch):
    drafts = iter(["峰值在 28.7 岁 [来源：2022-bethlehem-brain-charts.pdf p.99]",
                   ANSWER])
    monkeypatch.setattr("app.rag.retrieve",
                        lambda query, top_k=10, llm_call=None: CHUNKS)
    monkeypatch.setattr("app.agent._call_llm",
                        lambda prompt: next(drafts, ANSWER))
    client = TestClient(app)
    events = _read_sse(client.post(
        "/ask/stream", json={"query": QUERY, "progress_events": True}))
    types = [e["type"] for e in events]
    assert "retrying" in types
    assert types.index("retrying") < types.index("token")
    assert "".join(e["text"] for e in events if e["type"] == "token") == ANSWER
    assert len([e for e in events if e["type"] == "done"]) == 1


def test_t21_legacy_client_unchanged(monkeypatch):
    """旧客户端不带 progress_events：只收 token/done，契约不变。"""
    _fake_agent(monkeypatch)
    client = TestClient(app)
    events = _read_sse(client.post("/ask/stream", json={"query": QUERY}))
    assert {e["type"] for e in events} == {"token", "done"}


def test_t21_progress_error_sanitized(monkeypatch):
    def boom(query, history=None, **kw):
        raise RuntimeError("secret prompt sk-123456 检索挂了")

    monkeypatch.setattr("app.main.run", boom)
    client = TestClient(app)
    resp = client.post("/ask/stream",
                       json={"query": QUERY, "progress_events": True})
    body = resp.text
    events = _read_sse(resp)
    assert [e["type"] for e in events] == ["started", "error"]
    assert events[0]["seq"] < events[1]["seq"]
    assert "sk-123456" not in body and "secret prompt" not in body
    assert events[1]["error_code"] == "internal_error"
    assert events[1]["message"] == "问答失败，请稍后重试。"


# ---------------- T22：延迟/超时/异常/停止 ----------------

def _slow_checkpoint_run(entered, calls, delay=3.0):
    def slow(query, history=None, thread_id=None, request_id=None,
             run_context=None, history_summary=None):
        entered.set()
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            run_context.checkpoint()
            calls.append(time.monotonic())
            time.sleep(0.02)
        return _result()
    return slow


def test_t22_cancel_via_endpoint_no_new_calls(monkeypatch, tmp_db):
    entered, calls = threading.Event(), []
    monkeypatch.setattr("app.main.run", _slow_checkpoint_run(entered, calls))
    session = _session()
    rid = str(uuid.uuid4())
    outcome = {}

    def do_ask():
        with TestClient(app) as client:
            outcome["resp"] = client.post(
                "/ask", json={"query": QUERY, "thread_id": session},
                headers={"X-Request-ID": rid})

    thread = threading.Thread(target=do_ask)
    thread.start()
    assert entered.wait(timeout=5)
    client = TestClient(app)
    cancel = client.post(f"/requests/{rid}/cancel")
    assert cancel.json()["cancelled"] is True
    thread.join(timeout=10)
    assert not thread.is_alive()
    data = outcome["resp"].json()
    assert data["answer_status"] == "error"
    assert data["error_code"] == "cancelled"
    stopped_at = len(calls)
    time.sleep(0.15)
    assert len(calls) == stopped_at  # 取消后不再派发
    assert client.get(f"/sessions/{session}").json()["history"] == []
    # 重复取消安全
    assert client.post(f"/requests/{rid}/cancel").json()["cancelled"] is False


def test_t22_cancel_real_agent_no_history_write(monkeypatch, tmp_db):
    """真实图路径：回答员 LLM 慢调用期间取消，迟到结果不写历史，
    之后同会话可正常再问、只追加一轮。"""
    monkeypatch.setattr("app.rag.retrieve",
                        lambda query, top_k=10, llm_call=None: CHUNKS)
    entered = threading.Event()

    def slow_llm(prompt):
        entered.set()
        time.sleep(0.6)
        return ANSWER

    monkeypatch.setattr("app.agent._call_llm", slow_llm)
    session, rid = _session(), str(uuid.uuid4())
    outcome = {}

    def do_ask():
        with TestClient(app) as client:
            outcome["resp"] = client.post(
                "/ask", json={"query": QUERY, "thread_id": session},
                headers={"X-Request-ID": rid})

    thread = threading.Thread(target=do_ask)
    thread.start()
    assert entered.wait(timeout=5)
    TestClient(app).post(f"/requests/{rid}/cancel")
    thread.join(timeout=10)
    assert outcome["resp"].json()["error_code"] == "cancelled"
    client = TestClient(app)
    assert client.get(f"/sessions/{session}").json()["history"] == []
    monkeypatch.setattr("app.agent._call_llm", lambda prompt: ANSWER)
    resp = client.post("/ask", json={"query": QUERY, "thread_id": session})
    assert resp.json()["answer_status"] == "verified"
    history = client.get(f"/sessions/{session}").json()["history"]
    assert len(history) == 2 and history[1]["content"] == ANSWER


def test_t22_timeout_single_error_budget_not_double(monkeypatch):
    monkeypatch.setattr(harness, "RUN_TIMEOUT_SECONDS", 0.25)
    captured = {}

    def slow(query, history=None, thread_id=None, request_id=None,
             run_context=None, history_summary=None):
        captured["ctx"] = run_context
        run_context.reserve_call("llm")
        while True:
            run_context.checkpoint()
            time.sleep(0.02)

    monkeypatch.setattr("app.main.run", slow)
    client = TestClient(app)
    events = _read_sse(client.post(
        "/ask/stream", json={"query": QUERY, "progress_events": True}))
    errors = [e for e in events if e["type"] == "error"]
    assert len(errors) == 1 and errors[0]["error_code"] == "timeout"
    assert not [e for e in events if e["type"] in ("token", "done")]
    assert captured["ctx"].call_count == 1  # 预算只扣一次


def test_t22_disconnect_cancels_and_no_write(monkeypatch, tmp_db):
    entered, calls = threading.Event(), []
    session = _session()
    handle = execution.submit(
        _slow_checkpoint_run(entered, calls), QUERY, thread_id=session,
        request_id="disconnect-1", progress_enabled=True,
        timeout_seconds=10)

    class FakeRequest:
        async def is_disconnected(self):
            return entered.is_set()

    async def collect():
        return [chunk async for chunk in
                main._stream_events(handle, FakeRequest())]

    chunks = asyncio.run(collect())
    events = [json.loads(c[5:]) for c in chunks]
    assert [e["type"] for e in events] == ["started"]  # 断连后不再发送
    assert handle.ctx.cancelled
    assert handle.ctx.cancel_reason == "disconnect"
    assert handle.ctx.terminal_type == "error"  # 服务端保留终态
    with pytest.raises(harness.RunCancelled):
        handle.future.result(timeout=5)
    history, _ = execution.read_session(session)
    assert history == []


def test_t22_heartbeat(monkeypatch):
    monkeypatch.setenv("MEDEV_SSE_HEARTBEAT_SECONDS", "0.05")
    entered, calls = threading.Event(), []
    monkeypatch.setattr(
        "app.main.run", _slow_checkpoint_run(entered, calls, delay=0.4))
    client = TestClient(app)
    events = _read_sse(client.post(
        "/ask/stream", json={"query": QUERY, "progress_events": True}))
    heartbeats = [e for e in events if e["type"] == "heartbeat"]
    assert len(heartbeats) >= 2
    assert [e["type"] for e in events].count("done") == 1
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs)


def test_t22_budget_exceeded_stops_dispatch(monkeypatch):
    captured = {}

    def greedy(query, history=None, thread_id=None, request_id=None,
               run_context=None, history_summary=None):
        captured["ctx"] = run_context
        run_context.reserve_call("llm")
        run_context.reserve_call("llm")  # 超预算：抛错且不扣
        return _result()

    monkeypatch.setenv("MEDEV_MAX_CALLS_PER_RUN", "1")
    monkeypatch.setattr("app.main.run", greedy)
    client = TestClient(app)
    data = client.post("/ask", json={"query": QUERY}).json()
    assert data["answer_status"] == "error"
    assert data["error_code"] == "budget_exceeded"
    assert captured["ctx"].call_count == 1


def test_t22_no_full_rerun_after_calls(monkeypatch):
    """已派发调用后图失败：直接上抛，不退回顺序执行从头重跑。"""
    _fake_agent(monkeypatch)

    class BrokenGraph:
        def invoke(self, initial, config=None):
            harness.get_run_context().reserve_call("llm")
            raise RuntimeError("图执行中途挂了")

    monkeypatch.setattr("app.agent._build_graph",
                        lambda checkpointer=None: BrokenGraph())
    sequential_calls = []
    monkeypatch.setattr(
        "app.agent._run_sequential",
        lambda initial: sequential_calls.append(1) or {})
    with pytest.raises(RuntimeError, match="图执行中途挂了"):
        agent.run(QUERY)
    assert sequential_calls == []


def test_t22_tool_cancel_checkpoint_and_events(monkeypatch):
    from app import tools

    monkeypatch.setattr(tools._TOOLS["local_search"], "func",
                        lambda query, top_k=10: {"chunks": CHUNKS})
    ctx = harness.RunContext("tool-1", progress_enabled=True)
    token = harness.set_request_context("tool-1", harness.TokenBudget(),
                                        run_context=ctx)
    try:
        out = tools.call_tool("local_search", query="secret-query", top_k=1)
        # 真实 retrieve 可能空库失败，但事件只带工具名/状态/耗时
        assert "success" in out
        blob = json.dumps(ctx.events)
        assert "secret-query" not in blob
        assert [e["type"] for e in ctx.events] == [
            "tool_started", "tool_finished"]
        ctx.cancel("user_stop")
        with pytest.raises(harness.RunCancelled):
            tools.call_tool("local_search", query="q", top_k=1)
    finally:
        harness.reset_request_context(token)


# ---------------- T23：history 语义与重启恢复 ----------------

def test_t23_history_semantics_and_restart(monkeypatch, tmp_db):
    _fake_agent(monkeypatch)
    client = TestClient(app)
    session = _session()
    # 省略 history + thread：恢复并只追加一轮
    client.post("/ask", json={"query": QUERY, "thread_id": session})
    client.post("/ask", json={"query": "那白质呢？", "thread_id": session})
    history = client.get(f"/sessions/{session}").json()["history"]
    assert len(history) == 4
    assert history[0]["content"] == QUERY
    # 显式空数组：明确清空本轮上下文，历史只剩本轮
    client.post("/ask", json={"query": QUERY, "history": [],
                              "thread_id": session})
    history = client.get(f"/sessions/{session}").json()["history"]
    assert len(history) == 2 and history[0]["content"] == QUERY
    # 不传会话 ID：无持久化
    other = _session()
    client.post("/ask", json={"query": QUERY})
    assert client.get(f"/sessions/{other}").json()["history"] == []
    # 重启恢复：清执行层内存缓存后历史仍在，追问只追加一轮
    execution.reset_for_tests()
    client2 = TestClient(app)
    assert len(client2.get(f"/sessions/{session}").json()["history"]) == 2
    client2.post("/ask", json={"query": "那白质呢？", "thread_id": session})
    assert len(client2.get(f"/sessions/{session}").json()["history"]) == 4


def test_t23_clear_version_conflict_and_persistence(monkeypatch, tmp_db):
    _fake_agent(monkeypatch)
    client = TestClient(app)
    session = _session()
    client.post("/ask", json={"query": QUERY, "thread_id": session})
    cleared = client.post(f"/sessions/{session}/clear").json()
    assert cleared["session_version"] == 1
    assert client.get(f"/sessions/{session}").json()["history"] == []
    # 旧版本请求明确冲突
    stale = client.post("/ask", json={"query": QUERY, "thread_id": session,
                                      "session_version": 0})
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "session_conflict"
    ok = client.post("/ask", json={"query": QUERY, "thread_id": session,
                                   "session_version": 1})
    assert ok.status_code == 200
    assert len(client.get(f"/sessions/{session}").json()["history"]) == 2
    # 重启后版本不回退、旧历史不复活
    execution.reset_for_tests()
    client2 = TestClient(app)
    assert client2.post("/ask", json={
        "query": QUERY, "thread_id": session,
        "session_version": 0}).status_code == 409
    assert len(client2.get(f"/sessions/{session}").json()["history"]) == 2


def test_idempotency_replay_and_conflict(monkeypatch, tmp_db):
    counter = {"n": 0}

    def counting(query, history=None, thread_id=None, request_id=None,
                 run_context=None, history_summary=None):
        counter["n"] += 1
        return _result()

    monkeypatch.setattr("app.main.run", counting)
    client = TestClient(app)
    session = _session()
    payload = {"query": QUERY, "thread_id": session,
               "idempotency_key": "key-1"}
    first = client.post("/ask", json=payload).json()
    second = client.post("/ask", json=payload).json()
    assert counter["n"] == 1  # 重复请求不重复执行/写入
    assert second["answer"] == first["answer"]
    assert second["trace"].get("idempotent_replay") is True
    conflict = client.post("/ask", json={**payload, "query": "别的问题几岁？"})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "idempotency_conflict"


# ---------------- T24：同/异会话并发 ----------------

def test_t24_same_session_serial_no_lost_turn(monkeypatch, tmp_db):
    _fake_agent(monkeypatch)
    session = _session()
    results = {}

    def ask(tag, query):
        with TestClient(app) as client:
            results[tag] = client.post(
                "/ask", json={"query": query, "thread_id": session})

    threads = [threading.Thread(target=ask, args=("a", QUERY)),
               threading.Thread(target=ask, args=("b", "那白质呢？"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert all(r.status_code == 200 for r in results.values())
    history = TestClient(app).get(f"/sessions/{session}").json()["history"]
    assert len(history) == 4  # 两轮都在，不丢轮
    assert {history[0]["content"], history[2]["content"]} == {QUERY, "那白质呢？"}


def test_t24_different_sessions_parallel_no_cross_write(monkeypatch, tmp_db):
    barrier = threading.Barrier(2)
    entered = []

    def parallel(query, history=None, thread_id=None, request_id=None,
                 run_context=None, history_summary=None):
        entered.append(query)
        barrier.wait(timeout=10)  # 两会话必须能同时进入，串行会超时
        return _result(answer=f"答：{query}")

    monkeypatch.setattr("app.main.run", parallel)
    outcomes = {}

    def ask(tag, session, query):
        with TestClient(app) as client:
            outcomes[tag] = client.post(
                "/ask", json={"query": query, "thread_id": session}).json()

    s1, s2 = _session(), _session()
    threads = [threading.Thread(target=ask, args=("a", s1, "问题一几岁？")),
               threading.Thread(target=ask, args=("b", s2, "问题二几岁？"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert outcomes["a"]["answer"] == "答：问题一几岁？"
    assert outcomes["b"]["answer"] == "答：问题二几岁？"
    assert len(entered) == 2


def test_t24_clear_during_inflight_old_result_discarded(monkeypatch, tmp_db):
    monkeypatch.setattr("app.rag.retrieve",
                        lambda query, top_k=10, llm_call=None: CHUNKS)
    entered = threading.Event()

    def slow_llm(prompt):
        entered.set()
        time.sleep(0.6)
        return ANSWER

    monkeypatch.setattr("app.agent._call_llm", slow_llm)
    session = _session()
    outcome = {}

    def do_ask():
        with TestClient(app) as client:
            outcome["resp"] = client.post(
                "/ask", json={"query": QUERY, "thread_id": session})

    thread = threading.Thread(target=do_ask)
    thread.start()
    assert entered.wait(timeout=5)
    client = TestClient(app)
    cleared = client.post(f"/sessions/{session}/clear").json()
    assert cleared["session_version"] == 1
    thread.join(timeout=10)
    assert outcome["resp"].json()["error_code"] == "cancelled"
    assert client.get(f"/sessions/{session}").json()["history"] == []
    monkeypatch.setattr("app.agent._call_llm", lambda prompt: ANSWER)
    client.post("/ask", json={"query": "那白质呢？", "thread_id": session,
                              "session_version": 1})
    history = client.get(f"/sessions/{session}").json()["history"]
    assert len(history) == 2 and history[0]["content"] == "那白质呢？"


# ---------------- T25：慢请求 + 健康检查 + 队列填满 ----------------

def test_t25_overload_429_health_and_recovery(monkeypatch):
    monkeypatch.setenv("MEDEV_MAX_CONCURRENT", "1")
    monkeypatch.setenv("MEDEV_MAX_QUEUE", "1")
    release = threading.Event()
    entered = threading.Event()

    def slow(query, history=None, thread_id=None, request_id=None,
             run_context=None, history_summary=None):
        entered.set()
        release.wait(timeout=10)
        return _result()

    monkeypatch.setattr("app.main.run", slow)
    outcomes = {}

    def ask(tag):
        with TestClient(app) as client:
            outcomes[tag] = client.post("/ask", json={"query": QUERY})

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5)
    deadline = time.monotonic() + 5
    while execution.stats()["admitted"] < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert execution.stats()["admitted"] == 2  # 1 执行 + 1 排队已满
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200 and health.json() == {"status": "ok"}
    rejected = client.post("/ask", json={"query": QUERY})
    assert rejected.status_code == 429
    assert rejected.headers.get("Retry-After")
    assert rejected.json()["error"]["code"] == "overloaded"
    rejected_stream = client.post("/ask/stream", json={"query": QUERY})
    assert rejected_stream.status_code == 429
    release.set()
    for t in threads:
        t.join(timeout=15)
    assert all(r.status_code == 200 for r in outcomes.values())
    # 释放后恢复，运行/排队归零
    assert client.post("/ask", json={"query": QUERY}).status_code == 200
    stats = execution.stats()
    assert stats["admitted"] == 0 and stats["inflight"] == 0
    assert stats["rejected_overload"] == 2


def test_t25_first_progress_event_fast_under_concurrency(monkeypatch):
    """5 并发 mock 慢执行：首个进度事件（started）耗时分布，P95 应
    远低于计划书 500ms 门槛（mock 数字，非真实模型吞吐）。"""
    def slow(query, history=None, thread_id=None, request_id=None,
             run_context=None, history_summary=None):
        time.sleep(0.3)
        return _result()

    latencies = []
    handles = []
    for i in range(5):
        start = time.monotonic()
        handle = execution.submit(slow, QUERY, request_id=f"load-{i}",
                                  progress_enabled=True, timeout_seconds=10)
        event = handle.event_queue.get(timeout=5)
        assert event["type"] == "started"
        latencies.append((time.monotonic() - start) * 1000)
        handles.append(handle)
    for handle in handles:
        assert handle.future.result(timeout=10)["answer"] == ANSWER
    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    assert p95 <= 500, latencies


# ---------------- T26：Streamlit 解析/取消/清空逻辑 ----------------

def test_t26_client_event_state_machine():
    state = new_state(generation=0, request_id="r1")
    lines = [
        'data: {"type": "started", "request_id": "r1", "seq": 1, "stage": "accepted"}',
        'data: {"type": "planning", "request_id": "r1", "seq": 2, "stage": "planning"}',
        'data: {"type": "tool_started", "request_id": "r1", "seq": 3, "stage": "tool", "tool": "local_search", "status": "running"}',
        'data: {"type": "heartbeat", "request_id": "r1", "seq": 4, "stage": "tool"}',
        'data: {"type": "verifying", "request_id": "r1", "seq": 5, "stage": "verifying"}',
        'data: {"type": "token", "request_id": "r1", "seq": 6, "stage": "answering", "text": "答案"}',
        'data: {"type": "done", "request_id": "r1", "seq": 7, "stage": "done", "verified": true, "answer_status": "verified", "citations": [{"source": "a.pdf", "page": 1}]}',
    ]
    for line in lines:
        assert apply_event(state, parse_sse_line(line), generation=0)
    assert state.status == "done" and state.text == "答案"
    assert display_kind(state) == "answered"
    assert state.heartbeat_count == 1
    # 终态后事件与重复 seq 忽略
    assert not apply_event(state, {"type": "error", "request_id": "r1",
                                   "seq": 8, "message": "迟到错误"})
    assert state.status == "done"
    assert parse_sse_line(": comment") is None
    assert parse_sse_line("data: not-json") is None
    assert parse_sse_line("") is None


def test_t26_error_not_no_evidence_and_clear_guard():
    err = new_state(0, "r1")
    apply_event(err, {"type": "error", "request_id": "r1", "seq": 1,
                      "error_code": "internal_error",
                      "message": "问答失败，请稍后重试。"})
    assert display_kind(err) == "error"
    refused = new_state(0, "r2")
    apply_event(refused, {"type": "done", "request_id": "r2", "seq": 1,
                          "verified": False, "answer_status": "refused",
                          "citations": []})
    assert display_kind(refused) == "no_evidence"
    cancelled = new_state(0, "r3")
    apply_event(cancelled, {"type": "error", "request_id": "r3", "seq": 1,
                            "error_code": "cancelled",
                            "message": "请求已取消。"})
    assert display_kind(cancelled) == "cancelled"
    # 清空后旧 generation/旧 request 的事件不覆盖新界面
    old = new_state(0, "old-req")
    apply_event(old, {"type": "token", "request_id": "old-req", "seq": 1,
                      "text": "旧答案"})
    fresh = cleared_state(old)
    assert fresh.generation == 1 and fresh.text == ""
    fresh.request_id = "new-req"
    fresh.status = "running"
    assert not apply_event(fresh, {"type": "token",
                                   "request_id": "old-req", "seq": 2,
                                   "text": "旧答案续"}, generation=0)
    assert not apply_event(fresh, {"type": "token",
                                   "request_id": "old-req", "seq": 3,
                                   "text": "旧答案续"}, generation=1)
    assert fresh.text == ""
    # 停止/清空路径与载荷
    assert cancel_path("abc") == "/requests/abc/cancel"
    assert clear_path("s1") == "/sessions/s1/clear"
    payload = build_ask_payload("q", [], "s1", 2, "idem-1")
    assert payload == {"query": "q", "history": [], "thread_id": "s1",
                       "progress_events": True, "session_version": 2,
                       "idempotency_key": "idem-1"}


# ---------------- 回退开关 ----------------

def test_rollback_legacy_path_t21_t23(monkeypatch, tmp_db):
    monkeypatch.setenv("MEDEV_S2_ASYNC", "false")
    monkeypatch.setenv("MEDEV_S2_PROGRESS", "false")
    _fake_agent(monkeypatch)
    client = TestClient(app)
    session = _session()
    # T21 离线版：旧路径 token 拼接无损、单终态、无进度事件
    events = _read_sse(client.post(
        "/ask/stream", json={"query": QUERY, "progress_events": True,
                             "thread_id": session}))
    assert {e["type"] for e in events} == {"token", "done"}
    assert "".join(e["text"] for e in events
                   if e["type"] == "token") == ANSWER
    # T23 离线版：旧路径会话恢复
    client.post("/ask", json={"query": "那白质呢？", "thread_id": session})
    history = client.get(f"/sessions/{session}").json()["history"]
    assert len(history) == 4


def test_progress_forced_off_by_env(monkeypatch):
    monkeypatch.setenv("MEDEV_S2_PROGRESS", "false")
    _fake_agent(monkeypatch)
    client = TestClient(app)
    events = _read_sse(client.post(
        "/ask/stream", json={"query": QUERY, "progress_events": True}))
    assert {e["type"] for e in events} == {"token", "done"}
