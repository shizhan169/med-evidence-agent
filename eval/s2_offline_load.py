"""S2 离线负载测量（mock 延迟，不是真实模型吞吐）。

不调真实 LLM/Qwen-VL、不联网。mock run 只 sleep 并发进度事件，
测的是执行层/SSE 通路本身：首个进度事件、首个正文 token、总耗时
分布，以及 1/5/10/20/50 并发分档的提交/受理/完成/限流/异常/取消。

跑法（仓库根目录）：python eval/s2_offline_load.py
输出 JSON 到 stdout。数字只能证明离线通路与准入行为，不能当作
真实模型吞吐量（计划书 S2 验收证据要求）。
"""
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import execution  # noqa: E402

MOCK_DELAY = 0.05


def mock_run(query, history=None, thread_id=None, request_id=None,
             run_context=None, history_summary=None):
    """mock 执行：发阶段进度后 sleep，模拟慢模型占用 worker。"""
    if run_context is not None:
        run_context.emit_progress("planning")
        run_context.emit_progress("retrieving")
    deadline = time.monotonic() + MOCK_DELAY
    while time.monotonic() < deadline:
        if run_context is not None:
            run_context.checkpoint()
        time.sleep(0.005)
    if run_context is not None:
        run_context.emit_progress("verifying")
    return {"answer": "mock 答案 [来源：mock.pdf p.1]", "verified": True,
            "answer_status": "verified",
            "citations": [{"source": "mock.pdf", "page": 1}],
            "actual_citations": [{"source": "mock.pdf", "page": 1}],
            "candidate_citations": [], "candidate_chunks": [],
            "trace": {}, "error_code": ""}


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(pct / 100 * len(ordered)))
    return round(ordered[idx] * 1000, 2)


def summarize(values):
    return {"n": len(values), "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
            "max_ms": percentile(values, 100)}


def run_tier(concurrency, total):
    """执行层分档：concurrency 个客户端线程提交 total 个 mock 请求。"""
    execution.reset_for_tests()
    counts = {"submitted": 0, "accepted": 0, "completed": 0,
              "rejected_overload": 0, "errors": 0, "cancelled": 0}
    first_progress, total_latency = [], []
    lock = threading.Lock()

    def one(i):
        start = time.monotonic()
        with lock:
            counts["submitted"] += 1
        try:
            handle = execution.submit(
                mock_run, "mock 问题几岁？", request_id=f"tier-{i}",
                progress_enabled=True, timeout_seconds=30)
        except execution.OverloadedError:
            with lock:
                counts["rejected_overload"] += 1
            return
        with lock:
            counts["accepted"] += 1
        event = handle.event_queue.get(timeout=10)
        assert event["type"] == "started"
        with lock:
            first_progress.append(time.monotonic() - start)
        try:
            handle.future.result(timeout=30)
            with lock:
                counts["completed"] += 1
                total_latency.append(time.monotonic() - start)
        except Exception:
            with lock:
                counts["errors"] += 1

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=concurrency) as pool:
        list(pool.map(one, range(total)))
    stats = execution.stats()
    return {"concurrency": concurrency, "total": total, **counts,
            "first_progress_event": summarize(first_progress),
            "total_latency": summarize(total_latency),
            "admitted_after": stats["admitted"],
            "inflight_after": stats["inflight"]}


def run_sse(concurrency=5, total=20):
    """真实 SSE 通路（TestClient + mock run）：首进度/首 token/总耗时。"""
    from fastapi.testclient import TestClient

    import app.main as main

    execution.reset_for_tests()
    original = main.run
    main.run = mock_run
    first_progress, first_token, total_latency = [], [], []
    lock = threading.Lock()
    errors = {"n": 0}

    def one(i):
        start = time.monotonic()
        seen = {}
        try:
            with TestClient(main.app) as client:
                with client.stream(
                        "POST", "/ask/stream",
                        json={"query": "mock 问题几岁？",
                              "progress_events": True}) as resp:
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        event = json.loads(line[5:].strip())
                        seen.setdefault(event["type"],
                                        time.monotonic() - start)
            with lock:
                progress_times = [v for k, v in seen.items()
                                  if k not in ("token", "done", "error")]
                if progress_times:
                    first_progress.append(min(progress_times))
                if "token" in seen:
                    first_token.append(seen["token"])
                total_latency.append(time.monotonic() - start)
        except Exception:
            with lock:
                errors["n"] += 1

    try:
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency) as pool:
            list(pool.map(one, range(total)))
    finally:
        main.run = original
    return {"concurrency": concurrency, "total": total,
            "errors": errors["n"],
            "first_progress_event": summarize(first_progress),
            "first_token": summarize(first_token),
            "total_latency": summarize(total_latency)}


def main():
    report = {
        "mock": True,
        "note": "mock 延迟测量，不是真实模型吞吐量",
        "mock_delay_seconds": MOCK_DELAY,
        "max_concurrent": execution.stats()["max_concurrent"],
        "max_queue": execution.stats()["max_queue"],
        "main_tier_5_concurrency_100_requests": run_tier(5, 100),
        "sse_5_concurrency_20_requests": run_sse(5, 20),
        "tiers": [run_tier(c, 50) for c in (1, 5, 10, 20, 50)],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
