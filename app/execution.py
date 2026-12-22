"""S2 执行层：有界执行器、准入控制、取消注册表、会话串行与版本、
幂等、staging 提升。

设计要点（计划书 S2.1/S2.2，离线实施）：
- 普通 /ask 与 SSE 共用同一条执行路径和同一份 RunContext，结果只有
  一份；区别只在事件出口与终态呈现。
- 并发与队列都有界：worker 数 + 排队数超限直接抛 OverloadedError，
  API 层转 429 + Retry-After，不新建无界线程、不无限排队。准入名额
  在 worker 真正退出时才释放——取消/超时后正在跑的同步推理占用原
  配额直到退出，迟到结果丢弃。
- 同会话串行（每会话一把锁，等待时轮询取消/截止），不同会话并行、
  不串写。会话版本：清空递增版本并取消该会话在途请求；canonical
  历史按版本命名空间存放（v0 就是原 thread_id，兼容 B1 数据），
  版本号持久化在 checkpointer 的 meta 线程里，重启不复活旧历史。
- 每轮问答先写 staging 线程（唯一命名空间），成功且未取消、版本未
  变才提升（复制）到 canonical；取消/超时/清空后 staging 直接丢弃，
  迟到答案不写入会话。提升目标是提交时版本对应的命名空间，即使
  清空与提升竞态，旧结果也只会落进旧命名空间，进不了新会话。
- 幂等键与 request_id 分离：同键同载荷重复请求返回同一份结果、
  不重复执行不重复写入；在途重复请求等待首个完成；同键异载荷
  明确冲突。失败（异常/取消）不缓存，允许用同键重试。
"""
import concurrent.futures
import copy
import hashlib
import json
import queue
import threading
import time
import uuid

from . import harness
from .config import s2_max_concurrent, s2_max_queue, s2_retry_after_seconds


class OverloadedError(Exception):
    """准入超限：并发+队列已满，明确拒绝而不是无限排队。"""

    error_code = "overloaded"

    def __init__(self, retry_after=None):
        self.retry_after = retry_after or s2_retry_after_seconds()
        super().__init__(f"服务繁忙，请 {self.retry_after} 秒后重试")


class SessionConflictError(Exception):
    """会话版本冲突 / 幂等键载荷冲突：明确 409，不静默覆盖。"""

    def __init__(self, message, error_code="session_conflict"):
        self.error_code = error_code
        super().__init__(message)


# ---- 全局状态（单进程；多进程部署需外置，离线实施不做）----
_lock = threading.Lock()
_executor = None
_executor_workers = None
_admitted = 0
_stats = {"submitted": 0, "completed": 0, "rejected_overload": 0,
          "cancelled": 0, "failed": 0}
_inflight = {}          # request_id -> set[RunContext]
_session_locks = {}     # session_id -> threading.Lock
_session_versions = {}  # session_id -> int（缓存，持久化在 meta 线程）
_idempotency = {}       # key -> record dict
_IDEMPOTENCY_TTL_SECONDS = 3600


def stats() -> dict:
    with _lock:
        return {**_stats, "admitted": _admitted,
                "inflight": sum(len(v) for v in _inflight.values()),
                "max_concurrent": s2_max_concurrent(),
                "max_queue": s2_max_queue()}


def reset_for_tests():
    """清掉全部执行层状态（测试隔离用；生产不调）。"""
    global _executor, _executor_workers, _admitted
    with _lock:
        executor, _executor, _executor_workers = _executor, None, None
        _admitted = 0
        _stats.update({k: 0 for k in _stats})
        _inflight.clear()
        _session_locks.clear()
        _session_versions.clear()
        _idempotency.clear()
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


def _get_executor(workers):
    global _executor, _executor_workers
    with _lock:
        if _executor is None or _executor_workers != workers:
            old = _executor
            _executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="medev-ask")
            _executor_workers = workers
            if old is not None:
                old.shutdown(wait=False, cancel_futures=False)
        return _executor


# ---- 会话版本与 canonical/staging 命名空间 ----
def _meta_thread(session_id):
    return f"__medev_meta__::{session_id}"


def _canonical_thread(session_id, version):
    return session_id if not version else f"{session_id}::v{version}"


def _open_graph():
    """打开 checkpointer + 图；不可用返回 (None, None)。调用方负责
    用返回的 cm 做 with。"""
    from .agent import _build_graph, _get_checkpointer_cm

    cm = _get_checkpointer_cm()
    if cm is None:
        return None, None
    return cm, _build_graph


def _read_persisted_version(session_id):
    try:
        cm, build = _open_graph()
        if cm is None:
            return None
        with cm as checkpointer:
            graph = build(checkpointer)
            snap = graph.get_state(
                {"configurable": {"thread_id": _meta_thread(session_id)}})
        history = (snap.values or {}).get("history") or []
        if history:
            return int(json.loads(history[0]["content"])["version"])
    except Exception as e:
        print(f"[execution] 读会话版本失败 {session_id}：{e}")
    return None


def get_session_version(session_id) -> int:
    with _lock:
        if session_id in _session_versions:
            return _session_versions[session_id]
    version = _read_persisted_version(session_id) or 0
    with _lock:
        return _session_versions.setdefault(session_id, version)


def _persist_version(session_id, version) -> bool:
    try:
        cm, build = _open_graph()
        if cm is None:
            return False
        with cm as checkpointer:
            graph = build(checkpointer)
            graph.update_state(
                {"configurable": {"thread_id": _meta_thread(session_id)}},
                {"history": [{"role": "system",
                              "content": json.dumps({"version": version})}]})
        return True
    except Exception as e:
        print(f"[execution] 持久化会话版本失败 {session_id}：{e}")
        return False


def clear_session(session_id) -> int:
    """清空对话：版本 +1 并持久化，取消该会话全部在途请求，删掉旧
    canonical 命名空间。旧请求即使迟到完成也提升不进新版本。"""
    get_session_version(session_id)  # 先填充缓存，避免持锁读库
    with _lock:
        version = _session_versions[session_id] + 1
        _session_versions[session_id] = version
        inflight = [ctx for ctxs in _inflight.values() for ctx in ctxs
                    if ctx.session_id == session_id]
    _persist_version(session_id, version)
    for ctx in inflight:
        ctx.cancel("session_cleared")
    # 尽力删旧命名空间（v0 与上一版本）；删不掉也不影响正确性，
    # 新版本读的是新命名空间。
    for old_version in {0, version - 1}:
        _delete_thread(_canonical_thread(session_id, old_version))
    return version


def _delete_thread(thread_id):
    try:
        cm, _build = _open_graph()
        if cm is None:
            return
        with cm as checkpointer:
            delete = getattr(checkpointer, "delete_thread", None)
            if delete is not None:
                delete(thread_id)
    except Exception as e:
        print(f"[execution] 删除线程 {thread_id} 失败：{e}")


def read_session(session_id):
    """读当前版本 canonical 历史 + 摘要；不可用返回 ([], "")。"""
    version = get_session_version(session_id)
    return _read_canonical(session_id, version)


def _read_canonical(session_id, version):
    try:
        cm, build = _open_graph()
        if cm is None:
            return [], ""
        with cm as checkpointer:
            graph = build(checkpointer)
            snap = graph.get_state({"configurable": {
                "thread_id": _canonical_thread(session_id, version)}})
        values = snap.values or {}
        return values.get("history") or [], values.get("history_summary") or ""
    except Exception as e:
        print(f"[execution] 读会话失败 {session_id}：{e}")
        return [], ""


def _promote_staging(staging_thread, session_id, version) -> bool:
    """把 staging 的最终 state 复制到提交时版本的 canonical 命名空间，
    然后删 staging。staging 无历史（假 run/checkpointer 不可用）时
    不提升、不覆盖 canonical。"""
    try:
        cm, build = _open_graph()
        if cm is None:
            return False
        with cm as checkpointer:
            graph = build(checkpointer)
            snap = graph.get_state(
                {"configurable": {"thread_id": staging_thread}})
            values = dict(snap.values or {})
            if not values.get("history"):
                return False
            graph.update_state(
                {"configurable": {
                    "thread_id": _canonical_thread(session_id, version)}},
                values)
            delete = getattr(checkpointer, "delete_thread", None)
            if delete is not None:
                delete(staging_thread)
        return True
    except Exception as e:
        print(f"[execution] 提升 staging 失败 {staging_thread}：{e}")
        return False


# ---- 取消注册表 ----
def cancel_request(request_id, reason="user_stop") -> int:
    """按 request_id 取消在途请求，返回被取消的上下文数（0 表示
    不存在或已完成，前端停止按钮可安全重复点）。"""
    with _lock:
        ctxs = list(_inflight.get(request_id) or [])
    count = 0
    for ctx in ctxs:
        if ctx.cancel(reason):
            count += 1
    return count


def _register(ctx):
    with _lock:
        _inflight.setdefault(ctx.request_id, set()).add(ctx)


def _unregister(ctx):
    with _lock:
        ctxs = _inflight.get(ctx.request_id)
        if ctxs is not None:
            ctxs.discard(ctx)
            if not ctxs:
                _inflight.pop(ctx.request_id, None)


def _session_lock(session_id):
    with _lock:
        return _session_locks.setdefault(session_id, threading.Lock())


# ---- 幂等 ----
def _fingerprint(query, history, thread_id):
    payload = json.dumps({"query": query, "history": history,
                          "thread_id": thread_id},
                         ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _idempotency_claim(key, fingerprint, ctx):
    """返回 (role, record)：role=owner 本请求执行；role=done 直接用
    缓存结果；在途则等待（轮询自己的取消/截止）后重新判定。"""
    while True:
        now = time.monotonic()
        with _lock:
            # 顺手清过期记录，避免无界增长
            expired = [k for k, r in _idempotency.items()
                       if r["state"] == "done"
                       and now - r["created_at"] > _IDEMPOTENCY_TTL_SECONDS]
            for k in expired:
                _idempotency.pop(k, None)
            record = _idempotency.get(key)
            if record is None:
                record = {"fingerprint": fingerprint, "state": "running",
                          "result": None, "event": threading.Event(),
                          "created_at": now, "request_id": ctx.request_id}
                _idempotency[key] = record
                return "owner", record
            if record["fingerprint"] != fingerprint:
                raise SessionConflictError(
                    "幂等键已用于不同请求", error_code="idempotency_conflict")
            if record["state"] == "done":
                return "done", record
            event = record["event"]
        # 在途：等首个完成；自己被取消/超时就先退出，不重复执行
        while not event.wait(timeout=0.02):
            ctx.checkpoint(where="idempotency:wait")


def _idempotency_finish(key, record, result):
    """成功且非 error 终态才缓存；失败/取消删记录放行重试。"""
    with _lock:
        if (result is not None
                and result.get("answer_status") != "error"
                and _idempotency.get(key) is record):
            record["state"] = "done"
            record["result"] = copy.deepcopy(result)
        elif _idempotency.get(key) is record:
            _idempotency.pop(key, None)
        record["event"].set()


# ---- 执行 ----
class ExecutionHandle:
    def __init__(self, ctx, future, event_queue):
        self.ctx = ctx
        self.future = future
        self.event_queue = event_queue


def submit(run_fn, query, history=None, thread_id="", request_id=None,
           progress_enabled=False, idempotency_key="",
           session_version=None, timeout_seconds=None) -> ExecutionHandle:
    """受理一次问答：版本校验 → 建上下文 → 准入 → 入有界执行器。
    超限抛 OverloadedError，版本/幂等冲突抛 SessionConflictError。
    started 事件在受理时立即发（排队中也算已受理进度）。"""
    global _admitted
    thread_id = thread_id or ""
    if idempotency_key:
        # 前置冲突校验：同键异载荷在受理前明确 409，不占执行器名额；
        # worker 内 claim 仍做竞态兜底。
        fingerprint = _fingerprint(query, history, thread_id)
        with _lock:
            record = _idempotency.get(idempotency_key)
            if record is not None and record["fingerprint"] != fingerprint:
                raise SessionConflictError(
                    "幂等键已用于不同请求", error_code="idempotency_conflict")
    version = get_session_version(thread_id) if thread_id else None
    if (thread_id and session_version is not None
            and session_version != version):
        raise SessionConflictError(
            f"会话版本已变化（当前 {version}），请刷新后重试")
    event_queue = queue.Queue()
    ctx = harness.RunContext(
        request_id or harness.new_request_id(),
        timeout_seconds=timeout_seconds,
        session_id=thread_id, session_version=version,
        idempotency_key=idempotency_key or "",
        progress_enabled=progress_enabled,
        event_sink=event_queue.put)
    workers, max_queue = s2_max_concurrent(), s2_max_queue()
    with _lock:
        if _admitted >= workers + max_queue:
            _stats["rejected_overload"] += 1
            raise OverloadedError()
        _admitted += 1
        _stats["submitted"] += 1
    _register(ctx)
    ctx.emit_progress("started")
    try:
        future = _get_executor(workers).submit(
            _worker, run_fn, query, history, thread_id, ctx)
    except BaseException:
        _unregister(ctx)
        with _lock:
            _admitted -= 1
        raise
    return ExecutionHandle(ctx, future, event_queue)


def _worker(run_fn, query, history, thread_id, ctx):
    global _admitted
    try:
        result = _execute(run_fn, query, history, thread_id, ctx)
        ctx.checkpoint(where="worker:done")
        with _lock:
            _stats["completed"] += 1
        return result
    except harness.RunCancelled:
        with _lock:
            _stats["cancelled"] += 1
        raise
    except BaseException:
        with _lock:
            _stats["failed"] += 1
        raise
    finally:
        _unregister(ctx)
        with _lock:
            _admitted -= 1


def _execute(run_fn, query, history, thread_id, ctx):
    idem_key = ctx.idempotency_key
    record = None
    if idem_key:
        role, record = _idempotency_claim(
            idem_key, _fingerprint(query, history, thread_id), ctx)
        if role == "done":
            result = copy.deepcopy(record["result"])
            _annotate_trace(result, ctx, idempotent_replay=True)
            return result
    try:
        result = _execute_locked(run_fn, query, history, thread_id, ctx)
    except BaseException:
        if record is not None:
            _idempotency_finish(idem_key, record, None)
        raise
    if record is not None:
        _idempotency_finish(idem_key, record, result)
    return result


def _execute_locked(run_fn, query, history, thread_id, ctx):
    """同会话串行：拿会话锁（等待时查取消/截止，取消了就不执行、
    不写入）；不同会话各拿各的锁并行。"""
    if not thread_id:
        result = run_fn(query, history=history, thread_id=None,
                        request_id=ctx.request_id, run_context=ctx)
        _annotate_trace(result, ctx)
        return result
    lock = _session_lock(thread_id)
    while not lock.acquire(timeout=0.02):
        ctx.checkpoint(where="session:wait")
    try:
        ctx.checkpoint(where="session:acquired")
        version = ctx.session_version
        staging = (f"{thread_id}::staging::{ctx.request_id}"
                   f"::{uuid.uuid4().hex[:8]}")
        if history is None:
            hist, summary = _read_canonical(thread_id, version)
        else:
            # 显式传 history（含 []）：用传来的，摘要由 agent 现算；
            # [] 即明确清空本轮上下文（T23）。
            hist, summary = history, None
        try:
            result = run_fn(query, history=hist, thread_id=staging,
                            request_id=ctx.request_id, run_context=ctx,
                            history_summary=summary)
        except BaseException:
            _delete_thread(staging)
            raise
        # 迟到结果丢弃：取消/超时/清空发生在执行期间就不提升、不返回
        try:
            ctx.checkpoint(where="session:promote")
            if get_session_version(thread_id) != version:
                raise harness.RunCancelled("会话已清空，旧结果丢弃",
                                           reason="session_cleared")
        except BaseException:
            _delete_thread(staging)
            raise
        persisted = _promote_staging(staging, thread_id, version)
        _annotate_trace(result, ctx, session_persisted=persisted)
        return result
    finally:
        lock.release()


def _annotate_trace(result, ctx, **extra):
    if isinstance(result, dict):
        trace = result.setdefault("trace", {})
        if isinstance(trace, dict):
            trace.setdefault("request_id", ctx.request_id)
            trace["session_version"] = ctx.session_version
            trace["call_count"] = ctx.call_count
            trace["calls_by_kind"] = ctx.calls_by_kind
            trace.update(extra)
