"""FastAPI 入口：/ask、/ask/stream（SSE）、/sessions、/health、/ready，
外加 S2 的取消与清空接口。

S2 执行模型：/ask 与 /ask/stream 共用 app.execution 的有界执行器与
同一份 RunContext（request_id、截止、调用预算、取消、会话版本），
一份执行结果两种呈现。SSE 进度事件（started/planning/retrieving/
tool_*/verifying/retrying/heartbeat）为 opt-in：请求带
progress_events=true（Streamlit 默认带）或 MEDEV_S2_PROGRESS=true 时
发送；旧客户端只收到 B1 的 token/done/error，字段只增不减。
MEDEV_S2_ASYNC=false 时走 B1 兼容路径（同步 run_with_timeout），
用于回退复测——该路径无准入/取消/会话串行，进度事件在执行完成后
补发（不实时、无 heartbeat）。
"""
import asyncio
import json
import logging
import queue
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import execution, harness
from .agent import _build_graph, _get_checkpointer_cm, _restore_history, run
from .config import s2_async_enabled, s2_heartbeat_seconds, s2_progress_mode

logger = logging.getLogger(__name__)

app = FastAPI(title="MedEvidence Agent")

# 请求追踪：每个请求一个 request_id，全链路日志、响应头、SSE 事件都用
# 同一个 ID。客户端传了 X-Request-ID 就沿用，没传就生成一个。
REQUEST_ID_HEADER = "X-Request-ID"


def _new_request_id() -> str:
    return str(uuid.uuid4())


class RequestIdMiddleware:
    """纯 ASGI 中间件：生成 request_id 挂到 scope state，响应头带回，
    记录开始/结束与耗时。用纯 ASGI 而不是 BaseHTTPMiddleware，避免
    SSE 进度事件被中间层缓冲、首个进度事件迟迟不 flush。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers") or []}
        request_id = headers.get(REQUEST_ID_HEADER.lower()) or _new_request_id()
        scope.setdefault("state", {})["request_id"] = request_id
        start = time.monotonic()
        logger.info("[%s] %s %s", request_id, scope.get("method"),
                    scope.get("path"))
        status = {}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                hdrs = [(k, v) for k, v in message.get("headers") or []
                        if k.decode("latin-1").lower()
                        != REQUEST_ID_HEADER.lower()]
                hdrs.append((REQUEST_ID_HEADER.encode("latin-1"),
                             request_id.encode("latin-1")))
                message = {**message, "headers": hdrs}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed_ms = (time.monotonic() - start) * 1000
            logger.info("[%s] %s %s -> %s %.1fms", request_id,
                        scope.get("method"), scope.get("path"),
                        status.get("code"), elapsed_ms)


app.add_middleware(RequestIdMiddleware)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or _new_request_id()


@app.exception_handler(Exception)
async def _structured_error_handler(request: Request, exc: Exception):
    """未处理异常包成 {"error": {"code", "message", "request_id"}}；
    HTTPException 保持 FastAPI 默认格式。消息不透传原始异常细节。"""
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code,
                            content={"detail": exc.detail})
    request_id = _request_id(request)
    logger.exception("[%s] unhandled error: %s", request_id, exc)
    return JSONResponse(status_code=500, content={
        "error": {"code": "internal_error", "message": "服务器内部错误",
                  "request_id": request_id},
    }, headers={REQUEST_ID_HEADER: request_id})


class AskRequest(BaseModel):
    query: str
    # 可选多轮历史：不传（None）且给了 thread_id 时从会话恢复；
    # 传了（哪怕 []）就用传来的，[] 表示明确清空本轮上下文。
    history: list | None = None
    # 可选会话 id：传了就持久化到 checkpointer；不传为无状态问答。
    thread_id: str = ""
    # S2：是否要 SSE 进度事件（旧客户端不传，只收 token/done/error）。
    progress_events: bool = False
    # S2：幂等键（与 request_id 分离；也可走 Idempotency-Key 头）。
    idempotency_key: str = ""
    # S2：客户端已知的会话版本；与服务端不一致时明确 409，不静默覆盖。
    session_version: int | None = None


class AskResponse(BaseModel):
    answer: str
    verified: bool
    answer_status: str = "refused"
    citations: list = []
    actual_citations: list = []
    candidate_citations: list = []
    candidate_chunks: list = []
    trace: dict = {}
    error_code: str = ""


@app.get("/health")
async def health():
    """存活探针：只看进程活着。async 处理，慢问答占满执行器时
    事件循环不被阻塞，健康检查照常响应。"""
    return {"status": "ok"}


def _readiness_status() -> dict:
    from .rag import get_store_status

    return get_store_status()


@app.get("/ready")
def ready():
    """就绪探针：离线检查依赖与索引；不可用 503 + error_code。"""
    status = _readiness_status()
    if status.get("status") != "ok":
        return JSONResponse(status_code=503, content=status)
    return status


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    """查会话历史（当前版本）。没存过返回空 history，不 404；
    checkpointer 不可用也返回空，不让查询接口挂掉。返回形状与 B1
    一致：{"thread_id", "history"}。"""
    if not s2_async_enabled():
        cm = _get_checkpointer_cm()
        if cm is None:
            return {"thread_id": session_id, "history": []}
        try:
            with cm as checkpointer:
                graph = _build_graph(checkpointer)
                history = _restore_history(
                    graph, {"configurable": {"thread_id": session_id}})
        except Exception as e:
            print(f"[sessions] 查会话 {session_id} 失败：{e}")
            return {"thread_id": session_id, "history": []}
        return {"thread_id": session_id, "history": history}
    if _get_checkpointer_cm() is None:
        return {"thread_id": session_id, "history": []}
    history, _summary = execution.read_session(session_id)
    return {"thread_id": session_id, "history": history}


@app.post("/sessions/{session_id}/clear")
async def clear_session(session_id: str):
    """清空对话：会话版本 +1，取消该会话在途请求，旧结果不得写入
    新会话。返回新版本号，客户端后续请求带上它做冲突校验。"""
    version = await asyncio.get_running_loop().run_in_executor(
        None, execution.clear_session, session_id)
    return {"thread_id": session_id, "session_version": version,
            "history": []}


@app.post("/requests/{request_id}/cancel")
async def cancel_request(request_id: str):
    """前端停止按钮：按 request_id 取消在途请求。取消是协作式的——
    不再派发新调用，正在跑的同步推理占用原配额直到退出，迟到结果
    丢弃不写入。已完成/不存在返回 cancelled=false，可安全重复点。"""
    count = execution.cancel_request(request_id, reason="user_stop")
    return {"request_id": request_id, "cancelled": count > 0,
            "status": "cancelling" if count else "not_found_or_completed"}


def _progress_enabled(req: AskRequest, request: Request) -> bool:
    mode = s2_progress_mode()
    if mode == "on":
        return True
    if mode == "off":
        return False
    if req.progress_events:
        return True
    header = request.headers.get("x-progress-events", "")
    return header.strip().lower() in ("1", "true", "yes", "on")


def _error_code_for(exc) -> str:
    code = getattr(exc, "error_code", "") or "internal_error"
    return code if isinstance(code, str) and code else "internal_error"


def _public_error_message(exc, legacy_text=False) -> str:
    """给客户端的错误文本：不透传原始异常/Prompt/密钥。legacy_text
    只用于 B1 兼容流（旧客户端契约里 error 带原始信息）；进度事件
    模式一律脱敏。"""
    if isinstance(exc, harness.HarnessTimeout):
        return harness.error_message(exc)
    if isinstance(exc, harness.RunCancelled):
        return "请求已取消。"
    if isinstance(exc, harness.CallBudgetExceeded):
        return "本次问答调用预算已耗尽，请缩短问题后重试。"
    if legacy_text:
        return str(exc) or "问答失败，请稍后重试。"
    return "问答失败，请稍后重试。"


def _error_response(request_id, exc) -> AskResponse:
    code = _error_code_for(exc)
    return AskResponse(
        answer=_public_error_message(exc), verified=False,
        answer_status="error", citations=[], actual_citations=[],
        candidate_citations=[], candidate_chunks=[],
        trace={"request_id": request_id, "error_code": code},
        error_code=code)


def _admission_error_response(request_id, exc) -> JSONResponse:
    """429/409 在执行开始前明确返回，不进 SSE、不伪装成问答结果。"""
    if isinstance(exc, execution.OverloadedError):
        return JSONResponse(
            status_code=429,
            content={"error": {"code": "overloaded",
                               "message": str(exc),
                               "request_id": request_id,
                               "retry_after_seconds": exc.retry_after}},
            headers={"Retry-After": str(exc.retry_after)})
    return JSONResponse(
        status_code=409,
        content={"error": {"code": _error_code_for(exc),
                           "message": str(exc),
                           "request_id": request_id}})


def _submit(req: AskRequest, request: Request, request_id, progress):
    idempotency_key = (request.headers.get("idempotency-key")
                       or req.idempotency_key or "")
    return execution.submit(
        run, req.query, history=req.history,
        thread_id=req.thread_id or "", request_id=request_id,
        progress_enabled=progress, idempotency_key=idempotency_key,
        session_version=req.session_version,
        timeout_seconds=harness.RUN_TIMEOUT_SECONDS)


async def _is_disconnected(request) -> bool:
    try:
        return await request.is_disconnected()
    except Exception:
        return False


async def _wait_result(handle, request):
    """等执行结果，同时盯连接断开与总截止：任一触发就取消上下文
    （worker 在下一个检查点退出，迟到结果丢弃）并抛终态异常。"""
    ctx = handle.ctx
    while not handle.future.done():
        if await _is_disconnected(request):
            ctx.cancel("disconnect")
            raise harness.RunCancelled("连接已断开", reason="disconnect")
        if ctx.deadline is not None and time.monotonic() >= ctx.deadline:
            ctx.cancel("timeout")
            raise harness.HarnessTimeout(
                f"执行超时（超过 {ctx.timeout_seconds} 秒）", reason="timeout")
        await asyncio.sleep(0.01)
    return handle.future.result()


def _legacy_run(req: AskRequest, request_id, run_context=None):
    """B1 兼容路径：同步 run_with_timeout 直写 canonical 会话。"""
    return harness.run_with_timeout(
        run, harness.RUN_TIMEOUT_SECONDS,
        req.query, history=req.history, thread_id=req.thread_id or None,
        request_id=request_id, run_context=run_context)


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request):
    request_id = _request_id(request)
    logger.info("[%s] agent run start query=%s", request_id,
                (req.query or "")[:80])
    if not s2_async_enabled():
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                None, _legacy_run, req, request_id)
        except (harness.RunControlError, Exception) as e:
            print(f"[ask] request_id={request_id} 问答失败：{e}")
            return _error_response(request_id, e)
    else:
        try:
            handle = _submit(req, request, request_id,
                             _progress_enabled(req, request))
        except (execution.OverloadedError,
                execution.SessionConflictError) as e:
            return _admission_error_response(request_id, e)
        try:
            result = await _wait_result(handle, request)
        except execution.SessionConflictError as e:
            return _admission_error_response(request_id, e)
        except (harness.RunControlError, Exception) as e:
            print(f"[ask] request_id={request_id} 问答失败：{e}")
            return _error_response(request_id, e)
    logger.info("[%s] agent run done answer_status=%s", request_id,
                result.get("answer_status", "refused"))
    return AskResponse(
        answer=result["answer"], verified=result["verified"],
        answer_status=result.get("answer_status", "refused"),
        citations=result.get("citations", []),
        actual_citations=result.get("actual_citations",
                                    result.get("citations", [])),
        candidate_citations=result.get("candidate_citations", []),
        candidate_chunks=result.get("candidate_chunks", []),
        trace=result.get("trace", {"request_id": request_id}),
        error_code=result.get("error_code", ""))


def _split_stream_chunks(text: str, max_chars: int = 24) -> list:
    """把答案切成小块供 SSE 推送，拼回去与原文一模一样（无损）。"""
    if not text:
        return []
    boundaries = set(" 。！？；，、：\n,.!?;:")
    chunks, buf = [], ""
    for ch in text:
        buf += ch
        if len(buf) >= max_chars and ch in boundaries:
            chunks.append(buf)
            buf = ""
        elif len(buf) >= max_chars * 2:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _done_fields(result, request_id):
    return {
        "verified": result["verified"],
        "answer_status": result.get("answer_status", "refused"),
        "citations": result.get("citations", []),
        "actual_citations": result.get("actual_citations",
                                       result.get("citations", [])),
        "candidate_citations": result.get("candidate_citations", []),
        "candidate_chunks": result.get("candidate_chunks", []),
        "trace": result.get("trace", {"request_id": request_id}),
        "error_code": result.get("error_code", ""),
    }


async def _stream_events(handle, request):
    """SSE 事件流：先实时转发进度事件（核查完成前不发正文 token），
    执行完成后才逐块发已核查正文，最后恰好一个 done 或 error。
    无进度超过 heartbeat 间隔发 heartbeat 保活；断连/超时取消上下文，
    终态只记服务端（断连时不再尝试发送）。"""
    ctx = handle.ctx
    request_id = ctx.request_id
    last_event_at = time.monotonic()
    try:
        while True:
            drained = False
            while True:
                try:
                    event = handle.event_queue.get_nowait()
                except queue.Empty:
                    break
                drained = True
                last_event_at = time.monotonic()
                yield _sse(event)
            if handle.future.done() and handle.event_queue.empty():
                break
            if await _is_disconnected(request):
                ctx.cancel("disconnect")
                raise harness.RunCancelled("连接已断开",
                                           reason="disconnect")
            if (ctx.deadline is not None
                    and time.monotonic() >= ctx.deadline):
                ctx.cancel("timeout")
                raise harness.HarnessTimeout(
                    f"执行超时（超过 {ctx.timeout_seconds} 秒）",
                    reason="timeout")
            if (ctx.progress_enabled and not drained
                    and time.monotonic() - last_event_at
                    >= s2_heartbeat_seconds()):
                ctx.emit_progress("heartbeat", stage=ctx.stage)
                last_event_at = time.monotonic()
                continue
            await asyncio.sleep(0.01)
        result = handle.future.result()
    except (harness.RunControlError, Exception) as e:
        logger.exception("[%s] agent run error: %s", request_id, e)
        event = ctx.emit(
            "error",
            message=_public_error_message(
                e, legacy_text=not ctx.progress_enabled),
            error_code=_error_code_for(e))
        if event is not None and ctx.cancel_reason != "disconnect":
            yield _sse(event)
        return
    logger.info("[%s] agent run done answer_status=%s", request_id,
                result.get("answer_status", "refused"))
    for chunk in _split_stream_chunks(result["answer"]):
        event = ctx.emit("token", text=chunk)
        if event is not None:
            yield _sse(event)
    event = ctx.emit("done", **_done_fields(result, request_id))
    if event is not None:
        yield _sse(event)


async def _legacy_stream_events(req: AskRequest, request, request_id,
                                progress):
    """B1 兼容流：同步执行完再发 token/done；进度开启时补发执行期间
    收集的进度事件（不实时、无 heartbeat/取消）。"""
    ctx = harness.RunContext(request_id, progress_enabled=progress,
                             session_id=req.thread_id or "")
    if progress:
        event = ctx.emit_progress("started")
        if event is not None:
            yield _sse(event)
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            None, _legacy_run, req, request_id, ctx)
    except (harness.RunControlError, Exception) as e:
        logger.exception("[%s] agent run error: %s", request_id, e)
        for event in ctx.events:
            if event["type"] not in ("started", "done", "error"):
                yield _sse(event)
        event = ctx.emit(
            "error",
            message=_public_error_message(e, legacy_text=not progress),
            error_code=_error_code_for(e))
        if event is not None:
            yield _sse(event)
        return
    for event in ctx.events:
        if event["type"] not in ("started", "done", "error"):
            yield _sse(event)
    for chunk in _split_stream_chunks(result["answer"]):
        event = ctx.emit("token", text=chunk)
        if event is not None:
            yield _sse(event)
    event = ctx.emit("done", **_done_fields(result, request_id))
    if event is not None:
        yield _sse(event)


@app.post("/ask/stream")
async def ask_stream(req: AskRequest, request: Request):
    """流式问答（SSE）。事件契约：
      进度（opt-in）：started/planning/retrieving/tool_started/
        tool_finished/verifying/retrying/heartbeat，带 request_id、
        单调 seq、stage；工具事件只带工具名/状态/耗时。
      token：核查通过后才发的正文块，拼接无损。
      done / error：终态恰好一个。error 只带脱敏 message + error_code
        （B1 兼容模式除外，保留旧文本）。
    准入超限/版本冲突在流开始前以 429/409 JSON 返回。"""
    request_id = _request_id(request)
    progress = _progress_enabled(req, request)
    logger.info("[%s] agent run start query=%s", request_id,
                (req.query or "")[:80])
    if not s2_async_enabled():
        return StreamingResponse(
            _legacy_stream_events(req, request, request_id, progress),
            media_type="text/event-stream")
    try:
        handle = _submit(req, request, request_id, progress)
    except (execution.OverloadedError,
            execution.SessionConflictError) as e:
        return _admission_error_response(request_id, e)
    headers = {}
    if req.thread_id and handle.ctx.session_version is not None:
        headers["X-Session-Version"] = str(handle.ctx.session_version)
    return StreamingResponse(_stream_events(handle, request),
                             media_type="text/event-stream",
                             headers=headers)
