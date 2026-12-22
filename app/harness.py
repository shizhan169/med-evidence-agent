"""Harness（框架 v2 第三阶段 3.1 + 3.4）：request_id、超时、Token 预算、
统一日志、异常处理、工具调用参数校验。

只依赖标准库 + app.config，不 import agent / tools / rag，避免循环引用。
main.py / agent.py / tools.py 只做最小接线：生成 request_id、调
run_with_timeout、_call_llm 里记耗时和 Token、answerer 里按预算截断、
call_tool 里调参数校验。

设计要点：
- request_id + TokenBudget 用 ContextVar 跟着一次问答走：run() 里 set，
  _call_llm 里读，不用把参数一路传进每个节点。
- Token 估算是粗估（中文 1 字符 1 token、英文约 4 字符 1 token），
  够用来截断和告警，不够用来精确计费。
- 预算分两层：单条 prompt 上限（MAX_PROMPT_TOKENS，answerer 里丢片段
  截断）和单次问答累计上限（MAX_TOKENS_PER_RUN，超了记日志告警、
  降级继续，不直接掐断问答——中途掐断比超预算更糟）。
"""
import concurrent.futures
import logging
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .config import PAPERS_DIR

logger = logging.getLogger("medevidence.harness")

# 单条 prompt 的 Token 上限（默认 8000）：answerer 的 prompt 超了就丢
# 最末尾的片段再重建，至少留 1 条；还超就记日志、降级继续。
try:
    MAX_PROMPT_TOKENS = int(os.getenv("MAX_PROMPT_TOKENS", "8000"))
except ValueError:
    MAX_PROMPT_TOKENS = 8000

# 单次问答累计 Token 上限（默认 30000）：所有 LLM 调用（路由、规划、
# 执行器选工具、回答、核查、翻译、摘要）的 prompt + 回答都计入；
# 超了记日志告警，不掐断。
try:
    MAX_TOKENS_PER_RUN = int(os.getenv("MAX_TOKENS_PER_RUN", "30000"))
except ValueError:
    MAX_TOKENS_PER_RUN = 30000

# 单次问答整体超时（默认 300 秒）：评测里最慢的一题约 172 秒，
# 300 秒留有余量；LLM 单次调用超时默认 120 秒。
try:
    RUN_TIMEOUT_SECONDS = int(os.getenv("RUN_TIMEOUT_SECONDS", "300"))
except ValueError:
    RUN_TIMEOUT_SECONDS = 300
try:
    LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))
except ValueError:
    LLM_TIMEOUT_SECONDS = 120


class HarnessError(Exception):
    """Harness 层的异常基类。"""


class RunControlError(BaseException):
    """运行控制异常（取消/截止/预算）：继承 BaseException 是刻意的。

    各节点对 LLM/工具失败有大量 `except Exception` 降级分支（分类失败
    退回简单问答、回答失败给占位草稿等）。取消/超时/预算耗尽不是
    “某个调用失败”，不能被这些降级分支吞掉后继续派发新调用——和
    asyncio.CancelledError 同理，用 BaseException 穿透 except Exception，
    只在执行层（main/execution）被显式捕获并转成终态。
    """

    error_code = "run_control_error"

    def __init__(self, message="", reason=""):
        super().__init__(message or self.error_code)
        self.reason = reason or self.error_code


class HarnessTimeout(RunControlError):
    """执行超时（run_with_timeout / 截止时间检查点抛）。"""

    error_code = "timeout"


class RunCancelled(RunControlError):
    """用户停止 / 连接断开 / 会话清空导致的取消。"""

    error_code = "cancelled"


class CallBudgetExceeded(RunControlError):
    """单次问答调用预算耗尽，不再派发新调用。"""

    error_code = "budget_exceeded"


def new_request_id() -> str:
    """生成一次问答的 request_id：uuid 前 12 位十六进制，日志里够短、
    碰撞概率可忽略。"""
    return uuid.uuid4().hex[:12]


_current_request_id = None
_current_budget = None
_current_node = None
_current_run_context = None
try:
    from contextvars import ContextVar

    _current_request_id = ContextVar("medevidence_request_id", default=None)
    _current_budget = ContextVar("medevidence_token_budget", default=None)
    _current_node = ContextVar("medevidence_node", default=None)
    _current_run_context = ContextVar("medevidence_run_context", default=None)
except Exception:
    _current_request_id = None
    _current_budget = None
    _current_node = None
    _current_run_context = None


def set_request_context(request_id: str, budget=None, run_context=None):
    """把 request_id、TokenBudget 和统一运行上下文挂到当前上下文
    （run() 里调），返回 token，调用方在 finally 里还原。"""
    if _current_request_id is None:
        return None
    t1 = _current_request_id.set(request_id)
    t2 = _current_budget.set(budget)
    t3 = _current_run_context.set(run_context)
    return (t1, t2, t3)


def reset_request_context(token) -> None:
    if token is None or _current_request_id is None:
        return
    _current_request_id.reset(token[0])
    _current_budget.reset(token[1])
    if len(token) > 2:
        _current_run_context.reset(token[2])


def get_run_context():
    """当前问答的统一运行上下文（RunContext），没有时 None。"""
    return _current_run_context.get() if _current_run_context is not None else None


def get_request_id():
    return _current_request_id.get() if _current_request_id is not None else None


def get_token_budget():
    return _current_budget.get() if _current_budget is not None else None


@contextmanager
def request_context(request_id=None, budget=None):
    """with 写法：进上下文时 set，退出时还原；request_id 不给就新生成一个。"""
    token = set_request_context(request_id or new_request_id(), budget)
    try:
        yield get_request_id()
    finally:
        reset_request_context(token)


def get_node():
    """当前节点名（router / planner / executor / retriever / answerer / memory），
    调用方节点用 node() 上下文设定；没设定时返回 None。"""
    return _current_node.get() if _current_node is not None else None


@contextmanager
def node(name: str):
    """with 写法：把当前节点名设成 name，退出时还原。
    _call_llm 记日志时从这里读节点名——不用改 _call_llm 的签名，
    现有测试里的 1 参数 fake 照样能用。"""
    if _current_node is None:
        yield
        return
    token = _current_node.set(name)
    try:
        yield
    finally:
        _current_node.reset(token)


class Timer:
    """计时器：创建时开始，elapsed_ms() 读毫秒数；也可用作 with。"""

    def __init__(self):
        self._start = time.monotonic()

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._start) * 1000)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def log_event(request_id, node: str, message: str, elapsed_ms=None, tokens=None) -> None:
    """统一日志格式，一行一个事件：
    [harness] request_id=xxx node=answerer <消息> elapsed_ms=123 tokens=456
    elapsed_ms / tokens 没给就不写。走 print，和仓库现有 "[router] ..."、
    "[executor] ..." 的风格一致；logger 也记一份，方便以后接日志采集。"""
    parts = [f"[harness] request_id={request_id or '-'}", f"node={node}", str(message)]
    if elapsed_ms is not None:
        parts.append(f"elapsed_ms={elapsed_ms}")
    if tokens is not None:
        parts.append(f"tokens={tokens}")
    line = " ".join(parts)
    print(line)
    logger.info(line)


def run_with_timeout(fn, timeout_seconds, *args, **kwargs):
    """在超时内跑 fn，超了抛 HarnessTimeout。
    timeout_seconds <= 0 或 None 时不限时、直接跑。
    注意：超时只停等结果，不杀线程——真正的 HTTP 调用由 OpenAI 客户端
    自己的 timeout 兜底（_call_llm 里传 LLM_TIMEOUT_SECONDS）。"""
    if not timeout_seconds or timeout_seconds <= 0:
        return fn(*args, **kwargs)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(fn, *args, **kwargs)
        try:
            return fut.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError as e:
            raise HarnessTimeout(f"执行超时（超过 {timeout_seconds} 秒）") from e
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def estimate_tokens(text: str) -> int:
    """估算 token 数（预算用，不是精确计费）：
    中文字符按 1 token；其余字符每 4 个算 1 token（向上取整）。
    英文约 4 字符/token、中文约 1 字符/token，是业内常用的粗估法。"""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    rest = len(text) - cjk
    return cjk + (rest + 3) // 4


class TokenBudget:
    """单次问答的 Token 预算：max_tokens 上限，used 已用。
    consume 超了返回 False（不扣），调用方决定截断还是降级。"""

    def __init__(self, max_tokens: int = MAX_TOKENS_PER_RUN):
        self.max_tokens = max_tokens
        self.used = 0
        self._lock = threading.Lock()

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used)

    def fits(self, text: str) -> bool:
        return self.used + estimate_tokens(text) <= self.max_tokens

    def consume(self, text: str) -> bool:
        return self.consume_tokens(estimate_tokens(text))

    def consume_tokens(self, n: int) -> bool:
        with self._lock:
            if self.used + n > self.max_tokens:
                return False
            self.used += n
            return True



# ---- S2 统一运行上下文 ----
# 一次问答一份 RunContext：request_id、截止时间、调用预算、取消状态、
# 会话版本、幂等键、事件出口。普通 /ask 与 SSE 共用同一份执行结果，
# 区别只在事件出口（/ask 收集后丢弃进度，SSE 逐条推给客户端）。
# 取消是协作式的：只在可控边界（每次 LLM/工具派发前、每个图节点前后）
# 检查；正在跑的同步推理不强杀，占用原配额直到退出，迟到结果由执行层
# 丢弃、不追加历史。事件只带阶段/工具名/状态/耗时，永不带私有推理、
# 密钥、完整 Prompt 或原始异常（由 emit 的字段白名单保证，见 execution）。
_PROGRESS_TYPES = {
    "started", "planning", "retrieving", "tool_started", "tool_finished",
    "verifying", "retrying", "heartbeat",
}
_STAGE_BY_TYPE = {
    "started": "accepted", "planning": "planning", "retrieving": "retrieving",
    "tool_started": "tool", "tool_finished": "tool", "verifying": "verifying",
    "retrying": "verifying", "heartbeat": "heartbeat", "token": "answering",
    "done": "done", "error": "error",
}


class RunContext:
    """一次问答的统一运行上下文（线程安全：事件可从 worker 线程发出，
    取消可从 HTTP 线程触发）。"""

    def __init__(self, request_id, timeout_seconds=None, max_calls=None,
                 token_budget=None, session_id="", session_version=None,
                 idempotency_key="", progress_enabled=False, event_sink=None):
        self.request_id = request_id
        self.timeout_seconds = timeout_seconds
        self.started_at = time.monotonic()
        self.deadline = (self.started_at + timeout_seconds
                         if timeout_seconds and timeout_seconds > 0 else None)
        if max_calls is None:
            from .config import s2_max_calls_per_run
            max_calls = s2_max_calls_per_run()
        self.max_calls = max_calls
        self.token_budget = token_budget
        self.session_id = session_id or ""
        self.session_version = session_version
        self.idempotency_key = idempotency_key or ""
        self.progress_enabled = bool(progress_enabled)
        self._event_sink = event_sink
        self._cancel_event = threading.Event()
        self.cancel_reason = ""
        self._lock = threading.Lock()
        self._seq = 0
        self._call_count = 0
        self._calls_by_kind = {}
        self._stage = "accepted"
        self._last_progress_type = ""
        self._terminal_type = ""
        self.events = []  # 无 sink 时收集（/ask 与测试用）

    # -- 取消 / 截止 --
    def cancel(self, reason="cancelled") -> bool:
        """请求取消；只有第一次生效（原因以第一次为准），返回是否首次。"""
        with self._lock:
            if self._cancel_event.is_set():
                return False
            self.cancel_reason = reason
            self._cancel_event.set()
            return True

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def remaining_seconds(self):
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def checkpoint(self, where=""):
        """可控边界检查：已取消抛 RunCancelled，过了截止抛 HarnessTimeout。
        每次调用/重试派发前、每个图节点前后都调这里。"""
        if self._cancel_event.is_set():
            raise RunCancelled(f"请求已取消（{self.cancel_reason}）",
                               reason=self.cancel_reason)
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.cancel("timeout")
            raise HarnessTimeout(
                f"执行超时（超过 {self.timeout_seconds} 秒）", reason="timeout")

    # -- 调用预算：派发前预留，一次派发只扣一次 --
    def reserve_call(self, kind="call") -> int:
        """派发一次 LLM/工具调用前预留预算。先查取消/截止（不扣），
        再扣一次；超预算抛 CallBudgetExceeded 且不扣。重试是新派发，
        重新走这里——总截止不变、预算不重复扣同一派发。"""
        self.checkpoint(where=f"reserve:{kind}")
        with self._lock:
            if self._call_count >= self.max_calls:
                raise CallBudgetExceeded(
                    f"调用预算耗尽（上限 {self.max_calls} 次）", reason="budget")
            self._call_count += 1
            self._calls_by_kind[kind] = self._calls_by_kind.get(kind, 0) + 1
            return self._call_count

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._call_count

    @property
    def calls_by_kind(self) -> dict:
        with self._lock:
            return dict(self._calls_by_kind)

    # -- 事件：单调序号 + 阶段 + 终态唯一 --
    @property
    def stage(self) -> str:
        return self._stage

    @property
    def terminal_type(self) -> str:
        return self._terminal_type

    def emit(self, event_type, stage=None, **fields):
        """发一条事件。进度事件在 progress_enabled=False 时抑制
        （B1 兼容：旧客户端只收 token/done/error）；token/done/error
        永远发。done/error 终态只发一次，后续终态直接丢弃返回 None。
        字段由调用方按白名单给，这里再剔除明显敏感的键名兜底。"""
        if event_type in _PROGRESS_TYPES and not self.progress_enabled:
            return None
        with self._lock:
            if event_type in ("done", "error"):
                if self._terminal_type:
                    return None
                self._terminal_type = event_type
            self._seq += 1
            seq = self._seq
            self._stage = stage or _STAGE_BY_TYPE.get(event_type, self._stage)
            if event_type in _PROGRESS_TYPES:
                self._last_progress_type = event_type
            event = {"type": event_type, "request_id": self.request_id,
                     "seq": seq, "stage": self._stage}
            for key, value in fields.items():
                if key.lower() in ("prompt", "api_key", "apikey", "secret",
                                   "token_key", "authorization", "reasoning",
                                   "exception", "traceback"):
                    continue
                event[key] = value
        if self._event_sink is not None:
            self._event_sink(event)
        else:
            self.events.append(event)
        return event

    def emit_progress(self, event_type, **fields):
        """发进度事件；与上一条进度同类型时去重（如 router/planner
        都报 planning 只发一次），tool 事件带工具名不去重。"""
        if event_type not in ("tool_started", "tool_finished", "heartbeat"):
            with self._lock:
                if self._last_progress_type == event_type:
                    return None
        return self.emit(event_type, **fields)


def checkpoint(where=""):
    """当前上下文的取消/截止检查点；无上下文时无操作（旧直调路径）。"""
    ctx = get_run_context()
    if ctx is not None:
        ctx.checkpoint(where=where)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """把文本截到 max_tokens 以内：保留开头，末尾加截断标记。
    回答员 prompt 的截断不走这个（走丢片段重建）；这个给超长用户输入等场景用。"""
    marker = "\n...[已截断]"
    if estimate_tokens(text) <= max_tokens:
        return text
    budget = max(0, max_tokens - estimate_tokens(marker))
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + marker


def error_message(exc: Exception) -> str:
    """给 API 层的友好错误文本：超时单独说明，其余只说失败、不泄露堆栈。"""
    if isinstance(exc, HarnessTimeout):
        return f"问答超时（超过 {RUN_TIMEOUT_SECONDS} 秒），请缩短问题或稍后重试。"
    return "问答失败，请稍后重试。"


# ---- 工具调用参数校验（3.4 注入防护的第二道关） ----
# call_tool 已有白名单 + 类型检查；这里再加值域检查，防 LLM 生成的
# 参数把问答带偏：top_k 过大拖慢检索、query 过长撑爆 prompt、
# image_path 越出数据目录读任意文件、paper 里带路径分隔符。
# 返回 None 表示通过，否则返回错误文本（调用方按失败分支走，不抛异常）。
_PARAM_LIMITS = {
    "local_search": {"query": ("str", 2000), "top_k": ("int", 1, 50)},
    "pubmed_search": {"query": ("str", 2000), "top_k": ("int", 1, 50)},
    "chart_locate": {"paper": ("str", 200), "figure_no": ("numstr", 4)},
    "chart_read": {
        "paper": ("str", 200),
        "figure_no": ("numstr", 4),
        "question": ("str", 2000),
        "image_path": ("image_path", None),
    },
}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _default_image_roots():
    return [PAPERS_DIR, "./data"]


def _validate_image_path(value, allowed_dirs=None):
    """image_path 只能是项目目录内的图片文件：
    空字符串表示没传（走 paper+figure_no 分支），放过；
    否则后缀必须是图片、解析后的路径必须落在项目目录（cwd）或
    allowed_dirs 内，防绝对路径和 "../" 越出项目目录读任意文件。
    注意：不存在的文件不拦——_chart_read 自己会返回 available=False。"""
    if not value:
        return None
    if not isinstance(value, str):
        return "参数 image_path 应为字符串"
    p = Path(value)
    if p.suffix.lower() not in _IMAGE_EXTS:
        return "参数 image_path 只接受图片文件"
    roots = [Path.cwd()]
    roots += [Path(r) for r in (allowed_dirs if allowed_dirs is not None else _default_image_roots())]
    try:
        resolved = p.resolve()
    except Exception:
        return f"参数 image_path 无法解析：{value}"
    for root in roots:
        try:
            if resolved.is_relative_to(root.resolve()):
                return None
        except Exception:
            continue
    return "参数 image_path 必须在项目目录内"


def validate_tool_params(name: str, params: dict, allowed_dirs=None):
    """校验一次工具调用的参数值（call_tool 里调）。
    不在 _PARAM_LIMITS 里的工具名返回错误；不在表里的参数不管
    （白名单由 call_tool 拦）。"""
    if name not in _PARAM_LIMITS:
        return f"未知工具：{name}"
    for pname, value in (params or {}).items():
        rule = _PARAM_LIMITS[name].get(pname)
        if rule is None:
            continue
        kind = rule[0]
        if kind == "str":
            if not isinstance(value, str):
                return f"参数 {pname} 应为字符串"
            if len(value) > rule[1]:
                return f"参数 {pname} 长度超过 {rule[1]} 字符"
        elif kind == "int":
            if (not isinstance(value, int)) or isinstance(value, bool):
                return f"参数 {pname} 应为整数"
            if not (rule[1] <= value <= rule[2]):
                return f"参数 {pname} 应为 {rule[1]}~{rule[2]} 的整数"
        elif kind == "numstr":
            s = str(value)
            if s == "":
                continue  # 空表示没传（走默认分支），不拦
            m = re.search(r"\d+", s)
            if not m or len(m.group(0)) > rule[1]:
                return f"参数 {pname} 应包含 {rule[1]} 位以内的数字"
        elif kind == "image_path":
            err = _validate_image_path(value, allowed_dirs)
            if err:
                return err
    paper = (params or {}).get("paper")
    if isinstance(paper, str) and ("/" in paper or "\\" in paper or ".." in paper):
        return "参数 paper 不能包含路径分隔符"
    return None
