"""Streamlit 前端的纯逻辑：SSE 解析、事件状态机、清空/停止守卫。

不 import streamlit/httpx，可离线单元测试（T26 离线版）。真浏览器
点击验证不在离线范围，见 S2 报告待补项。

状态机要点：
- 每轮提问一个 generation + request_id；清空对话 generation+1，
  旧请求的迟到事件（generation 或 request_id 不匹配）一律忽略，
  旧输出不覆盖新界面。
- seq 单调：重复/乱序事件忽略；done/error 终态只接受第一个。
- error 与“无文献依据”严格区分：error 是系统故障（display_kind=
  "error"），done+refused+无引用才是无依据（"no_evidence"）。
"""
import json
from dataclasses import dataclass, field

STAGE_LABELS = {
    "accepted": "已受理，排队中…",
    "planning": "正在理解问题、规划检索…",
    "retrieving": "正在检索文献…",
    "tool": "正在调用工具…",
    "verifying": "正在核查引用…",
    "answering": "正在输出已核查答案…",
    "heartbeat": "仍在处理中…",
    "done": "完成",
    "error": "出错",
}

PROGRESS_TYPES = {"started", "planning", "retrieving", "tool_started",
                  "tool_finished", "verifying", "retrying", "heartbeat"}


@dataclass
class StreamState:
    generation: int = 0
    request_id: str = ""
    status: str = "idle"  # idle/running/done/error/cancelled
    stage: str = ""
    stage_label: str = ""
    text: str = ""
    citations: list = field(default_factory=list)
    verified: bool = False
    answer_status: str = ""
    error_message: str = ""
    error_code: str = ""
    last_seq: int = 0
    tool_status: dict = field(default_factory=dict)
    heartbeat_count: int = 0
    retry_count: int = 0


def new_state(generation: int, request_id: str) -> StreamState:
    return StreamState(generation=generation, request_id=request_id,
                       status="running", stage="accepted",
                       stage_label=STAGE_LABELS["accepted"])


def cleared_state(state: StreamState) -> StreamState:
    """清空对话后的新状态：generation+1 使旧事件全部失效。"""
    return StreamState(generation=state.generation + 1)


def parse_sse_line(line: str):
    """解析一行 SSE；非 data 行/空行/坏 JSON 返回 None（不崩前端）。"""
    if not line or not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload:
        return None
    try:
        event = json.loads(payload)
    except (ValueError, TypeError):
        return None
    return event if isinstance(event, dict) and event.get("type") else None


def apply_event(state: StreamState, event: dict, generation=None) -> bool:
    """把一条事件应用到状态；返回是否接受。守卫：generation 不匹配、
    request_id 不匹配、seq 不单调、终态后事件，全部忽略。"""
    if generation is not None and generation != state.generation:
        return False
    event_rid = event.get("request_id") or ""
    if state.request_id and event_rid and event_rid != state.request_id:
        return False
    seq = event.get("seq")
    if isinstance(seq, int):
        if seq <= state.last_seq:
            return False
        state.last_seq = seq
    if state.status in ("done", "error", "cancelled"):
        return False
    etype = event.get("type")
    stage = event.get("stage") or ""
    if etype in PROGRESS_TYPES:
        state.status = "running"
        if etype == "heartbeat":
            state.heartbeat_count += 1
            # heartbeat 的 stage 是当前阶段，不覆盖阶段文案
            if stage and stage != "heartbeat":
                state.stage = stage
                state.stage_label = STAGE_LABELS.get(stage, state.stage_label)
        elif etype == "retrying":
            state.retry_count += 1
            state.stage = "verifying"
            state.stage_label = "核查未通过，正在重试…"
        elif etype in ("tool_started", "tool_finished"):
            tool = event.get("tool") or ""
            if tool:
                state.tool_status[tool] = event.get("status") or ""
            state.stage = "tool"
            state.stage_label = (f"正在调用工具 {tool}…"
                                 if etype == "tool_started"
                                 else STAGE_LABELS["retrieving"])
        else:
            state.stage = stage or etype
            state.stage_label = STAGE_LABELS.get(
                state.stage, STAGE_LABELS.get(etype, "处理中…"))
        return True
    if etype == "token":
        state.status = "running"
        state.stage = "answering"
        state.stage_label = STAGE_LABELS["answering"]
        state.text += event.get("text") or ""
        return True
    if etype == "done":
        state.status = "done"
        state.stage = "done"
        state.stage_label = STAGE_LABELS["done"]
        state.verified = bool(event.get("verified"))
        state.answer_status = event.get("answer_status") or ""
        state.citations = event.get("citations") or []
        state.error_message = ""
        state.error_code = event.get("error_code") or ""
        return True
    if etype == "error":
        code = event.get("error_code") or "internal_error"
        state.status = "cancelled" if code == "cancelled" else "error"
        state.stage = "error"
        state.stage_label = STAGE_LABELS["error"]
        state.error_message = event.get("message") or "问答失败，请稍后重试。"
        state.error_code = code
        return True
    return False


def display_kind(state: StreamState) -> str:
    """界面呈现分类：error 不冒充无文献，cancelled 单独提示。"""
    if state.status == "error":
        return "error"
    if state.status == "cancelled":
        return "cancelled"
    if state.status == "done":
        if state.citations:
            return "answered"
        if state.answer_status == "refused":
            return "no_evidence"
        return "answered_no_citations"
    return "running" if state.status == "running" else "idle"


def build_ask_payload(query, history, thread_id, session_version,
                      idempotency_key):
    """提问载荷：带进度事件开关、会话版本与幂等键（与 request_id
    分离，request_id 走 X-Request-ID 头，停止按钮按它取消）。"""
    return {"query": query, "history": history, "thread_id": thread_id,
            "progress_events": True, "session_version": session_version,
            "idempotency_key": idempotency_key}


def cancel_path(request_id: str) -> str:
    return f"/requests/{request_id}/cancel"


def clear_path(thread_id: str) -> str:
    return f"/sessions/{thread_id}/clear"
