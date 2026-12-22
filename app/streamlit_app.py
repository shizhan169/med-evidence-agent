"""Streamlit 前端：进度事件、停止按钮、清空（会话版本）、错误区分。

解析/状态逻辑在 app/streamlit_client.py（纯逻辑可单测）；这里只做
Streamlit 渲染与 HTTP。读超时与后端总截止分开配置：后端总截止默认
300 秒，heartbeat 每 15 秒保活，前端读超时放宽到 330 秒，避免
后端还没到截止前端先断（计划书 S2.2 的 120s/300s 对齐项）。
停止按钮说明：Streamlit 脚本在流式读取期间阻塞，自定义停止按钮的
点击要等脚本重跑才处理；流式期间可用 Streamlit 自带 Stop 中断脚本，
连接断开后后端按 disconnect 取消。停止接口本身按 request_id 取消，
逻辑已单测，真浏览器点击验证待补（见 S2 报告）。
"""
import uuid

import httpx
import streamlit as st

from app.streamlit_client import (
    apply_event, build_ask_payload, cancel_path, clear_path,
    display_kind, new_state, parse_sse_line,
)

BACKEND = "http://localhost:8000"
READ_TIMEOUT = httpx.Timeout(330.0, connect=10.0)

st.set_page_config(page_title="MedEvidence Agent", layout="wide")
st.title("MedEvidence Agent — 带引用溯源的医学文献问答")
st.caption("每条结论带来源页码，没有依据就明确拒答。")

if "history" not in st.session_state:
    st.session_state.history = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "session_version" not in st.session_state:
    st.session_state.session_version = 0
if "generation" not in st.session_state:
    st.session_state.generation = 0
if "active_request_id" not in st.session_state:
    st.session_state.active_request_id = ""

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.text_input(
    "问一个医学文献问题",
    placeholder="例如：仑卡奈单抗对早期阿尔茨海默病 MMSE 的影响是什么？")
col_ask, col_stop, col_clear = st.columns([1, 1, 4])
ask_clicked = col_ask.button("提问")
stop_clicked = col_stop.button(
    "停止", disabled=not st.session_state.active_request_id)
clear_clicked = col_clear.button("清空对话")

if stop_clicked and st.session_state.active_request_id:
    try:
        httpx.post(BACKEND + cancel_path(st.session_state.active_request_id),
                   timeout=10)
        st.info("已请求停止，正在取消…")
    except Exception as e:
        st.error(f"停止请求失败：{e}")

if clear_clicked:
    # 服务端版本 +1 并取消在途请求；本地 generation +1 使旧事件失效，
    # 旧输出不覆盖新界面。后端不可达时退回换新 thread_id。
    st.session_state.generation += 1
    st.session_state.history = []
    st.session_state.active_request_id = ""
    try:
        resp = httpx.post(
            BACKEND + clear_path(st.session_state.thread_id), timeout=10)
        st.session_state.session_version = resp.json()["session_version"]
    except Exception:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.session_version = 0
    st.rerun()

if ask_clicked and query:
    generation = st.session_state.generation
    request_id = str(uuid.uuid4())
    idempotency_key = str(uuid.uuid4())
    state = new_state(generation, request_id)
    st.session_state.active_request_id = request_id
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.write(state.stage_label)
        try:
            with httpx.stream(
                "POST", BACKEND + "/ask/stream",
                json=build_ask_payload(
                    query, st.session_state.history,
                    st.session_state.thread_id,
                    st.session_state.session_version, idempotency_key),
                headers={"X-Request-ID": request_id},
                timeout=READ_TIMEOUT,
            ) as r:
                if r.status_code in (409, 429):
                    r.read()
                    detail = r.json().get("error", {})
                    state.status = "error"
                    state.error_code = detail.get("code", "")
                    state.error_message = detail.get(
                        "message", "请求被拒绝，请稍后重试。")
                else:
                    for line in r.iter_lines():
                        event = parse_sse_line(line)
                        if event is None:
                            continue
                        if not apply_event(state, event,
                                           generation=generation):
                            continue
                        if state.text:
                            placeholder.write(state.text)
                        elif state.status == "running":
                            placeholder.write(state.stage_label)
        except Exception as e:
            state.status = "error"
            state.error_code = "connection_error"
            state.error_message = (
                "后端未启动或连接中断，请先跑 "
                "uvicorn app.main:app --reload --port 8000。"
                f"错误：{e}")
        finally:
            st.session_state.active_request_id = ""
        kind = display_kind(state)
        if kind == "error":
            placeholder.write("")
            st.error(f"后端出错：{state.error_message}")
        elif kind == "cancelled":
            placeholder.write("")
            st.info("已停止本次问答。")
    # 只有本 generation 成功完成才写历史；清空后的旧结果不写入
    if (generation == st.session_state.generation
            and state.status == "done" and state.text):
        st.session_state.history.append({"role": "user", "content": query})
        st.session_state.history.append(
            {"role": "assistant", "content": state.text})
        if state.citations:
            st.subheader("引用")
            for c in state.citations:
                if c.get("pmid"):
                    st.write(f"- PubMed PMID:{c['pmid']}（{c.get('title', '')}，"
                             f"{c.get('journal', '')} {c.get('year', '')}）")
                else:
                    st.write(f"- {c.get('source')} p.{c.get('page')}")
        elif display_kind(state) == "no_evidence":
            st.info("本次无引用，说明文献库中暂无依据。")
