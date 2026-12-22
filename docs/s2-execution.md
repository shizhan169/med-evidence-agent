# S2 执行与取消 / 事件契约（离线实施）

状态：离线（mock）实施完成，S1 仍 BLOCKED（B0/B1 对照未完成），
本文不宣称 S1 PASS 或 S2 完整通过。真实模型冒烟、46 题对照、
真浏览器验证为待补项。

## 执行模型

- `/ask` 与 `/ask/stream` 共用 `app/execution.py` 的有界执行器与
  同一份 `RunContext`（`app/harness.py`：request_id、截止时间、
  调用预算、取消状态、会话版本、幂等键、事件出口），一份执行
  结果两种呈现。
- 准入：同时执行上限 `MEDEV_MAX_CONCURRENT`（默认 4）+ 排队上限
  `MEDEV_MAX_QUEUE`（默认 8）；超限在执行前返回 429 +
  `Retry-After`。名额在 worker 真正退出时释放，取消/超时后正在跑
  的同步推理占用原配额直到退出。`/health` 为 async 处理，慢请求
  并发时仍响应。
- 取消是协作式的：每次 LLM/工具派发前、每个图节点前后检查取消与
  剩余预算（`reserve_call`/`checkpoint`）；不强杀同步推理，迟到
  结果丢弃、不追加历史。入口：`POST /requests/{request_id}/cancel`
  （前端停止）、SSE/HTTP 连接断开、整体超时
  （`RUN_TIMEOUT_SECONDS`，默认 300，重试不刷新总截止）。
- 回退收窄：图/checkpointer 仅在执行前初始化失败且尚未派发任何
  调用时走替代路径；已调用模型/工具后失败直接上抛，不全图重跑。
- 调用预算 `MEDEV_MAX_CALLS_PER_RUN`（默认 64）：派发前预留，
  一次派发只扣一次；取消/超预算以 `RunControlError`
  （BaseException）穿透各节点的降级 `except Exception`。

## 会话与幂等

- 同会话串行，不同会话并行不串写。
- 每轮先写 staging 线程，成功且未取消、版本未变才提升到 canonical
  命名空间；取消/超时/清空后 staging 丢弃。
- `POST /sessions/{session_id}/clear`：版本 +1（持久化在
  checkpointer meta 线程，重启不回退）、取消在途请求、旧结果不得
  写入新会话。请求带 `session_version` 与服务端不一致返回 409。
- 幂等键与 request_id 分离（`idempotency_key` 字段或
  `Idempotency-Key` 头）：同键同载荷返回同一份结果不重复写入；
  同键异载荷 409；失败不缓存可重试。
- history 语义不变：省略+thread 恢复，`[]` 清空本轮上下文，
  无 thread 无持久化，每次只追加一轮。

## SSE 事件契约

进度事件 opt-in：请求 `progress_events=true`（Streamlit 默认带）、
`X-Progress-Events: 1` 头，或 `MEDEV_S2_PROGRESS=true` 全开；
`MEDEV_S2_PROGRESS=false` 强制关。旧客户端只收 token/done/error。

事件：`started/planning/retrieving/tool_started/tool_finished/
verifying/retrying/heartbeat/token/done/error`，均带
`request_id`、单调 `seq`、`stage`。工具事件只带工具名/状态/耗时；
不输出私有推理、密钥、完整 Prompt、原始异常（进度模式 error 只带
脱敏 message + error_code；B1 兼容模式保留旧 error 文本）。
正文 token 只在核查完成后发送；成功恰好一次 done，失败恰好一次
error；heartbeat 间隔 `MEDEV_SSE_HEARTBEAT_SECONDS`（默认 15）。
前端读超时 330 秒与后端总截止 300 秒分开配置。

## 回退开关

`MEDEV_S2_ASYNC=false` + `MEDEV_S2_PROGRESS=false` 走 B1 兼容路径
（同步 `run_with_timeout` 直写会话，无准入/取消/串行/幂等）；
T21/T23/T26 离线版已在该模式复测。

## 验证

- `tests/test_s2_offline.py`：T21–T26 mock/离线版。
- `eval/s2_offline_load.py`：mock 延迟负载测量（5 并发 100 请求
  首进度事件分布、1/5/10/20/50 分档计数），数字为 mock 通路
  测量，不是真实模型吞吐量。
