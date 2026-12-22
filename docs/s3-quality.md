# S3 质量层（离线实施）

开关（环境变量）：

- `MEDEV_S3_QUALITY=true`：开启 S3.4 数字/图号核查与响应证据池。
  默认关——真实 LLM 回答的误拒率未测（S1 B0/B1 额度阻塞），
  开启前须真实对照。关（或不设置）即 S2 行为。
- `MEDEV_S3_RETRIEVAL=prod|rrf10|rerank10|pool30|quota|adjacent`：
  检索策略。默认见 `app/rag.py:S3_DEFAULT_RETRIEVAL_MODE`，
  由 S3 离线对照（36 道文本开发题、71 必要事实、store count=5085）
  决定；`prod` 为 S2 行为回退。

模块 `app/s3_quality.py`：证据契约（evidence_id/文档版本/片段 ID/
页码/原句位置/图号裁剪/PMID/来源类型/子任务）、工具执行记录
（成功无证据不算完成）、事实核查、查询约束守卫（翻译不删图号/
作者/数值/否定词）、Planner 校验（无环/参数/预算）与有界并行
执行（5 子任务/8 工具/失败重试 1/重答 2，共享计数，成功项复用）。

离线对照脚本：`eval/s3_offline_retrieval.py`（真实本地向量+BM25+
本地重排，零云端 token；store count 不符 loud 退出）。
