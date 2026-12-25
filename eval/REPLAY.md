# 快速检查与离线回放

在独立工作目录的仓库根目录运行。日常改动先跑冒烟，只回放改过的环节。锁定候选后再做一次完整配对，开发题和冻结题都不用于挑参数。

## 统一评分 unified/1.0.1

常规评测、自动对比、回放和离线重算都使用 `eval.scoring.score_record` 和 `summarize_scores`。先在同一提交下按同一完整题库分别重算各版，核对 `metrics.scorer_version`、题数和事实总数。只含 ID 和题干的文件缺少评分依据。旧结果中的分数、历史别名和候选引文不能补作答题证据。

```bash
python -m eval.run_eval --recalculate "$REC" --questions "$BANK" --output-json "$NEW_REPORT"
```

- 主指标 `fact_coverage` 为 `facts_pass / facts_total`。通过、失败、待核三者之和等于全部标注事实数。错误、缺答和未决保留在分母。多轮追问单列。
- `citation_pair_recall` 只统计有标注的事实中，正文引用覆盖至少一个完整证据组的比例。指定页命中与答对分开统计。其他页有同样原句时保留在诊断里。
- 每个事实需在绑定正确引文的单句或同组连续分句中找到内容。逐个核对数值、单位、方向和显式组别。容差默认绝对值，显式百分比才按比例算。用 `reason` 和 `claim_span` 定位依据，范围是原文字符下标，左闭右开。未引用、错页和证据不足不能自动通过。规则只检查可观察条件，不能证明任意语义等价或排除所有额外错误。
- 整题另检查终态、路由、工具及子任务。报告同时列全套和可答题通过数。已验证状态与正文拒答冲突时保留原状态，单列 `status_conflicts`，不自动记作编造或拒答成功。冒烟额外检查仍独立于评分。
- 旧版分数只作历史参照。外部脚本也应从同一入口读取 `scores` 和 `metrics`，避免混用其他评分实现。重算输出请选择新的私有文件路径。

## 日常冒烟

```bash
python -m eval.replay
python -m eval.replay --id smoke-05 --output eval/.replay/check.json
```

[10 道独立合成题](datasets/smoke.jsonl)包括单篇 4、跨篇 2、图表 2、拒答 2。默认使用固定候选片段、读图记录和草稿，运行实际的上下文裁剪、核查、引用提取和评分。另用已有的逐句数字检查发现跨篇数值错配，仅用于冒烟。全程不需要密钥、索引或模型。预期 `smoke_passed=10` 且退出码为 0。它只能检出回归，不能估计检索、生成或读图准确率。

## 按改动选择回放

`BANK` 为配套完整题库路径，`REC` 为逐题 JSONL（每行含 `id` 和 `result`）或评测 JSON（含 `records`）。可用 `--id` 筛选回放题目。以下命令都不调用生成模型。

```bash
python -m eval.run_eval --recalculate "$REC" --questions "$BANK"
python -m eval.replay context --records "$REC" --questions "$BANK"
python -m eval.replay retrieve --records "$REC" --questions "$BANK" --store "$STORE_COPY"
python -m eval.replay verify --records "$REC" --questions "$BANK"
```

- 改评分时直接重算原答案。改裁剪用 `context`，固定原始候选片段。
- 改检索用 `retrieve`，按原调用顺序复用本地查询、实际向量查询和子任务标记。指定独立的 Chroma 索引副本和本地 `EMBED_MODEL` 目录。旧记录缺少翻译时可显式加 `--raw-query` 近似检查，不能当作同查询对照。
- 对照 `original_evidence` 和 `evidence` 中的原句召回、送入提示词及被裁掉的数量。只统计成功回放的同一批题。新检索结果不沿用旧答案打分。
- 改引用核查用 `verify`，只检查最后一份原始草稿及对应证据。缺草稿或不支持的记录标为 `unavailable`，需要重答标为 `retry`，都返回非零退出码。历史回放的 `failed` 表示执行失败或未决，答题正确数单看 `fully_correct`。

## 需要真实模型时

```bash
python -m eval.replay answer --live --id smoke-05
python -m eval.run_eval --questions "$BANK" --capture-replay
```

这两条会消耗模型额度。`answer --live` 固定证据，每题至多调用一次回答节点，不重跑检索或自动重答。加上 `--records` 和 `--questions` 可使用历史送模片段。图表仍使用已有读图记录。

下次计划内的串行评测才需要 `--capture-replay`。它在原有轨迹中追加 `trace.replay`，保存检索查询、草稿及送模下标。自定义串行脚本可用 `from eval.replay import record_run as run`。采集仅限独立进程，不与服务或并发任务共用。采集结果默认写入 Git 已忽略的 `eval/.replay/`，回放仅在指定 `--output` 时新建明细文件。不要提交真实题目、文献片段或模型输出。
