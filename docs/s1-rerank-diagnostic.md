# S1 图注核对、索引审计与重排诊断（E01–E04）

日期：2026-12-22。对应计划书第 7–8 页（S1.1 与“查清重排退步发生在哪里”）。
代码入口：`tests/test_captions.py`（30 篇口径）、`eval/rerank_diagnostic.py`
（诊断框架）、`tests/test_rerank_diagnostic.py`（框架单测，fake 候选只测逻辑）。

## 1. S1.1 图注/表注核对：计划数字全部实测对上

方法：用仓库实际代码对 `data/papers/` 30 篇 PDF 逐篇跑
`app.ingest.parse_pdf`（pypdf 逐页提文本）→ `_extract_captions` 数标签 →
`chunk_pages` 切分后数 `type=caption` 片段与总片段。标签与片段是两个口径：
一条长图注打包时拆成多片，所以片段数（284）大于标签数（209）。

| 口径 | 图注标签 | 表注标签 | 标签合计 | 图表片段 | 总片段 |
|---|---|---|---|---|---|
| 旧库 26 篇 | 147 | 28 | 175 | 236 | 4456 |
| 新增 4 篇 | 26 | 8 | 34 | 48 | 629 |
| 全库 30 篇 | 173 | 36 | 209 | 284 | 5085 |

与计划书数字（旧 147/28、新增 26/8、全库 173/36、切分后 284 图表片段）
逐项一致，无差异。全库总片段 5085 即索引预期 store count 的来源。

新增 4 篇逐篇：Verdi 2024 为 8 图注/1 表注，Dimitrova 2021 为 6/2，
Bayer 2022 为 12/5，Wolfers 2018 为 0/0（和旧库 Kia 2022 一样，
正文里没有以 Figure/Table 标签开头的图注行被提出来，不是解析失败；
Wolfers 全文 10 页、切出 97 个正文片段）。

逐篇明细（页数 / 图注 / 表注 / 图表片段 / 总片段）：

| 文件 | 页 | 图注 | 表注 | 图表片段 | 总片段 | |
|---|---|---|---|---|---|---|
| 2008-shaw-neurodevelopmental-trajectories-cerebral-cortex.pdf | 9 | 6 | 1 | 8 | 108 | |
| 2012-hedman-human-brain-changes-review-56-longitudinal-mri.pdf | 16 | 5 | 0 | 8 | 125 | |
| 2016-marquand-heterogeneity-normative-models.pdf | 10 | 7 | 0 | 9 | 115 | |
| 2017-coupe-unified-analysis-brain-maturation-aging.pdf | 18 | 8 | 0 | 8 | 156 | |
| 2018-fortin-harmonization-cortical-thickness.pdf | 28 | 1 | 3 | 7 | 166 | |
| 2018-wolfers-heterogeneous-phenotype-schizophrenia-bipolar.pdf | 10 | 0 | 0 | 0 | 97 | 新增4 |
| 2020-pomponio-harmonization-mri-datasets.pdf | 15 | 11 | 4 | 16 | 163 | |
| 2021-dimitrova-phenotyping-preterm-brain.pdf | 13 | 6 | 2 | 15 | 132 | 新增4 |
| 2021-romero-unified-analysis-cerebellum-maturation-aging.pdf | 17 | 7 | 2 | 10 | 159 | |
| 2022-bayer-site-variation-normative-models.pdf | 16 | 12 | 5 | 22 | 248 | 新增4 |
| 2022-bethlehem-brain-charts.pdf | 16 | 6 | 0 | 11 | 226 | |
| 2022-brouwer-genetic-variants-longitudinal-brain-structure.pdf | 23 | 5 | 1 | 8 | 300 | |
| 2022-kia-closing-lifecycle-normative-modeling.pdf | 29 | 0 | 0 | 0 | 205 | |
| 2022-poos-longitudinal-brain-atrophy-ftd.pdf | 11 | 1 | 0 | 1 | 114 | |
| 2022-rutherford-brain-growth-aging-precision.pdf | 25 | 6 | 1 | 9 | 124 | |
| 2022-rutherford-normative-modeling-framework-psychiatry.pdf | 44 | 4 | 1 | 6 | 235 | |
| 2023-dibiase-mapping-brain-charts.pdf | 7 | 4 | 0 | 5 | 95 | |
| 2023-fujita-brain-volume-aging.pdf | 13 | 8 | 0 | 8 | 97 | |
| 2023-segal-regional-circuit-network-heterogeneity.pdf | 35 | 6 | 2 | 11 | 340 | |
| 2024-gaiser-cortical-thickness-trajectories-children.pdf | 11 | 6 | 2 | 10 | 127 | |
| 2024-ge-centilebrain.pdf | 11 | 4 | 0 | 8 | 134 | |
| 2024-verdi-personalizing-progressive-changes-alzheimers.pdf | 15 | 8 | 1 | 11 | 152 | 新增4 |
| 2025-cirstian-white-matter-development-autism.pdf | 24 | 5 | 0 | 9 | 145 | |
| 2025-fraza-neurodegenerative-progression-parkinsons.pdf | 18 | 9 | 2 | 15 | 176 | |
| 2025-kafadar-conditional-longitudinal-brain-growth.pdf | 21 | 4 | 1 | 8 | 123 | |
| 2025-parker-generalizable-mri-normative-modelling.pdf | 21 | 13 | 0 | 17 | 234 | |
| 2025-rehak-buckova-normative-models-longitudinal-changes.pdf | 28 | 8 | 0 | 9 | 155 | |
| 2026-bayer-charting-velocity-brain-growth.pdf | 64 | 2 | 0 | 4 | 209 | |
| 2026-ho-unified-multi-cohort-harmonisation.pdf | 65 | 4 | 8 | 21 | 252 | |
| 2026-seidel-baseline-cortical-thickness.pdf | 17 | 7 | 0 | 10 | 173 | |

测试修正：`test_real_papers_caption_counts_unchanged`（旧 26 篇断言
147/28，现在跑必失败）改为 `test_real_papers_caption_counts_30_papers`，
分别断言旧 26 / 新增 4 / 全库 30 的标签数、284 图表片段、5085 总片段。
全 PDF 解析实测约 1.5–3 分钟（续做复跑 test_captions+test_rerank_diagnostic 共 23 passed / 90.8 秒，含 30 篇真实解析），测试带 /tmp 缓存：
key 是 PDF 内容 sha256 + `app/ingest.py` 内容 sha256，任一变化自动重解析，
缓存命中用的仍是同一 PDF + 同一代码的真实计数，不是跳过冒充通过。

## 2. 索引与模型审计：store 是空的，embedding 模型不存在（阻塞）

只读审计（主库复制到 /tmp/s1-audit/chroma-copy 后用 chromadb 查，主库未写；chroma.sqlite3 md5 前后均为 aa62264d4b91e2f7a7a34e4283a41656）：

- 主库 `~/workspace/med-evidence-agent/data/chroma/`：只有
  `chroma.sqlite3`（147456 字节），**没有任何 collection，
  store count 为空（预期 5085）**。这是 loud 阻塞：在这个库上跑任何
  评测/诊断，测的都是空库。
- 主库 `data/chunks_preview.json`：旧文件，只含 3 篇（Bethlehem/Ge/Seidel
  旧文件名）、566 片段，不能当现行索引证据。
- embedding 模型 `models/bge-m3`：**主库与 worktree 都不存在**，
  HF 缓存里也没有。没有它就建不了/查不了向量索引；按约束不下载模型，
  所以 /tmp 隔离重建索引这条路也走不通（重建需要 embedding）。
- 重排模型 `models/bge-reranker-base`（主库）：文件完整
  （config.json、model.safetensors 1112206140 字节、tokenizer 等齐全，
  safetensors 头可读、202 个张量），可离线加载打分（见第 4 节实测）。
- worktree 本身没有 `data/chroma`、没有 `models/`（git 未纳入，符合预期）。

结论：**完整 E01–E04（向量 15 + BM25 15）在当前环境不可实测**，
阻塞证据就是上面两条。诊断框架的 full 模式对此 loud 抛
`DiagnosticBlocked`，已实测验证（store count 不符直接停，不出数字）。

## 3. E01–E04 诊断框架（等条件定义）

`eval/rerank_diagnostic.py`，不改 app 核心行为，复用 `app.rag` 的
分词/RRF/组装与 `app.ingest` 的切分。固定量：

- 题目：开发题库非图表可回答题 Q01–Q23（完整适用子集；R 应拒答无锚点、
  F/FR 图表题不走文本路径，都不进）。锚点为预期来源（文件+页码），
  跨篇 Q18/Q19 含次来源（Pomponio p.2–3、Ho p.2，同 run_eval 口径）。
- 查询：中文原题固定；向量查询默认中文原题（= 生产不传 llm_call 的行为），
  英文缓存查询仓库里没有现成译文，`--vector-query-mode cache` 缺译文时
  loud 报错、不现编；BM25 token 用原题（多篇题用生产同款 content query），
  重排查询用中文原题（同生产 `_rerank`）。
- 两路各前 15、按 chunk ID 去重、RRF（k=60）融合前 15 为候选池；
  组装预算固定 12000 字（生产 `MAX_CONTEXT_CHARS`）。
- 只变排序（RRF vs bge-reranker-base）× 保留（5 vs 10）：
  E01=RRF/5，E02=RRF/10，E03=重排/5，E04=重排/10。
- 单篇题保存融合前 15 真实候选；多篇题每篇各取两路 15、篇内融合前 15，
  四组共用同一份按篇候选，RRF 排序为按篇内名次轮转交错、重排为全局打分。
  注意与生产 `_retrieve_per_paper` 的 per_paper_k 截断（保留 5 时每篇 2 条）
  不同：生产截断把保留数与候选池绑在一起，无法等条件比较；诊断固定候选池，
  生产 per_paper_k 在输出里另行记录。
- 逐题落盘：原文锚点、chunk ID、向量/BM25 名次、RRF 名次与分、
  重排输入（查询/片段字数、token 数、是否被模型 512 token 截断）与分数、
  最终入模片段、正文引用（无真实 LLM，标未验、不生成）。
- 归因：未召回 / 融合截掉 / 重排挤掉 / 预算截掉 / 回答漏用（需正文引用，
  本次未验）。人工加入正确证据有单独函数，结果标记
  manual_diagnostic_not_measured，不计实测（本次未做）。
- 输出每组关键比较（E03 vs E01、E04 vs E02、E02 vs E01、E04 vs E03）的
  救回/误伤/未变/净变化/受影响题 ID，锚点级与整题级（全部锚点在场）两口径。
- 模型加载/打分失败 loud 抛错，绝不退回 RRF 冒充重排；
  `--no-reranker` 时 E03/E04 标 blocked。

三种模式：`audit`（只读审计）、`bm25-only`（真实 PDF 切分 + 真实 BM25
候选 + 真实重排打分，向量缺失明确标记，不是完整 E01–E04）、
`full`（真实 store 副本 + embedding，完整 E01–E04，前置不满足 loud 停）。

## 4. BM25-only 离线实测（与向量缺失分开报告）

**这不是完整 E01–E04。** 向量一路缺失（第 2 节阻塞），候选池只有
真实 BM25 前 15（多篇题每篇各 15、池 30），重排为真实
bge-reranker-base 打分。只能看“BM25 候选池内重排救回/误伤”，
不能归因向量召回，也不能和完整 E01–E04 的数字混用。
逐题候选/名次/分数/截断/归因在 `/tmp/s1-audit/bm25-only.json`
（mode=`bm25_only_offline_not_full_E01_E04`，每题
`vector_unavailable=true`，正文引用标未验）。切分来自 30 篇真实 PDF：
5085 片段、284 图表片段，与预期一致（cache 未命中、现切）。

Q04 打分失败已修复并实测通过：根因是 `CrossEncoder` 不设
`max_length` 时不截断，长片段 token 数超模型上限 512 在位置编码处
IndexError。`load_reranker` 显式传 `max_length=512` 后全 23 题跑完
（exit 0）；回归测试 `test_load_reranker_sets_max_length_512_q04_regression`
锁定该参数，另加长/空文本与空池测试。注意生产 `app/rag.py::_rerank`
同样没设 max_length，靠 except 退回原顺序——即生产里长候选会让整批
重排静默失效；本次按范围未改 app，列为待修项（见第 5 节）。
本次 345 对重排输入里 14 对超 512 token 被截断（最长 1450，
Q18 Fortin 长片段占 9 对；Q10/Q20/Q21 也有），截断逐条记录在 JSON。

锚点在场（25 个锚点来源 / 23 题，页级口径）：

| 组 | 排序/保留 | 锚点在场 | 整题全锚点在场 |
|---|---|---|---|
| E01 | RRF(BM25 序)/5 | 10/25 | 9/23 |
| E02 | RRF(BM25 序)/10 | 16/25 | 15/23 |
| E03 | 重排/5 | 17/25 | 15/23 |
| E04 | 重排/10 | 18/25 | 16/23 |

关键比较（锚点级 / 整题级，救回/误伤/未变/净变化）：

| 比较 | 锚点级 | 整题级 | 受影响题 |
|---|---|---|---|
| E03 vs E01（保留 5 比排序） | 救 8 / 伤 1 / 未变 16 / 净 +7 | 救 7 / 伤 1 / 未变 15 / 净 +6 | 救 Q01 Q02 Q07 Q10 Q16 Q18 Q19 Q21（锚点级）；伤 Q11 |
| E04 vs E02（保留 10 比排序） | 救 3 / 伤 1 / 未变 21 / 净 +2 | 救 2 / 伤 1 / 未变 20 / 净 +1 | 救 Q17 Q18 Q19（锚点级）；伤 Q11 |
| E02 vs E01（RRF 比保留数） | 救 6 / 伤 0 / 未变 19 / 净 +6 | 救 6 / 伤 0 / 未变 17 / 净 +6 | 救 Q01 Q02 Q07 Q10 Q16 Q21 |
| E04 vs E03（重排比保留数） | 救 1 / 伤 0 / 未变 24 / 净 +1 | 救 1 / 伤 0 / 未变 22 / 净 +1 | 救 Q17 |

重点题（BM25-only 口径）：

- Q01：锚点片段 BM25 第 7，E01 融合截掉；重排分 0.714 排到第 2，
  E03 救回（E02 靠保留 10 也救回）。
- Q05：锚点页（Di Biase p.2）不在 BM25 前 15，四组全未召回——
  这是 BM25 单路召回问题，重排无从救；完整口径要等向量一路。
  池里只有同篇 p.6 一条（BM25 第 6）。
- Q11：唯一误伤。锚点片段 BM25 第 1，但重排分 3.7e-05、重排后
  第 13，E03/E04 都被挤掉（保留 10 也救不回）。该题池内分数整体
  贴近 0（最高 0.025），中文原题对英文片段打分区分度很低，
  与“残缺证据压过完整证据”的历史线索方向一致，但 BM25-only
  不能定论，须在完整索引上复现。
- 跨篇 Q18：Fortin 锚点 BM25 篇内第 14、交错后第 27，E01/E02
  融合截掉；重排分 0.588 救回，E03/E04 双锚点齐。Q19：Kia 锚点
  同样靠重排救回（0.090），但 Ho 次锚点（p.2）不在 BM25 前 15，
  四组整题都不完整。Q17：锚点 E01/E02 融合截掉、E03 重排挤掉、
  E04 才在场。Q23 四组都在场。
- Q04/Q06/Q08/Q09：中文原题无英文 token（`bm25_tokens=[]`），
  BM25 池为空、四组未召回。这是 BM25-only 的固有盲区（生产里
  向量一路 + LLM 英文查询补位），不计重排功过；Q04 此前打分失败
  与此无关（失败在长片段截断，见上）。

读法：在 BM25 池内、保留 5 时重排净救回明显（+7 锚点），保留 10
时增益缩小（+2），且误伤集中在 Q11 一题。完整 E01–E04（向量
15 + BM25 15）仍 BLOCKED：`--mode full` 实测 loud 停在
`DiagnosticBlocked: store count 不符 expected=5085 actual=None
collections=[]`（exit 1，不出数字）。

## 5. 未验项

- 完整 E01–E04：等 embedding 模型（bge-m3）与 5085 索引就位后用
  `--mode full` 跑；当前阻塞证据见第 2 节。
- 中文 vs 缓存英文查询对照：无缓存译文，未做。
- 正文与附标题章节、直接检索 vs tools.py local_search 对照：未做
  （local_search 只是包装 retrieve，差异在参数校验层，本次未单独对照）。
- 回答漏用归因：无真实 LLM，未验。
- Q05/Q11 历史退步（手动放入仍排 17/18、残缺证据压过完整证据）：
  需在 5085 向量索引上复现，本次 BM25-only 只能提供单路线索，不能定论
  （Q11 在 BM25-only 已复现误伤形态，见第 4 节）。
- 生产 `app/rag.py::_get_reranker` 未设 max_length=512：长候选会让
  整批重排 IndexError 后静默退回原顺序。诊断侧已修，app 侧待修
  （超出本次只改 4 个文件的范围，未动）。
