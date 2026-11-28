# 工程问题记录

MedEvidence Agent 从 0 到 1 过程中遇到的真实工程问题。每个问题按「开始的效果 → 遇到的问题 → 原因 → 怎么改的 → 提效」记录，面试时可直接讲。

---

## 1. numpy 2.x 与 chromadb 0.5.0 版本冲突（2026-11-24）

- **开始的效果**：按 requirements 装完依赖，跑 ingest 直接报错，Chroma 向量库起不来，一步都走不下去。
- **遇到的问题**：`import chromadb` 报错，提示 numpy 不兼容。
- **原因**：chromadb 0.5.0 不支持 numpy 2.x，而环境里默认装的是 numpy 2.4.6。
- **怎么改的**：把 numpy 钉死在 `<2`（降回 1.x），写进 requirements。
- **提效**：从完全跑不起来 → 入库和检索全部正常。教训：新库的大版本升级要先看下游依赖的兼容范围，不能默认最新版能用。

## 2. HuggingFace 镜像连不上，embedding 模型下不下来（2026-11-24）

- **开始的效果**：ingest 跑到加载 embedding 模型那一步卡住报错，bge-small-zh-v1.5 下载失败。
- **遇到的问题**：Python 的 huggingface_hub 连不上 hf-mirror.com；但同台机器上 `curl.exe` 能正常访问该镜像，huggingface.co 域名解析直接失败。
- **原因**：用户本地网络 / VPN 对 Python 的 HTTPS 请求有限制（curl 能通、Python 不通，说明不是镜像本身挂了，是请求链路的问题）。
- **怎么改的**：改用 ModelScope 把模型下载到本地 `./models/bge-small-zh-v1.5`，`.env` 里 `EMBED_MODEL` 指向本地路径，不再联网下载。
- **提效**：从模型加载失败 → 本地加载成功，ingest 顺利跑通。教训：关键模型放本地，不依赖每次运行时的网络；PowerShell 里 `curl` 是 Invoke-WebRequest 的别名，测连通性要用 `curl.exe`。

## 3. pypdf 提不出纯图表页文字，片段数对不上（2026-11-24）

- **开始的效果**：早期用 pdftotext 做切分测试，5 篇论文 836 个片段；实际 ingest 入库只有 509 个片段，差了 327 个。
- **遇到的问题**：两边数字对不上，一度以为是 ingest 漏了内容。
- **原因**：不是漏了，是口径不同。测试用 pdftotext，ingest 用 pypdf；pypdf 对纯图表页提不出文字，那些页被跳过（ingest 里还跳过 <50 字的过短片段）。
- **怎么改的**：没改代码，做了口径对齐：对外（简历、汇报）统一用 ingest 的实际入库数 509，不用测试数 836。
- **提效**：不是性能问题，是避免了简历写错数字。教训：同一个指标，测试工具和生产工具不同，结果就不能直接混用。

## 4. 引用列表重复（2026-11-24，commit 16bb393）

- **开始的效果**：第一次带引用问答跑通后，引用列表里同一篇论文同一页出现多次，又长又乱。
- **遇到的问题**：多个检索片段来自同一篇论文的同一页，引用是按片段逐条列的。
- **原因**：引用去重缺失。
- **怎么改的**：加 `_dedupe_citations`，按 (source, page) 去重后再输出引用列表。
- **提效**：引用列表变干净，一篇论文一页只出现一次，演示时看着专业。

## 5. Chroma telemetry 报错、pypdf ARC4 警告（2026-11-24）

- **开始的效果**：每次运行 ingest / 问答，终端刷一堆报错和警告，看着像出问题了。
- **遇到的问题**：Chroma 报 `Failed to send telemetry event ... capture() takes 1 positional argument but 3 were given`；pypdf 报 ARC4 弃用警告。
- **原因**：Chroma 0.5.0 的 telemetry 回调签名不匹配；cryptography 库弃用了 ARC4 算法。都是库内部问题，不影响功能。
- **怎么改的**：确认是无害噪音后没修，只在文档里记下来；升级 Chroma 到 0.6+ 或换 FAISS 留到第 2 周评估，不阻塞 MVP。
- **提效**：0（功能本来就没受影响），但省了折腾升级的时间。教训：先分清“报错”和“警告”，不是所有红字都要修。

## 6. 文献下载被机器人验证 / 403 拦截（2026-11-24）

- **开始的效果**：30 篇目标文献，后台只下到 17 篇，13 篇下不下来。
- **遇到的问题**：PMC 全文下载被 proof-of-work 机器人验证拦截（11 篇），Wiley / Elsevier / JAMA / Neurology / J Neurosci 出版社站直接返回 403（9 篇），medRxiv 返回 403（1 篇）。
- **原因**：出版社的反爬策略，没登录任何账号、没付费的情况下拿不到全文。
- **怎么改的**：用户用学校权限补了 9 篇，库到 26 篇；剩下 4 篇（Wolfers 2018、Bayer 2022、Subramaniapillai 2026、Macleod 2025 仅摘要）暂缓，26 篇已够用。
- **提效**：17 篇 → 26 篇，片段 509 → 3195（6 倍多）。教训：外部资源拿不到时，先用手头能拿到的跑通全链路，别卡在“凑满数字”上。

## 7. 评测：检索召回不足，可回答题大面积答不出（2026-11-25，已修复，待重跑验证）

- **开始的效果**：20 题评测，终端显示“已答 12、拒答 8”，引用准确率 9.1%（1/11），应拒答答对 4/5，编造 1 次。
- **遇到的问题**：看 eval/results.json 后发现，12 道“已答”里有 6 道其实是“拒答 + 解释”（Q01、Q04、Q05、Q08、Q09、Q10），模型实质上没答出来；真正答出来的只有 5 道（Q02、Q15 完整，Q03、Q11、Q14 部分）。根本原因在检索，不在回答：10/15 道可回答题，预期来源的片段根本没进 top-5 检索结果。例如 Q01 要的是 Bethlehem p.1（摘要，含 123,984 次扫描、101,457 人），检索返回的却是 Ge p.3、Coupé p.1 等别的片段；Q07 要 Fujita p.1/p.4，返回的是 Seidel、Kia、Bethlehem、Hedman 的片段。模型没拿到依据就老实拒答了（这是对的），但系统因此答不出本该答出的题。
- **原因**：问题是中文，文献是英文，embedding 模型是中文小模型 bge-small-zh-v1.5，跨语言向量检索弱；top_k=5 在 3195 个片段、26 篇文献里太小，关键片段排不进前 5。
- **怎么改的**（commit 9602354）：
  1. 混合检索：向量检索 top_k 从 5 提到 10，再加关键词兜底——从问题里抽英文词和数字 token（论文名、术语、年份、数字，如 Bethlehem、MFPR、CentileBrain、123,984），按 token 命中数给全库片段打分，补 5 个向量漏掉的片段。关键词与语言无关，正好补上跨语言检索的短板。
  2. Prompt 加第 4 条规则：每个引用单独写一个括号，不许用分号合并（Q06、Q12 曾因合并引用被核查器拒答）。
  3. 核查器正则改成能解析合并引用的形式（匹配所有“X.pdf p.N”，“来源：”前缀不计入文件名），双保险。
- **提效（第一轮修复后）**：第二轮评测（2026-11-25 08:34）终端显示已答 8、拒答 12，引用准确率 14.3%（1/7）——但看 results.json 发现实质答出的还是 5 道（Q02、Q03、Q11、Q14、Q15），Q01、Q08、R03 是带分号 / 冒号的拒答变体，又被误算成已答；R03 的“编造”仍是误判（实质是拒答）。也就是说第一轮修复基本没起效。
- **第二轮发现的新 bug（我自己的）**：关键词兜底等于没跑。代码是向量先拿满 10 个，再追加 5 个关键词片段，最后 `[:top_k]` 把关键词的全截掉了。对照两轮检索记录能证实：Q05 第二轮多出的 5 个片段全是向量第 6–10 名，没有一个是关键词补进来的。
- **第二轮修复**（commit ee90c81）：
  1. 向量和关键词各占一半名额（各 5 个），关键词的片段一定能进最终结果；
  2. 关键词打分加文件名加权（论文名就在文件名里，加权后该论文的片段排前面，避免同分被入库顺序挤掉）；
  3. embedding 模型换成多语言 bge-m3（1024 维），中文问题查英文文献从语义上解决——第一轮“先用关键词验证”的策略已证明不够，数字说了话才换；
  4. 评测拒答判定去掉句号要求，匹配“根据现有文献无法回答”前缀，分号 / 冒号变体不再误判。
- **提效**：待重跑评测后填（需先下载 bge-m3、删 data/chroma、重新入库）。本地单元测试已验证：关键词片段能进结果，Bethlehem p.1 靠文件名加权排在关键词首位；三种拒答变体都能正确判定。
- **扩展性质疑与再改（2026-11-25 08:39）**：用户指出关键词补丁太针对性——库扩到 100/1000 篇、或给别人用原始文件名时就没用了。是对的，三处硬伤：① 每次查询全库取一遍再打分，3195 个片段还行，12 万个片段就慢了；② 文件名加权依赖我方“年份-作者-标题”的命名，别人用原始文件名（如 1-s2.0-...main.pdf）就失效；③ 通用 token（brain、2022、mri）一多就同分，靠入库顺序决胜负。已改成标准 BM25（commit 58a9d37）：词频 + 逆文档频率加权，索引只建一次并缓存、库变了才重建，1000 篇也能用；文件名 token 也放进索引，但机制本身不依赖命名格式，原始文件名只是匹配不上、不会出错；rank-bm25 没装时退回 token 计数兜底。本地单元测试：Q01 的关键词第一名是 Bethlehem p.1，Q12 的关键词第一名是 Ge p.1（MFPR 那页）。
- **提效（第三轮评测，2026-11-25 09:15，BM25 + bge-m3 重跑，26 篇 / 3195 片段）**：20 题，终端显示已答 11、拒答 9；可回答题答出 11/15（第一轮 5/15，第二轮 5/15）；引用准确率 100%（11/11，第一轮 9.1%，第二轮 14.3%）；应拒答答对 5/5，编造 0 次。逐题核对 eval/results.json：完全答对 8 道（Q01、Q03、Q07、Q10、Q12、Q13、Q14、Q15）；部分答对 3 道（Q02 缺 95% 置信区间和峰后下降、Q04 只给了“显著低估”的定性结论、没给 44%/37%/35%/26% 四个数字、Q08 没给出全脑体积的 0.4%/年、给了皮层和海马的数）；仍答不出的 4 道里，Q05（要 Di Biase p.2）和 Q11（要 Ge p.1）是检索漏召回，Q06（Di Biase p.3 已召回）和 Q09（Fujita p.8 已召回）是数字在图里、pypdf 提不出文字。结论：检索问题基本解决，下一瓶颈是图表解析（第 2 周计划里的图表图注解析）。Q11、R02、R05 的“核查通过：False”是核查器设计：裸拒答没有引用可核查，verified 恒为 False，不是答案错了，评测的“编造 0 次”和“应拒答 5/5”不受影响。

## 8. 评测：R04“编造 1 次”是评测脚本的误判（2026-11-25，已修复）

- **开始的效果**：R04（阿尔茨海默病患者海马体积年萎缩率）被算成 1 次编造。
- **遇到的问题**：看 eval/results.json 发现，R04 的回答实际是“根据现有文献无法回答。提供的片段未包含阿尔茨海默病患者海马体积年萎缩率的数据；……”——实质是拒答，只是后面多了一句解释。
- **原因**：评测脚本用整句相等判拒答（`answer == "根据现有文献无法回答。"`），带解释的拒答被误判成“已回答”，编造次数虚高。同一个 bug 也让“已答 12”虚高（6 道实质拒答被算成已答）。
- **怎么改的**：拒答判定改成开头匹配（`startswith`）。改完后编造次数应为 0。
- **提效**：指标从“编造 1 次”修正为 0 次；“已答”从 12 修正为实质答出的 5 道。教训：评测脚本的判定规则本身也要验证，指标异常时先核对评测逻辑，再怀疑系统。
- **第三轮验证（2026-11-25）**：R04 这次是带解释的拒答，编造 0 次，误判已彻底消除。另发现一处同类显示问题：Q11、R02、R05 的“核查通过：False”也是核查器设计——裸拒答（`draft == REFUSAL`）或答案里没有任何引用时，核查器直接返回 verified=False，因为没有引用可核查。评测脚本的“编造 0 次”和“应拒答 5/5”不受影响，但终端显示容易误读。暂未改代码，记下来以后修。

## 9. 评测：Q04/Q06/Q08/Q09 答不出，数字以为在图里、其实在正文（2026-11-25）

- **开始的效果**：第三轮评测（2026-11-25）答出 11/15，引用准确率 100%；剩下 4 道里 Q05、Q11 是检索漏召回，Q06、Q09 的目标片段已经召回、但模型说数字不在片段里，Q04、Q08 只答对一半。当时以为数字只在图里、pypdf 提不出来，下一瓶颈是图表解析。
- **遇到的问题**：调查发现不是这么回事。用 pypdf、PyMuPDF（fitz）、pdfplumber 三个工具分别提 Fujita 2023 p.8 和 Di Biase 2023 p.3、p.2 的文字：Q06 要的 18%/7%/4%/2% 和 Q04 要的 44%/37%/35%/26% 三个工具都能提到；Q09 要的脑室 1.8% 在 Fujita p.4、p.5 的正文里就有（"an overall annual increase in ventricle volume of 1.8%"），Q08 要的全脑 0.4% 也在 p.4 正文（"an annual decrease of –0.4% in whole-brain volume"）。只有 Fujita p.8 图里的 1.8% 是画出来的中位线位置、从来没印成文字——OCR 也提不出来，不是 OCR 能解决的问题。
- **原因**：真正的毛病在切分，不在提文字。原来是固定 800 字网格切：① 经常把一句话从中间切断（"pre- dictions" 这种半个词）；② 结论句和数字句被切到两个片段里，检索只拿到结论片段、看不到数字。Q06 的数字句和结论句明明在同一个 800 字窗里（@1400），但检索返回的却是只有结论、没有数字的 @700 片段；Q09 的 p.4 数字句根本没进前 10。图注里也没有这些数字（Fujita p.8 的图注只是图题），所以“图注单独成片段”也帮不上忙；换 fitz 提文字也没有多提回目标数字。
- **怎么改的**：`app/ingest.py` 改成按句子切分：先把行尾连字符断词接回去、换行换成空格，再按句号分句（缩写 Fig./e.g./i.e. 不切），句子是最小单位、不拆句子，打包到 800 字；超长句子才按词切；相邻片段按整句重叠约 300 字（重叠 0/100/200/300 都实测过，300 时 BM25 前 5 命中 6/11、和旧切分持平，200 时掉到 4/11）。没换解析器（pypdf 保留），没加新依赖，没做 OCR；新增 `eval/check_retrieval.py` 做检索级验证（不需要 LLM/Chroma/embedding 模型）。
- **提效**：检索级验证（`eval/check_retrieval.py`，退出码 0）：4 道目标题的数字和上下文现在都在同一个片段里，Q04/Q06/Q08/Q09 同框片段从各 1 个变成各 2 个；15 道题的预期答案探针一个没丢；BM25 前 5 命中 6/11，和旧切分持平（旧 6/11）；干净开头片段从 25% 提到 94%，行尾连字符断词残留从 2100 处清到 0 处；片段总数 3195 → 4220。向量检索的实际提分要等用户本地重跑 `python eval/run_eval.py` 看数字。

## 10. 多轮对话：追问“那白质呢？”接不上上文（2026-11-25）

- **开始的效果**：单轮问答能跑，但追问接不上上文。先问“总皮层灰质体积（GMV）在几岁达到峰值？”再问“那白质呢？”，系统只看“那白质呢”几个字检索，答不对。
- **遇到的问题**：两个断点：① 检索只看当前问题，追问里的“那”“白质”没有指向，检索不到白质体积的片段；② 回答员的 prompt 里没有历史，模型不知道“白质”是接着上文的“总白质体积（WMV）”说的。
- **原因**：LangGraph 的 State 里只有 query/chunks/draft/final/verified，没有对话历史；FastAPI 的 POST /ask 只收 query；Streamlit 问完就丢，没有把历史传回去。
- **怎么改的**：① `app/agent.py`：State 加 `history`（最近 6 轮，一轮一问一答）和 `retrieval_query`；`_normalize_history` 清洗历史（只要 user/assistant、去空、留最近 6 轮、总字数超 4000 就从最早一轮开始丢）；`_build_retrieval_query`：问题里有指代词（那/它/这个/那个/呢）且有历史时，把上一轮用户问题拼在前面再检索，普通问题原样返回；`run(query, history=None)`，不传 history 就是原来的单轮行为。② `app/rag.py`：`build_prompt` 加 `history` 参数，历史只用来理解指代，并加规则“引用只能来自本次提供的文献片段，不要引用历史里的页码”（历史里的引用可能不在本次检索结果里，核查员会判错）。③ `app/main.py`：`POST /ask` 接受可选的 `history` 字段。④ `app/streamlit_app.py`：历史存 `st.session_state`，每轮问答后追加，带“清空对话”按钮。⑤ 新增 `tests/test_multiturn.py`（8 个测试，不需要 LLM/Chroma/联网）。
- **提效**：测试 8/8 通过：历史截断（10 轮→留 6 轮）、脏数据清洗、字数上限、追问改写（“那白质呢？”拼上上文）、单轮行为不变、prompt 含历史、假 LLM + 假检索端到端（追问答对、核查通过）；FastAPI 实测：带 history 和不带 history 的 POST /ask 都返回 200，向后兼容。真的多轮问答效果（追问答对率）要等用户本地跑完整评测/手动试。

## 11. 入库崩了：DuplicateIDError，4220 个片段一个都没写进去，评测 0/20（2026-11-25，已修复）

- **开始的效果**：按句子切分 + 多轮对话改完后，用户本地重跑评测，20 道题全拒答，引用准确率 0.0%（0/0），只用了 27.9 秒。
- **遇到的问题**：看 results.json，20 道题的引用列表全是空的——检索一个片段都没返回，LLM 一次都没调。用户重跑入库才看到真正的报错：`chromadb.errors.DuplicateIDError: Expected IDs to be unique, found 85 duplicated IDs`，入库在 `collection.upsert` 那一步直接崩了，4220 个片段一个都没写进去，库是空的。
- **原因**：入库 ID 是 `{论文名}-{页码}-{chunk_start}`，而按句子切分有个新情况：相邻片段会重叠——上一个片段如果只有一个句子（比如一页的第一个句子特别长、700 字，自己占了一个片段），下一个片段会从同一句开头，两个片段的 `chunk_start` 完全相同，ID 就撞了。旧的网格切分是按固定步长 700 推进，`chunk_start` 永远是 0、700、1400……不会撞；新切分一换就撞了 85 个。更糟的是 `add_chunks` 是一次性 upsert 4220 个，校验失败就整批作废，一个都不写；而且 `retrieve()` 在库为空时静默返回空列表、不报错，评测看着“一切正常”，只是全拒答。
- **怎么改的**：① `app/rag.py` 加 `_chunk_ids`：ID 改成 `{论文名}-{页码}-{chunk_start}-{页内序号}`，同一页里第几个片段就标几，同一个 `chunk_start` 也不会撞；同一份数据重复入库时 ID 不变，upsert 仍能按 ID 去重覆盖。② `add_chunks` 改成分批 upsert（每批 500 个），一批出问题不会把整库拖下水。③ 新增 `tests/test_ingest_ids.py`：合成用例复现单句片段的 `chunk_start` 重复，断言 ID 唯一；真实文献全量检查（26 篇 4220 个片段）断言 ID 唯一。
- **提效**：本地复现确认 85 个重复 ID（和用户报错的数字一致），修完后测试 10/10 通过（新测试 2 个 + 多轮测试 8 个），真实文献 4220 个片段 ID 全唯一。用户本地重跑入库 + 评测后填数字。教训：入库 ID 必须保证唯一，不能拿“位置”当 ID——位置会重复；批量写入要分批，别让一次校验失败清空整库；检索返回空时要能看出来，别静默拒答。补救：新增 `tests/test_ingest_roundtrip.py` 入库烟雾测试（假 embedding + 临时 Chroma，切分 → 入库 → 查库全流程），以后改切分、改 ID、改入库逻辑都要先过这个测试，不再等到用户跑评测才发现库是空的。

## 12. 第四轮评测：12/15，按句子切分净 +1，但 Q01 退步、瓶颈变成检索排名（2026-11-25）

- **开始的效果**：第三轮 11/15、引用准确率 100%；按句子切分后重跑，4220 个片段。
- **遇到的问题**：终端显示已答 12、拒答 8，引用准确率 100%（12/12），应拒答 5/5，编造 0 次。逐题核对 results.json：完全答对 10 道（Q03、Q05、Q06、Q07、Q08、Q10、Q12、Q13、Q14、Q15），部分答对 2 道（Q02 缺 95% CI 和峰后下降，Q04 缺 44%/37%/35%/26% 四个数），没答出 3 道（Q01、Q09、Q11）。
- **原因**：进步和退步都是检索排名问题，不是库里没内容。Q05、Q06 新答出，Q08 从部分变全对——切分起作用了。但 Q01 从全对变成拒答：要的 Bethlehem p.1 数字片段 BM25 排第 7 名，差 2 名没进前 5（同篇论文的片段共享文件名 token“bethlehem/2022”，分数挤在一起 6.0–6.7，靠正文 token 分胜负）。Q09 是纯中文问题，BM25 一个英文 token 都抽不出来，全靠 5 个向量名额，Fujita p.4 的 1.8% 片段没排进来。Q11 更隐蔽：Ge p.1 召回了，但召回的是同一页的方法段落（不含数字），含 37,407/87 的摘要片段没进来——页级“引用命中”会高估检索，块级才是真相。Q04 同理：p.2 召回了，但有数字的那块没进来。
- **怎么改的**：还没改。下一步按主流做法上 Contextual Retrieval：先做零成本便宜版（片段前面加论文标题 + 章节名再入库），不够再考虑 LLM 生成上下文；纯中文问题另可加查询翻译/扩展。
- **提效**：12/15（第三轮 11/15），完全答对 8 → 10 道，引用准确率守住 100%，应拒答 5/5，编造 0。教训：切分改完要逐题核对，别只看总数——总数 +1 的背后是一道退步、两道新答出；评测指标要到块级才可信。

## 13. Contextual Retrieval 便宜版：给片段贴上下文再入库（2026-11-25）

- **开始的效果**：第四轮 12/15，引用准确率 100%，应拒答 5/5，编造 0；没答出的 Q01/Q09/Q11 全是检索排名问题。
- **遇到的问题**：BM25 探针确认 Q01 要的片段排第 7 名（差 2 名没进前 5）；Q09 纯中文问题 BM25 一个 token 都抽不出来；Q11 召回的是 Ge p.1 同页的方法段落，有 37,407 的摘要片段没进来。根因是片段丢了上下文：检索分不清同篇论文的不同部分，也没法把中文问题和英文片段对上。还发现一个细节：Ge 的数字在 PDF 里写的是 "37 407"（空格不是逗号），探针字符串要写对才查得到。
- **原因**：Anthropic 的 Contextual Retrieval 就是治这个的——入库前给每个片段加一段上下文再算 embedding。完整版是 LLM 给每块写一段话，4220 次调用又贵又慢；便宜版是不调 LLM，只贴现成的结构信息（论文标题 + 页码 + 章节）。
- **怎么改的**：① `app/ingest.py`：`chunk_pages` 给每个片段加 context 字段 "【文献：标题｜第 N 页｜章节】"；章节按页首附近（前 1500 字内）第一个标题启发式识别，没有就沿用上一页，第 1 页默认"标题与摘要"——这个口径是查出来的：Ge p.1 的引言标题在 2500 字后，用"页内最后一个标题"会把整页标成方法，用"页首附近第一个标题"才标对。② `app/rag.py`：`add_chunks` 把 context+正文一起入库算 embedding；`retrieve()` 和关键词检索都剥掉上下文行，回答员只看原文，引用不变。③ 新增 `tests/test_context.py`（6 个测试：标题识别、页首口径、上下文与正文分离、剥离回路、入库查库回路）。
- **提效**：本地 17/17 测试通过；BM25 探针 Q01 目标片段从第 7 名升到第 6 名（仍差 1 名没进前 5，BM25 这头基本到顶了）；向量那头的提升要等用户本地跑评测看数字。教训：章节标签是检索提示，不是精确标注——单页单标签在跨章节页面上一定有错，够用就行，别为标签完美再返工。

## 14. 图注入库 + 重排：图注入库、cross-encoder 重排（2026-11-25）

- **开始的效果**：第四轮 12/15，引用准确率 100%，应拒答 5/5，编造 0；瓶颈是检索排名：Q01 目标片段 BM25 第 6 名、差 1 名没进前 5；图注/表注还没入库，问图的问题（比如 Fujita 图 3 讲什么）没法答。
- **遇到的问题**：① 图注数对不上：方案稿说 26 篇 154 条图注、30 条表注，实际按最终规则提到 147 条图注、28 条表注——方案口径较松，把正文引用句也算了进去，以实测 147/28 为准；只有 Kia 2022 一条图注都没有。② 图注入库有副作用：图注片段短、BM25 占优，Q01 目标片段 BM25 从第 6 名掉到第 11 名（BM25 前 10 里 5 条是图注），Q14 预期页掉出 BM25 前 5，BM25 前 5 从 6/11 掉到 5/11。试过把 context 行从 BM25 语料里剥掉，没用（第 11 → 第 12 名）——毛病在图注短，不在 context 重复。③ 池子不够大：方案说“拿 10 个片段重排”，但 Q01 目标在 BM25 第 11 名，池子不到 11、重排根本见不到它。④ VM 装 torch 装了四次才成：清华源装 torch+sentence-transformers+modelscope，因 PyTorch 索引对 sentence-transformers 超时失败；拆步装也超时；只用清华源装，nvidia-cufft 在 217.1/218.3MB 处哈希对不上失败；改成 --no-deps 装 torch 跳过 CUDA 包，结果 torch 2.15 导入时预加载 libcublasLt 找不到（libtorch_cpu 链了 CUDA 库），只好让 pip 把 nvidia 依赖包全装回来；装完 sentence-transformers 6.3.0 又把 numpy 升到 2.5.5，chromadb 0.5.0 用的 `np.float_` 在 numpy 2.0 被删了，5 个碰 Chroma 的测试全报错。
- **原因**：图注是图的意思、不是正文，pypdf 提得出文字却没人入库，问图只能靠猜；BM25 只看词频、看不懂“这个问题要的是摘要页的数字”，排不准；cross-encoder 是让模型同时看问题和片段全文再打分，比只看各自向量的 bi-encoder 准，但只能对几十个候选片段用，不能对全库用——所以要先拿一个够大的候选池，再重排。环境那摊事的根因是装包没带项目 requirements 的版本约束：pip 会把 numpy 这类基础包升到最新，把别的库搞崩。
- **怎么改的**：① A 图注入库：`app/ingest.py` 加 `_extract_captions`——标签行 `Fig./Figure/Table + 数字`；编号后直接跟动词（shows/showed/presents/illustrates/demonstrates/depicts/summarizes/compares/plots/displays/reports/describes/lists/gives/provides）的正文引用句不要；只有编号的残行不要；图注跨行最多再接 3 行、总共不超 600 字，续行必须像句子（够长、字母占多数、有 4 字母以上词，图里坐标轴残行如 “40100Age group, y60” 过不了）；长图注 >800 字按句子打包，标签 “Figure 9.” 只留第一片；`chunk_pages` 每页末尾提图注/表注，图注片段带 `type=caption` 和 context；正文 ≥50 字、图注 ≥20 字才留。`app/rag.py` 的 `add_chunks` 的 metas 多标 `type`；引用格式不变，还是 `[来源：论文名 p.X]`。② B 重排：`app/config.py` 加 `RERANKER_MODEL`（默认 `./models/bge-reranker-base`），`.env.example` 加 ModelScope 下载命令；`app/rag.py` 加 `_get_reranker`（懒加载，模型不存在/没装 sentence-transformers/加载失败返回 None，调用方退回旧行为）和 `_rerank`（cross-encoder 打分取前 5，打分失败用原顺序返回）；`retrieve()` 有模型时候选池放宽到向量 15 + BM25 15（共 30 个），重排后取 5 个，无模型时保持向量 5 + BM25 5。③ 池子从方案的 10 改到 15+15=30 是实测逼出来的：Q01 目标 BM25 第 11 名，池子不到 11 就见不到它；先放 10+10=20，又放 15+15=30。④ 测试：新增 `tests/test_captions.py`（5 个：真图注保留/引用句过滤、跨行与坐标轴噪音、chunk_pages 含图注片段、长图注打包标签在第一片、图注入库回路）和 `tests/test_rerank.py`（5 个：假 CrossEncoder 把 TARGET 提顶、少于 top_k 全返回、空与无模型原样返回、有模型时 retrieve 返回 5 个且 TARGET 在首位、无模型时返回 10 个旧行为）。⑤ 模型：bge-reranker-base 从 ModelScope 下（config.json、model.safetensors 1.1GB、sentencepiece、tokenizer 等 7 个文件），放 `./models/bge-reranker-base`（models/ 在 .gitignore 里，不进仓库）。⑥ 环境修复：numpy 钉回 1.26.4、sentence-transformers 降到项目 pin 的 3.0.0、scipy 1.13.1、scikit-learn 1.5.2。
- **提效**：全量 27/27 测试通过；`eval/check_retrieval.py` 退出码 0（4 道目标题同框、无探针丢失；干净开头 94%、连字符断词 0）。图注：26 篇 147 图注 + 28 表注 = 184 条新片段，总片段 4220 → 4404；Fujita p.8 两条图注（Figure 3 山脊图、Figure 4）干净可提。Q01 探针（真模型 bge-reranker-base，BM25 前 30 候选池代理真实的向量 15+BM25 15）：BM25 第 11 名 → 重排后第 4 名（30 个候选，40.4 秒），进前 5；生产路径 `_rerank` 前 5 里有目标片段；sentence-transformers 3.0.0 和 6.3.0 复测结果一致（40.4 秒 vs 40.9 秒）。Fujita 图 3 探针：图注片段重排后第 4 名（共 11 个候选），进前 5——但分数很低（0.002，最高才 0.184），重排模型对中文问图的问题信心不足，最终能不能答出来要等用户本地跑完整评测/实际提问。代价：CPU 上 30 个候选打分约 40 秒，20 题评测会多花约 13 分钟；BM25 前 5 从 6/11 掉到 5/11（Q14 掉出，图注挤占）——重排是补这个的，但最终数字要等用户本地跑评测。注意：VM 上没有 bge-m3，探针用 BM25 前 30 代理真实混合池，目标片段的重排分数本身不变、竞争对手数量相当；真实向量那一半的效果要等用户本地跑评测。教训：重排只能给池子里的片段提名次，不能把池子外的捞进来——池子大小要按实测排名定，不能按方案拍脑袋定；装包要带项目 requirements 的版本约束，不然 pip 升 numpy 会把 chromadb 搞崩。

## 15. 评测加图表题：8 道图注/表格题，分开计分（2026-11-25）

- **开始的效果**：第六轮 12/15、引用准确率 91.7%；评测 20 道题里没有一道真正考读图——Q08/Q09 的数字在正文 p.4 里就有；第二步的验收题（Fujita 图 3 讲什么）也没进评测，图注有没有用测不出来。
- **遇到的问题**：① 草稿 F02 的预期答案太笼统，只是图注标题的翻译；② F03/F04/F05 的数字在正文/摘要里也有（F03 的 33 在 p.9 是 N=33、F04 的 4–88 在摘要 p.1、F05 的 2,944 在摘要和方法里），严格说不是“只能从图注里拿到”，但问题问的是图本身（每个数据点代表什么、虚线为什么、图 2 的三条线），完整答案以图注为准；③ F05 的 Coupé 带 é，BM25 切词把 "Coupé" 切成 "coup"，对不上文件名 token "coupe"；④ F06 和 Q05 同一个毛病（biase vs dibiase），BM25 第 232 名；⑤ check_retrieval.py 和 run_eval.py 各有一份解析题库的代码，加新题号不改它俩，R05 的解析会被新节冲掉（后面的同名字段行覆盖前面的）。
- **原因**：图注是图的意思，评测题库还停留在正文问答；BM25 只认英文 token，中文问题里的外文人名一带变音符号或拆分就对不上；两个解析器是复制粘贴的，格式一改就得两边改。
- **怎么改的**：① 用已批的草稿 8 道题（F01–F06 可回答、FR01–FR02 应拒答），原 20 道一个字不动，追加到 test_questions.md 末尾（标题改成 28 道、格式说明补 F/FR）；② F02 按图注原文收紧：三幅面板（脑室与脑沟、各脑叶、与神经退行性疾病分期和严重程度相关的结构）+ GAM 三次样条 + 阴影 95% CI；③ FR02 按保留实现（用户还没定留不留）；④ run_eval.py：BLOCK_RE 加 F/FR，汇总拆成原 20 题 + 图表 8 题两组（口径不变，results.json 里总体 + original + figure 三层），逐题表也分两张；⑤ check_retrieval.py 的 BLOCK_RE 同步改，分析范围仍限原 15 道可回答题（图表题测的是图注检索，不是切分回归）；⑥ 新增 tests/test_eval_figure.py（解析 28 道、原 20 道抽查、分节汇总合成数据）。
- **提效**：BM25 探针（4404 片段，生产同款语料）：F04 第 1 名、F02 第 6 名、F01 第 11 名、F03 第 28 名、F05 第 64 名、F06 第 232 名——BM25 单独只有 1/6 进前 5，基线主要看向量那一半；FR01 已核实（补充材料不在库，p.13 只有 eTable 标题没有数值）；FR02 的峰值没印成数字；全量测试 30/30 通过；check_retrieval.py 仍通过（退出码 0，BM25 旧 6/11、新 5/11，和改动前一致）。基线待用户本地跑 `python eval/run_eval.py`。

## 16. 第六轮评测退步 + 探针定位：重排把对的片段排掉了（2026-11-25）

- **开始的效果**：第五轮 13/15、引用准确率 100%（便宜版 CR 已保留）；第二步图注入库 + 重排推上去（commit eb91a6a），用户本地下重排模型、拉代码、重新入库（4404 片段）、重跑评测。
- **遇到的问题**：第六轮 12/15、引用准确率 91.7%（第三轮以来第一次跌破 100%）；Q05 全对变拒答（Di Biase p.2 的队列数字片段没进最终 5 个，检索到的是 Seidel、Bayer、Rehak 的不相干页）；Q11 全对变部分答对且引用丢了（Ge p.1 没进，只给了 37,407 和 87，年龄范围 3–90 没给）；Q02 置信区间丢了（只剩 5.9 岁）；Q08、Q09 还是没修好（Fujita p.4 还是没召回）。
- **原因**：探针（VM 只读、真重排模型、4404 片段）钉死是重排的问题，不是图注。Q05 目标片段 BM25 第 448 名、重排 0.018（进前 5 的线 0.147），反事实检验（手动把目标加进池子）仍只排 17/18 名；机制是查询 token "biase" 对不上文件名 token "dibiase"，BM25 前排全是引用 Di Biase 的综述。Q11 目标 BM25 第 61 名、重排 0.050，Ge p.6 打 0.847（17 倍）——重排评的是相关性不是完整性，p.6 是 2/3 个数字的直接表述，p.1 摘要含全部 3 个数字但嵌在长句里。图注洗清嫌疑：Q05 的 BM25 前 30 里 0 条图注，Q11 去掉图注目标只从 61 移到 57。另：重排分数整体极低，中文问题配英文片段时 cross-encoder 区分度差（Q05 打分最高的居然是 Rehak p.20 的参考文献列表）。
- **怎么改的**：还没改——结论是只关重排、留着图注（.env 里 RERANKER_MODEL 指到不存在的路径，代码退回向量 5 + BM25 5，不用重新入库，直接重跑评测验证），等用户决定；全部回滚是备选。教训：图注和重排绑在一个 commit 里，分不清是谁的锅，以后一次只改一个。
- **提效**：探针方法可信——Q01 对照完全复现真实结果（BM25 第 11 名 → 重排后第 4 名），重排前 5 与第六轮实际检索重合 4/5；待用户决定后重跑评测验证。

## 17. 评测拒答判定太脆：模型换个说法就漏判，第七轮 Q09 被算成“已回答”（2026-11-25）

- **开始的效果**：第七轮评测（关重排、留图注）终端显示已答 14、拒答 6，答出 14/15、引用准确率 92.9%，看着是最好的一轮。
- **遇到的问题**：逐题核对 results.json 发现 Q09 的答案实质是拒答——“根据现有文献片段无法回答……具体数值”，只给了回归系数 0.042，还特意说这不是年均变化率，1.8% 一个字都没提。脚本却算成“已回答”。回头用修复后的判定重算全部已存的 results.json：第二轮也被漏判 3 道（Q01、Q08、R03），第三轮漏判 1 道（Q08），都是拒答变体。
- **原因**：`eval/run_eval.py` 的拒答判定是固定开头匹配（`answer.startswith("根据现有文献无法回答")`），模型在“根据现有文献”和“无法回答”之间插词就对不上：第七轮 Q09 插了“片段”，第三轮 Q08 是“根据现有文献片段，**无法回答……”还带了加粗符号，第二轮 Q01 是“无法回答；……”用了分号、R03 是“无法回答具体‘快多少’”。判定只认一种写法，模型一换说法就漏。
- **怎么改的**：`eval/run_eval.py` 加 `is_refusal(answer)`：取回答的第一句（按 。！？；\n 切），第一句里出现“无法回答”就是拒答。只看第一句是因为已答题的后半句也可能出现“无法回答”（Q03 第五轮“峰后至 50 岁前的具体变化，根据现有文献片段无法回答”是部分拒答不是整题拒答），全句匹配会把这类答出的题错判成拒答。主流程改用 `is_refusal(answer)`，`REFUSAL` 的导入随之删掉（只在 agent 里用）。新增 `tests/test_eval_figure.py::test_is_refusal_first_sentence`（8 组用例：固定开头、片段变体、冒号、分号、加粗、正常回答、后半句部分拒答、空字符串）。只改评测的计分，不动 agent 的运行时行为。
- **提效**：全量测试 31/31 通过（新增 1 个）。重算结果：第二轮 7/15 → 5/15（和“实质仍 5 道”的判断对上了）、引用准确率 14.3% → 20%（1/5）、应拒答 4/5 → 5/5、编造 1 → 0；第三轮 11/15 → 10/15、引用准确率仍 100%（10/10），Q08 是拒答不是部分答对；第七轮 14/15 → 13/15、引用准确率 92.9% → 92.3%（12/13），和第五轮实质持平。第四、五、六轮没变。教训：评测的判定规则要按模型的实际输出写法来写，不能只认一种固定格式；每次改判定都要把历史 results.json 重算一遍，看哪些轮次的数字变了。

## 18. 核查重试循环：核查失败后让回答员重答，最多 2 次（2026-11-25）

- **开始的效果**：三角色流程是检索 → 回答 → 核查，一条直线。核查发现引用不在检索结果里（编了页码）或答案没给引用，就直接拒答，没有第二次机会。
- **遇到的问题**：直接拒答太浪费——模型可能只是引用写错了页码，内容本身是对的，给它一次改的机会就能答出来。第八轮基线里核查失败的情况很少（原 20 道和图表题答出的都核查通过），所以这一步是加保险，不是修当前的丢分项：Q08/Q09/F03/F06 是检索没召回、回答员本来就拒答，重试同一批片段也没用；F02 是核查通过了但答错了图，不会触发重试。
- **原因**：LangGraph 的图是线性边，核查员没有回边；回答员的 prompt 里也没有“只准引用本次片段”的硬提醒，模型偶尔会凭印象写页码。
- **怎么改的**：只改 `app/agent.py` 一个文件：① State 加 `retries`（已重试次数）和 `retry`（要求重答的标志）；② `verifier_node`：引用错了或没给引用时，还有次数就返回 retry=True、retries+1，用完就拒答；没片段、回答员本来就拒答、LLM 没调通时不重试；③ `answerer_node`：重答时在 prompt 末尾加提醒“只引用本次提供的文献片段里的 [来源：论文名 p.页码]，不要自己编页码，不要引用没有提供的页码”；④ 图上把核查员的线性边改成条件边（通过→结束、要求重试→回回答员、否则→结束），`MAX_RETRIES = 2`（总共 3 次机会）；⑤ `run()` 的顺序执行兜底分支同步改成同样的重试循环。新增 `tests/test_verify_retry.py`（6 个测试，假 LLM + 假检索，不调真模型、不联网）：第一次引用错、第二次改对→通过且只调 2 次 LLM；三次都错→拒答且只调 3 次；第一次没给引用、第二次给了→通过；本来就拒答→不重试；没片段→LLM 一次没调；LangGraph 不可用走兜底时重试逻辑一致。
- **提效**：全量测试 37/37 通过（新增 6 个）。核查失败时最多多调 2 次 LLM，现在很少触发，评测时间基本不变。效果要等用户本地重跑 28 题评测验收：预期数字和第八轮基线一样（原 20 道 13/15、图表 4/6），变差就回滚。

## 19. F02 同页双图混淆：图注提取在坐标轴行前断掉 + BM25 分不清图号（2026-11-25）

- **开始的效果**：第九轮 13/15、引用准确率 92.3%，图表题脚本 4/6；F02 问 Fujita 图 4，答的却是图 3 山脊图的内容，核查通过、引用命中（两幅图同在 p.8，页级引用查不出来）。
- **遇到的问题**：探针 + 用户本地验证钉死：图 4 的图注正文（GAM 三次样条拟合、阴影 95% CI）根本没进检索池——它被埋在两个 ~1000 字的坐标轴垃圾片段尾部，BM25 第 77、92 名；图 3 的图注正文是 191 字的干净短片，BM25 第 3 名，还在末尾粘着 "Figure 4."，模型直接把它当成图 4 的说明。第九轮答案 = 图 4 标题 + 图 3 图注正文。本地验证（用户跑 retrieve 打印前 10 个片段）确认：向量那一半 5 个名额全给了 p.10/p.11 的投稿信息、作者名单和 Kia 参考文献，一张有用的都没有；BM25 那一半是 p.10、p.8 的 D、p.6、p.5、p.8 的 H（图 4 标题，只有标题）。
- **原因**：① `_extract_captions` 只跟标签后 3 行，遇到非句子行就停；Fujita p.8 上图 3 的正文在标签往下 47 行，图 4 的在 34 行后，中间全是坐标轴文字，所以两幅图的图注都只有标题。② `_tokenize` 丢一位数字（len(t) >= 2），"图 4" 没有可用的 token，F01/F02 的 BM25 查询 token 完全一样（['2023', 'fujita']），BM25 分不清图号。③ 重排器也救不了（真模型给 D 打分最高，0.0051，全都接近 0）。④ 页级核查只验页码，p.8 对两幅图都对。
- **怎么改的**：① `app/ingest.py` `_extract_captions`：续行循环改成遇到空行或非句子行不再 break，而是跳过继续往后扫；上限放宽到最多 10 行续行、总共不超过 1000 字；遇到下一个图注/表注标签就停（不消耗它，外层循环处理）；每扫过一行都推进 i 和 offset（跳过的行也算，不然偏移会错）。其余规则不动（标签后紧跟图注动词的仍是正文引用句、只有编号的残行不要）。② 图号 token 两处：`_pack_caption` 从图注文本开头的标签取 kind + 数字拼成 "figure4"/"table2"，只追加到该图注片段的 context 行末尾（不进正文）；`app/rag.py` `_query_tokens` 从问题里抽 "图 N"/"Figure N"/"Fig. N"/"表 N"/"Table N" 追加同名 token；`_tokenize` 本身不动。关键是只给图注片段（type=caption）加 token，而且只用它自己标签上的数字——正文片段不加，提到 "Figure 4" 的正文片段（D 片段末尾粘着 "Figure 4."）也不加，不然 token 分不清 D 和图 4 图注。③ 测试：新增 7 个（test_captions.py 5 个：真实 Fujita p.8 两幅图注含正文、26 篇图注总数 147/28 不变、_pack_caption 加 token、正文片段不加 token、_strip_context 剥掉 token；test_rerank.py 2 个：_query_tokens 抽图/表引用、BM25 小索引上图 4 图注排在图 3 图注和 D 之前）。
- **提效**：全量测试 44/44 通过（新增 7 个）。实测：图 3 图注 534 字、图 4 图注 518 字，都含正文、仍是单片段；26 篇图注总数 147/28 不变；总片段 4404 → 4456（图注变长，多拆了 52 片）；7 个图注片段超 800 字，最长 810 字，都是首片带标签的正常情况（_pack_caption 首片可到 800+标签长度）。注意两处：① pypdf 原文里词是粘在一起的（"Solidblacklines..."），所以 Fujita 测试用去空格后的文本断言内容；② 图 4 图注末尾还带了一句期刊页脚（"JAMA Network Open | Imaging..."，和 "the 95% CIs." 在同一行，行级收集分不开），不影响 BM25 排名。效果要等用户本地重新入库 + 重跑 28 题评测验收：预期 F02 能答对、F01 变好，按停表规则（原 20 道 ≥12/15 且无新严重退步）决定留不留。

## 20. 第 4 步结构收尾：Docker + 流式 + LangSmith + checkpointer + 提示词管理 + 评测自动化（2026-11-25）

- **开始的效果**：第九轮 13/15、引用准确率 92.3%，三角色流程 + 核查重试都已验证，但项目还停在“在我电脑上能跑”：Dockerfile 从没 build 过、README 还是第 1 周 MVP 的写法（5 篇、今晚目标）、/ask 没有流式、会话只在内存里（重启就丢）、prompt 写死在代码里、评测每次都要手动翻 results.json 对比。用户批了先做第 4 步、再做第 5 步 MCP、评测自动化顺手带上、长期记忆暂不做、投递先搁置。
- **遇到的问题**：① `COPY . .` 会把 `.env`（API key）、`models/`（约 90MB）、`data/chroma` 都打进镜像；② 流式不能直接流 LLM 原始输出——核查没通过要重答，流到一半的答案收不回来；③ langgraph 0.2.0 不自带 SqliteSaver（`langgraph.checkpoint.sqlite` 在 0.2 里根本不存在，`langgraph` 包只依赖 `langgraph-checkpoint`，sqlite 是另一个包）；④ langchain-core 0.2.x 要求 `langsmith<0.2.0`，钉 0.16.2 会和 requirements 冲突；⑤ langsmith 的追踪开关只认小写 `"true"`，写成 `True`/`1` 图的追踪就悄悄不工作；⑥ VM 上没有 Docker，build + run 验证不了；⑦ 评测自动化不能是 GitHub Actions（那上面没有 bge-m3 和 DeepSeek key）。
- **原因**：① Dockerfile 是第 1 周随手写的，没有 `.dockerignore`；② 项目的核心保证是“引用必须核查通过才给用户”，流式必须服从这条；③ 0.2 时代 checkpointer 是独立包（`langgraph-checkpoint-sqlite` 1.0.x 配 `langgraph-checkpoint` 1.x），1.x 时代才拆成 3.x；④ 0.2.x 的 `langchain-core` 钉了 `langsmith>=0.1.112,<0.2.0`；⑤ `langsmith.utils.tracing_is_enabled()` 是 `var_result == "true"` 的精确字符串比较；⑥ VM 没装 Docker；⑦ 评测要真模型 + 真 key，只能本地跑。
- **怎么改的**：① Docker：新增 `.dockerignore`（`.env`、`models/`、`data/chroma/`、`data/checkpoints.db`、评测输出都不进镜像），Dockerfile 加 `HEALTHCHECK`（调 `/health`）和 `PYTHONUNBUFFERED=1`；模型和数据运行时挂载（`-v models:/app/models -v data:/app/data`），key 用 `--env-file .env` 传。② 流式：`POST /ask/stream`（SSE，`StreamingResponse`，不用额外依赖），先跑完整流程（检索→回答→核查，含重试），核查通过后再把最终答案按词/标点断块逐块推；事件是 `token` / `done`（带 verified + citations）/ `error`；`/ask` 返回格式一点没变；Streamlit 用 `httpx.stream` 一边收一边显示。③ LangSmith：只认环境变量（`LANGSMITH_TRACING`/`LANGSMITH_API_KEY`/`LANGSMITH_PROJECT`），`config.tracing_enabled()`；`_call_llm` 里追踪开着时把 OpenAI 客户端包一层 `langsmith.wrappers.wrap_openai`（包不上就用原 client）；config 里把开关归一化成小写 `"true"`；`langsmith` 钉 `0.1.147`（0.1.x 才能配 langchain-core 0.2.x，`wrap_openai` 和 `tracing_is_enabled` 的逻辑和 0.16.2 一致，已对过源码）；`.env.example` 补了注册和填 key 的步骤。④ Checkpointer：`langgraph-checkpoint-sqlite==1.0.0` 进 requirements.txt（0.2.0 不自带）；`SqliteSaver.from_conn_string` 在 0.2 和 1.x 里都是 `@contextmanager`，用法一样（`with ... as checkpointer`）；`run()` 接受 `thread_id`，有 thread_id 就用 checkpointer 编译图、invoke 带 config，`history` 不传时从库里恢复（`graph.get_state`），传了就用传来的；核查员给出最终答案时把本轮追加到 history（重试时不追加），库里存的才是完整对话；checkpointer 出问题退回无持久化的图，问答照常；数据文件 `data/checkpoints.db`（`.gitignore` 已排除）；`/ask` 和 `/ask/stream` 的 `history` 改成 `list|None=None`（不传才触发恢复，传 `[]` 就是清空）；Streamlit 每个浏览器会话一个固定 `thread_id`（uuid），清空对话时换新。⑤ 提示词管理：`prompts/answerer/v1.txt` 和 `prompts/retry/v1.txt` 是原样搬的（搬家前后 `build_prompt` 输出逐字节比对过，一字不差），`app/prompts.py` 是 loader（按名字+版本读，读一次缓存，文件缺了直接报错）；`app/rag.py` 启动时读回答员模板，`app/agent.py` 启动时读重答提醒。⑥ 评测自动化：`eval/run_eval_auto.py`——先把现有 `results.json` 备份成 `results_prev.json`，再跑 `run_eval.py`，逐题对比（退步/进步），按停表规则判（原 20 题可回答已答 >= 12/15 且原 20 题无新的严重退步→通过，退出码 0，否则 1；图表题退步只列出、不单独判不通过），报告写进 `eval/results_compare.md`；生成的评测输出文件进 `.gitignore`。⑦ README 按现状重写（26 篇、4456 片段、第九轮评测数、架构、本地 + Docker 跑法、接口、流式、LangSmith、提示词管理、评测、已定版五步路线）。
- **提效**：新增测试 28 个（流式 5、追踪 5、checkpointer 5、提示词 5、评测自动化 11，含全文 golden 对照和重启后恢复的端到端验证）；全量测试待最后跑。用户本地待验证：`docker build` + `docker run`（VM 没有 Docker）、LangSmith 后台看 trace（要填真 key）、`python eval/run_eval_auto.py`（要真模型 + 真 key）。教训：① 0.2 和 1.x 的包结构不一样，钉版本前先对 METADATA/源码，别凭印象；② 开关类环境变量要按库的实际读取规则写（大小写、真值），别按直觉。

## 21. 第 5 步 MCP PubMed 搜索：只搜不下，本地优先、PubMed 补位（2026-11-26）

- **开始的效果**：第 4 步已完成（Docker 验证 + 流式 + LangSmith + checkpointer + 提示词管理 + 评测自动化，75/75 测试）；Agent 只会查本地 26 篇论文，库外的问题只能拒答。用户批了第 5 步“只做搜索，下载以后再说”（5b 下载、5c 批量入库以后再做）。
- **遇到的问题**：① 方案稿说用 `langchain-mcp-adapters` 的 `MultiServerMCPClient` 接现成服务端，但所有已发布版本都要求 `langchain-core>=0.3.36`，和本项目 `langgraph 0.2.0` / `langchain-core 0.2.x` 的钉版冲突，`pip install --dry-run` 直接 `ResolutionImpossible`。② 方案稿以为搜索工具叫 `search_pubmed`、直接返回标题摘要，实测服务端 2.12.4 的搜索工具叫 `pubmed_search_articles`，只返回 PMID 列表；要标题/作者/期刊/年份/摘要，必须再调 `pubmed_fetch_articles`。③ VM 上 npx 拉包报 `ERR_SSL_WRONG_VERSION_NUMBER`，MCP 子进程连不上 NCBI（`fetch failed after 6 attempts`）。④ 评测的应拒答题（R01–R05、Q08/Q09/F06）本地本来就没证据，按“本地没证据就调 PubMed”的触发规则会走 PubMed，28 道题数字会被外部服务带偏、还不可复现——方案稿验收第 2 条说的“PubMed 不该被 28 道题触发”其实不成立。⑤ 中文问题直接送 PubMed 一个都搜不到（PubMed 只认英文），方案稿没提这茬。
- **原因**：① `langchain-mcp-adapters` 从 0.1.0 起就要求 `langchain-core>=0.3.36`，和 0.2.x 的钉版没有交集，不是版本选错了，是整条线都不兼容；② 服务端 2.12.4 把“搜”和“取”拆成两个工具，搜只做 esearch（返回 PMID），取做 esummary/efetch（返回元数据），方案稿是按旧版/别的服务端写的；③ 两层网络问题叠加：MCP SDK 的子进程只继承少量安全环境变量（PATH、HOME 等），代理变量不继承，子进程直连出不去；即使把代理变量传过去，VM 的出口代理做 TLS 拦截，Node 还要 `NODE_EXTRA_CA_CERTS` 才认代理的自签 CA；④ 触发规则和评测目标打架：应拒答题的定义就是“本地没证据”，正好撞上 PubMed 的触发条件；⑤ PubMed 的索引是英文文献，中文词匹配不到任何记录。
- **怎么改的**：① 不用 `langchain-mcp-adapters`，改用 Python 的 `mcp` SDK（`mcp==1.30.0` 进 requirements.txt）直连服务端——它就是 `langchain-mcp-adapters` 底层用的包，没有 `langchain-core` 依赖；等项目升级到 `langchain-core 0.3+` / `langgraph 1.x` 再换 `MultiServerMCPClient`（README 和 requirements 注释里都写了这条）。② `app/mcp_tools.py`：一次 PubMed 查询 = 两次工具调用（`pubmed_search_articles` 拿 PMID + `pubmed_fetch_articles` 拿元数据），返回的 Markdown 文本靠正则解析（`_parse_search_result` 认 `**PMIDs:**` 行，`_parse_fetch_result` 按 `### 标题` 切块取 pmid/title/authors/journal/year/abstract，摘要截 600 字）；工具名和服务端版本（`@cyanheads/pubmed-mcp-server@2.12.4`）钉死在 `app/config.py`，从 `.env` 可覆盖。③ 子进程环境变量显式传：`NCBI_EMAIL` + 代理变量（HTTP(S)_PROXY、ALL_PROXY、NO_PROXY）+ `NODE_USE_ENV_PROXY` + `NODE_EXTRA_CA_CERTS`/`SSL_CERT_FILE`，有才传、没有不传（用户本机 VPN 直连一般没有这些变量，不影响）。④ `run()` 加 `use_pubmed: bool = True` 参数，`eval/run_eval.py` 跑 28 道题时传 `False`——评测只测本地 RAG，PubMed 能力由 mock 测试 + 一次真跑验收，不走 28 道题；评测题库一个字没动。⑤ 中文问题在 PubMed 路径上调一次 LLM 翻成英文检索词再搜（`_to_pubmed_query`，纯英文不翻译，翻译失败就原样搜）；问“最新文献”时按发表日期倒序排。⑥ 图上检索员后面加条件边：本地有证据且没问新文献 → 直接回答；本地没证据、或明确问新文献 → PubMed 节点；PubMed 关了（评测）→ 直接回答。PubMed 路径用单独的 prompt（`prompts/pubmed_answerer/v1.txt`、重试提醒 `prompts/pubmed_retry/v1.txt`），引用格式 `PubMed PMID:xxxxxxxx`，和本地的 `[来源：论文名 p.页码]` 不混；核查员只认本次返回的 PMID，假 PMID 或混入本地式引用都按编造处理（走重试/拒答）；PubMed 挂了返回 []，退回本地-only/拒答，问答不断。⑦ `.env.example` 补 NCBI_EMAIL 和 MCP 配置说明；Streamlit 的引用列表会显示 `PubMed PMID:xxx（标题，期刊 年份）`。⑧ 测试：新增 `tests/test_pubmed.py`（22 个，假 LLM + 假检索 + 假 MCP，不联网）：触发规则（本地没证据/问新文献/本地有证据不调/`use_pubmed=False`）、PubMed 开着没证据也没结果 → 拒答（回答员一次 LLM 没调）、假 PMID 被拦（重试后改对、三次都错拒答、没给 PMID 重试、混本地引用被拦）、MCP 挂了退回拒答/本地、中文翻译、顺序兜底、配置默认值、解析器读实测 Markdown fixture（搜 + 取各一份真跑文本）。
- **提效**：全量测试 **97/97 通过**（原来 75 个，新增 22 个 PubMed 测试）。中途全量跑出 1 个失败：旧测试 `test_no_chunks_no_retry` 钉的是第 3 步行为（本地没证据 → 直接拒答、LLM 一次不调），第 5 步之后没证据正好是 PubMed 的触发条件，中文问题还先调一次 LLM 翻译——不是代码 bug，是有意的行为变化，修法是旧测试改走 `use_pubmed=False`（评测路径，保留原行为），同时在 `test_pubmed.py` 新加一条钉死新行为（PubMed 开着、没证据、PubMed 也没结果 → 拒答，回答员一次 LLM 没调）。VM 上真跑验证过：npx 方式在 VM 代理下不可靠（拉包 SSL 报错），但把服务端包下下来、`npm install` 后用 node 直接拉起，搜 + 取两次调用都通（`longitudinal brain normative model` 搜到 347 篇、取回 3 篇元数据，Ge 2024 CentileBrain 那篇在列）。用户本地待验证：Node.js 已装（v26.13.0）、NCBI_EMAIL 已进 `.env`，在 Streamlit 问一个“最新文献”问题，端到端通、答案带真 PMID。教训：① 方案稿里的工具名和返回格式不能照抄，要拿真服务端跑一遍再定——搜和取是两个工具、搜只返回 PMID，都是跑出来的；② 钉版本前先对 pip 解析器，`--dry-run` 能当场验出冲突；③ 评测的“不退步”要靠机制保证（`use_pubmed=False`），不能靠“以为触发不到”；④ 子进程的环境变量不是全继承的，代理/证书变量要显式传；⑤ 加一个触发分支就可能改掉旧测试钉住的行为——先想清楚是“有意改”还是“改坏了”，有意改就更新测试并把新行为钉死，别悄悄绕过去。

## 22. mcp 1.30.0 依赖冲突：requirements.txt 三处钉版要一起升（2026-11-26）

- **开始的效果**：5a 已 push（commit 1545fbd），测试 97/97，但用户本地 `pip install -r requirements.txt` 报错 `ResolutionImpossible`，装不上。
- **遇到的问题**：pip 报错三次，每次换一个：① mcp 1.30.0 要 httpx>=0.27.1，项目钉 httpx==0.27.0；② mcp 要 pydantic>=2.11.0，项目钉 pydantic==2.9.0；③ mcp 要 uvicorn>=0.31.1，项目钉 uvicorn==0.30.0。解析器一次只报一个冲突，修一个冒下一个。
- **原因**：加 mcp 时只对了 langchain-core 的冲突（所以没用 langchain-mcp-adapters），没对 mcp 自身的全部依赖下限；mcp 1.30.0 的下限比项目钉版新（httpx、pydantic、uvicorn 三处）。VM 测试环境里的 httpx 0.28.1 / pydantic 2.14.4 是较新版本，所以 VM 上测试全过，本地按 requirements.txt 装却撞墙——测试环境和钉版不一致，掩盖了冲突。
- **怎么改的**：requirements.txt 三处改钉版：httpx==0.27.0→0.27.1、pydantic==2.9.0→2.11.0、uvicorn==0.30.0→0.31.1，都取满足 mcp 下限的最小值，并写注释说明原因；用 `pip install --dry-run -r requirements.txt` 验证解析通过；再把 VM 测试环境装成这三个精确版本（另把 kubernetes 从 37.0.3 降回 36.0.3，跟用户本地解析结果一致——37.0.3 要求 pydantic>=2.14.2），全量测试重跑。
- **提效**：全量测试 **97/97 通过**（183.46 秒），三个钉版都验证过。用户本地重新 `git pull` + `pip install -r requirements.txt` 即可。教训：加新依赖要对它全部的依赖下限，`--dry-run` 当场验；测试环境要和钉版保持一致，不然本地装不上、测试还全过。

## 23. PubMed 列文献只剩 1 篇：回答 prompt 按具体问题写得太严（2026-11-26）

- **开始的效果**：5a PubMed 搜索已上线，用户本地验证：问“纵向脑常模模型最新的文献有哪些？”，答案带真 PMID，能用。
- **遇到的问题**：答案只列了 1 篇 2024 年的论文，其余搜到的文献一句没提；引用列表里明明有 3 篇，正文只讲了 1 篇，对不上。用户问“最新的怎么可能就这一篇”。
- **原因**：① PubMed 回答员 prompt（v1）是按“回答一个具体问题”写的——“摘要里没有依据就说无法回答，不要猜”；问“有哪些文献”时，模型把每篇摘要当判断题，只有明确写了“纵向脑常模模型”才算数，相关的悄悄扔掉（比如 36519826 海马体年龄轨迹、模型选择那篇，讲年龄常模但摘要里没出现 normative model 这个词）。② 搜得也窄：中文问题翻成英文是字面词组 "longitudinal brain normative model"，这个领域实际用的词很多（normative modeling、brain charts、centile），一次只取 5 篇。③ 引用列表列的是 PubMed 返回的全部文章，正文只写模型认的 1 篇，两边口径不一致。
- **怎么改的**：① 新建 prompts/pubmed_answerer/v2.txt：分两种问法——问具体问题保持严格（只认明确依据）；问“有哪些文献 / 最新文献”时把相关的都列出来，每篇一句话讲什么、和问题什么关系，相关性分两档（直接相关 / 相关）直说，不因为没用原词就扔掉，也不硬塞不相关的；仍不编造细节，只用给定的标题、摘要、PMID。② app/rag.py 改读 v2（旧版 v1 留着，随时能切回）。③ app/config.py 里 PUBMED_TOP_K 从 5 调到 10。④ 测试：test_config_defaults 改钉 10；新增 test_pubmed_prompt_v2_lists_literature 钉死 v2 的列文献规则和三个占位符。注意：写 v2 文件时 `【】` 全角括号会被写文件工具吞掉，标题改用 plain 文字才写进去。
- **提效**：全量测试 **98/98 通过**（原来 97 个，新增 1 个）。用户本地待验证：`git pull`（requirements 没变，不用重装依赖）→ 重启后端（prompt 是启动时读进来的，不重启还是 v1）→ 同样的问题再问一次，应看到多篇文献清单。教训：防编造的严格程度要看问题类型——问事实要严，列文献要松，两种问法不能共用一条“没有依据就拒答”的规则。

## 24. PubMed 搜得太少：字面词组直译，领域同义词一个没搜到（2026-11-26）

- **开始的效果**：v2 prompt 上线后用户本地验证：答案分“直接相关 / 相关”两档列了 2 篇，2008 年那篇不相关的明确说了为什么不列，引用和正文对上了，回答行为是对的。
- **遇到的问题**：结果还是偏薄——只搜到 3 篇，最新的是 2024 年。TOP_K 已经调到 10，但搜出来的就只有 3 篇，调大 TOP_K 没用。
- **原因**：瓶颈从 prompt 移到了检索词。中文问题翻成英文是字面词组 "longitudinal brain normative model"，PubMed 按这个词组搜，匹配到的本来就少；领域里实际用的词很多（normative modeling、brain charts、centile），很多相关论文标题摘要里不用这个词组，就搜不到。
- **怎么改的**：app/agent.py 的 `_to_pubmed_query` 改成让 LLM 给核心概念的 2-3 个英文同义表达，每个加英文双引号，用 OR 连接，只输出检索式。校验：要有 OR、双引号成对；不合规（没有 OR、引号不成对）就退回空格分隔的关键词，不直接拿坏检索式去搜。顺手修了一个坑：旧的 `.strip("\"'。")` 会把 OR 式首尾引号剥掉，变成不平衡引号，改成“整串被一对引号包住才去外层引号，OR 式里多个引号短语不动”。真跑验证（VM，node 直连服务端包）：OR 式 `"longitudinal normative modeling" OR "brain charts" OR "normative brain model"` 返回 10 篇，无语法错误；但 PubMed 词条映射很松，OR 和单字面词组两边都带不少不相关论文（自闭症异质性、EEG 衰老、双相情感障碍等），v2 回答员的相关度分层仍是过滤噪音的关键，检索词拓宽不能代替回答员过滤。测试：新增 test_chinese_query_translated_to_or_synonyms（OR 式原样直通）和 test_malformed_translation_falls_back_to_keywords（引号不成对退回关键词）。
- **提效**：全量测试 **100/100 通过**（原来 98 个，新增 2 个）。用户本地待验证：`git pull`（requirements 没变，不用重装依赖）→ 重启后端（翻译 prompt 在代码里，改代码要重启才生效）→ 同样的问题再问一次，应看到更多篇文献；顺便看一眼终端里的 `[pubmed] 查询翻译` 那行，确认翻译出来的是 OR 式。教训：搜得少时先分清是 prompt 滤掉了、还是检索词根本没搜到——这次是后者，调大 TOP_K 治不了检索词太窄；另外 PubMed 的词条映射很松，OR 拓宽会带进更多噪音，回答员的相关度分层不能省。

## 25. PubMed 最相关的被最新但不相关的顶下去了：按日期取前 10，没按相关性排（2026-11-26）

- **开始的效果**：OR 查询拓宽后用户本地验证：搜到了 10 篇，2026–2027 年的都有，数量上来了。
- **遇到的问题**：相关内容太多，把最直接相关的文献反而给顶下去了——前 10 里是 AMD 黄斑变性 MRI、resting EEG、跨器官生物年龄时钟、UK Biobank 工作记忆、脑沟回 Fourier 发育时钟，回答员只能说“没有明确直接讲‘纵向脑常模模型’的文献”；之前那两篇直接相关的（2024 bioRxiv 常模建模、2023 海马体）反而不在前 10 里。
- **原因**：问“最新文献”时按发表日期倒序取前 10，最新在前但相关性差的占满了前 10，真正相关的年份靠后，进不了回答员手里的 10 篇。TOP_K 和 OR 拓宽都治不了这个——问题不在搜多少、搜什么词，在于取前 10 的顺序是日期不是相关性。
- **怎么改的**：app/agent.py 的 `pubmed_node` 改成两步：① 先取 PUBMED_CANDIDATE_K=30 篇候选（按相关性排的池子，config.py 新增）；② 新增 `_rank_pubmed_results` 按题目相关性重排，取前 10 给回答员：主键 = 命中几个 OR 检索式的同义表达（表达里的词都出现在标题+摘要里才算命中，不要求相邻；modelling/modeling/model 归一成 model，复数去尾 s）；次键 = 年份倒序（同等相关时新的在前）。方向不单独打分，靠回答员 v2 的相关度分档再把关。候选池一律按相关性排，不再按发表日期排——最终顺序由重排定（相关性+年份），PubMed 的日期排序不再需要。不用神经网络重排器（bge-reranker 之前会把正确片段排掉，教训还在），用透明的关键词规则，面试能讲清楚。测试：新增重排顺序（命中数+年份）、截断到 top_k、非 OR 式按 PubMed 原顺序、候选取 30 四条；`test_trigger_new_literature_even_with_local_chunks` 的 sort 断言从 pub_date 改成 relevance；`test_config_defaults` 加钉 PUBMED_CANDIDATE_K=30。
- **提效**：全量测试 **104/104 通过**（原来 100 个，新增 4 个）。真跑验证（VM，node 直连服务端）：取 30 篇约 8 秒；重排后前 10 名是 Spectral normative modeling（2025）、CentileBrain（2024）、Brain Morphometry Normative Modeling（2024）等直接相关的，之前那批 AMD/EEG/衰老时钟噪音被顶出去了。局限：2024 bioRxiv 预印本（38948832）和 2023 海马体（36519826）不在 PubMed 相关性前 50 的池子里（相关性排序里排不上），重排捞不回来——但前 10 已被直接相关的占满，答案质量不受影响。用户本地待验证：`git pull` → 重启后端 → 同样的问题再问一次，应看到 CentileBrain 这类直接相关的排在前面。教训：取前 N 的顺序本身就是相关性的一部分——按日期取前 N 等于默认“新的就是相关的”，相关性差的会把真正相关的顶出去；要先多取候选，再按题目相关性重排。

## 26. sys.path 冲突：评测 0/40，报错文案骗人（2026-11-27，已修复）

- **开始的效果**：框架 v2 第一阶段做完，2026-11-27 17:31 和 17:40 两轮 40 题评测全拒答，每题都报 `[retrieve] Chroma 不可用：The sentence_transformers python package is not installed`。
- **遇到的问题**：40 道题一道没答出来，0/40。Muse 先后误判成两个错误结论：①“偶发故障”；②“工作线程首次加载”。按误判写的 `_warmup_embedding()` 修复没起作用。用户自己发现不对，找 Codex 排查才定案。
- **原因**：sys.path 冲突。跑 `python eval/run_eval.py` 时脚本目录 `eval/` 进 sys.path 最前面，`sentence_transformers` 导入 HF 的 `datasets` 时先命中项目题库目录 `eval/datasets/`（没有 `__init__.py`，是 namespace package），报 ImportError；Chroma 把任何 ImportError 统一显示成“sentence_transformers 未安装”，报错文案不可信。`Failed to send telemetry event` 警告和这个故障无关。
- **怎么改的**（Codex，commit 322bd7d）：① `eval/run_eval.py` 先移除 sys.path 中的 `eval/` 再 insert 项目根目录；② 新增 `tests/test_eval_entrypoint.py`。Muse 按误判写的 `_warmup_embedding()` 已用 `git checkout -- app/agent.py` 撤销，不要再重提或推送。
- **提效**：修复后第十二轮评测跑通（40 题，原题 22/23、引用 95.5%、图表 7/8、引用 100%、应拒答 9/9、编造 0、整体 96.6%）。教训：① `python <目录>/脚本.py` 会把脚本目录放进 sys.path 最前面，可能屏蔽同名第三方包；② Chroma 对任何 ImportError 都报“sentence_transformers not installed”，报错文案不可信，排查时要绕开吞异常的封装直接调底层函数看完整堆栈；③ 误判要认账、及时纠正，别拿错误结论继续修。

## 27. 框架 v2 第一阶段：动态路由 + Planner-Executor + 记忆压缩 + 核查升级（2026-11-27）

- **开始的效果**：原来是三角色线性流程（检索 → 回答 → 核查），路由是 4 选 1，核查只有通过/拒答两种，跨文献任务没法拆，历史超了直接丢最早的轮次。用户定调：目标是框架合理性 + 学 Agent 知识点，不是上线产品，不要消融实验。
- **遇到的问题**：① 一个问题可以同时需要规划、外部搜索和读图，4 选 1 路由表达不了；② 跨文献对比要拆成子任务、每个子任务独立检索核查，线性流程做不到；③ 工具是写死在图里的节点，没有注册表、不能动态选；④ 历史超限直接丢，丢之前没摘要；⑤ 核查只有通过/拒答，4 篇有证据、1 篇没有时没法部分回答。
- **原因**：要系统掌握 Agent 核心知识（RAG、Routing、Planning、Tool Calling、Memory、Reflection、Eval、Harness），框架得先合理。用户三轮修正定了细节：路由输出结构化 flag 不是互斥类型；Executor 必须真动态选工具；State 要有结构化子任务状态；核查支持部分回答（四种最终状态）；评测 30 篇（25+5）、50 道（40+10）。
- **怎么改的**：① 1.1 动态路由 + State（commit 6dde4c6）：State 加 `route`/`subtasks`/`tool_calls`/`figure`/`answer_status`，`verified` 改名 `answer_status`；Router 输出结构化 flag，规则明确直接分类、不明确调 LLM 分类，没有“其余 → single_doc”兜底；分流优先级 planning → planner，否则 vision → chart_read，否则 external_search → pubmed，否则 retriever。② 1.2 Planner-Executor（f6667f0）：`planner_node` 调一次 LLM 拆结构化子任务（最多 5 个），触发条件是“需要拆解”不是“跨文献”；`executor_node` 按序执行，LLM 选工具 → call_tool → 写回 State，总共最多 8 步，失败子任务最多重试 1 次。③ 1.3 统一工具注册（6dde4c6）：`app/tools.py` 注册 4 个工具（local_search、pubmed_search、chart_locate、chart_read），`call_tool` 自带参数校验，失败返回 `{success: False}` 不抛异常。④ 1.4 Memory 压缩（75d30c7）：新建 `app/memory.py`，`normalize_history`（最近 6 轮/4000 字截断）、`summarize_history`（LLM 摘要优先、失败退回规则式压缩）、`compress_history`（超限时摘要较早轮次、只留最近 2 轮完整）；checkpointer 仍存完整历史，压缩只影响传给 LLM 的上下文。⑤ 1.5 核查升级（c6c3f36）：新 `verifier_node` + State 新增 `verify_failures`/`retry_target`；部分通过 → `answer_status="partial"`，答案只留引用全在已核实证据里的句子，末尾加“以下内容因证据不足，本次未作回答”；失败归因四种（fabricated_citation / missing_citation / insufficient_evidence / llm_error）；核查失败只重跑失败子任务，整体重试上限 2 次；error 与 refused 区分（draft 是 `[待接 LLM]...` → error，不触发拒答话术、不重试）。⑥ 2.1 RAG 链路（15646b2）：`rewrite_query_for_retrieval`（LLM 指代消解 + 省略补全）、`translate_query_to_english`（只翻中文，失败原样返回）、`_rrf_fuse`（k=60）、`_assemble_context`（去重 + 12000 字预算）。⑦ 2.4 题库（e09455e）：28 → 40 道（Q01–Q23 可答 23、R01–R07 应拒答 7、F01–F08 + FR01–FR02 图表 10），加多轮 MT01，6 个评测维度。
- **提效**：全量测试 209 通过；第十二轮评测（40 题，2026-11-27 18:38）原题 22/23、引用 95.5%、图表 7/8、引用 100%、应拒答 9/9、编造 0、整体 96.6%。修过一个真 bug：router prompt 里 JSON 示例大括号没转义，`.format()` 报 KeyError，改成 `{{}}`。

## 28. VLM 读图三个 bug：chart_locate 找不到图、key 不通用、读错页（2026-11-28）

- **开始的效果**：第二阶段 2.3 VLM 上线（分支 commit 323481f，合并 59ee82c），新建 `app/vision.py`（PyMuPDF 渲染、find_figure_clip 裁剪、verify_reading 数字交叉核对），`chart_read` 真实现。F06 被 VLM 修好，图表题 8/8。
- **遇到的问题**：用户本地验证连出三个 bug：① `chart_locate` 找不到图，返回 found=False；② 配好 DashScope key 后报 token expired / incorrect API key；③ VLM 检查返回 available=True，但读的是图注页（p.7），不是图所在的页（p.8）。
- **原因**：① `_find_caption` 先匹配 context 行，图注行被 context 行挡住，匹配不到；② ModelScope 的免费 API-Inference 对 VL 模型没有可用 provider（Qwen2.5-VL-72B/7B 都报 400 has no provider supported，InternVL3_5-241B-A28B 也不行），VLM 必须走 DashScope，而百炼北京/新加坡地域 key 不通用，用户一开始没 pull 到新代码、配的还是旧 key；③ `chart_locate` 返回的是图注所在的页，VLM 读图要的是图本身所在的页，两页不一样。
- **怎么改的**：① b485b7e：`_find_caption` 先剥 context 行再匹配 `_FIGURE_RE`。② 2494a04：`VLM_API_KEY` 单独配置，`get_vlm_api_key()` 优先 VLM_API_KEY，没填才回退到 LLM key；`VLM_BASE_URL` 默认跟 LLM_BASE_URL，`VLM_MODEL` 默认 qwen-vl-plus。③ 7508ba3：实现 `_find_figure_page`，按图号定位图所在的页。另修过一个真 bug：数字正则把区间连字符当负号，18-21 读成 [18.0, -21.0]，加 `(?<!\d)` 修掉。
- **提效**：用户重跑 VLM 检查通过（page=8，真读图）；第十三轮评测图表题 8/8、引用 100%，F06 修好。教训：① 假数据与真实数据格式不一致会让 bug 逃过测试——chart_locate 的夹具用裸图注（真实文档带 context 行），新回归测试必须用真实数据格式/真实调用路径；② 模型服务商的地域 key 不通用，北京地域的 key 和 URL 必须配对；③ 读图要读图所在的页，不是图注所在的页。

## 29. 遥测屏蔽：ChromaDB 每次运行刷两条报错（2026-11-28）

- **开始的效果**：每次运行问答，终端都刷两条 `Failed to send telemetry event ... capture() takes 1 positional argument but 3 were given`，看着像出问题了。
- **遇到的问题**：警告本身不影响功能，但用户发截图来问是不是出问题了；而且 0/40 事件那会儿，一度以为这个警告和故障有关，查错了方向。
- **原因**：ChromaDB 0.5.0 调 posthog.capture() 传 3 个位置参数，PostHog 8.x 只接受 1 个，每次建 client / 取集合都会报。ChromaDB 自己会捕获异常、只打日志，不影响检索和评测。
- **怎么改的**（commit a51254c）：`app/rag.py` 加 logging.Filter 子类 `_SuppressChromaTelemetryError`，只屏蔽这条噪音，不动依赖、不改 ChromaDB 行为。
- **提效**：日志干净了。教训：① 自定义 logging.Filter 子类必须实现 filter() 方法，只写 docstring 等于没装；装完必须实测一条目标日志被压掉、一条普通日志能出来。② 0/40 事件和这个警告无关——先分清“报错”和“警告”，别把噪音当故障线索。

## 30. B 方案：多篇点名时检索被综述淹掉（2026-11-28）

- **开始的效果**：五篇对比表（比较 Bethlehem 2022、Di Biase 2023、Ge 2024、Seidel 2026、Rutherford 2022 五篇纵向常模论文的数据集、建模变量、模型、结果和局限性）跑出来大多是“cannot answer”，检索偏向综述/参考文献片段，不是五篇论文自己的内容。
- **遇到的问题**：检索结果被综述和参考文献淹掉，五篇论文自己的正文进不了前 10。系统正确拒答、没编造，但表做不出来。
- **原因**：问题同时点名五篇论文，全局检索按相关性排，综述类片段（同时提到多篇）和参考文献（同时出现多个作者名）分数高，把各篇原文挤出去了。Planner 是按维度拆子任务（5 个维度），不是按论文拆，这个设计本身没动——问题出在检索层。
- **怎么改的**（commit 1b4876b）：`retrieve()` 先 `_named_papers` 识别点名的论文，≥2 篇时走 `_retrieve_per_paper`：每篇各取一份证据（向量 where 过滤 + BM25 source 过滤各取 15，RRF 融合取 per_paper_k=max(2, top_k//篇数)），再合并。单篇或没点名走原有全局逻辑。短作者名（ge/ho/kia）必须作者+年份同时出现才算点名，不然 "ge" 会误匹配 general/genetic。
- **提效**：重跑后 Bethlehem/Di Biase/Rutherford 有真实内容，Ge/Seidel 仍全空（篇内排名问题，见第 31 条）。教训：点名识别只用作者 key 本身，作者+下一篇首词的连写 key 会误匹配（ge+centilebrain）；检索问题要分层看——先看选没选对文件（B 方案），再看文件内排没排对。

## 31. 对比表检索缺口：Ge/Seidel 篇内排名全是参考文献（2026-11-29）

- **开始的效果**：B 方案后重跑五篇对比表，Bethlehem/Di Biase/Rutherford 有内容，但 Ge 和 Seidel 五个维度全是“cannot answer”，引的全是参考文献（Ge p.11、Seidel p.15）。
- **遇到的问题**：B 方案选对了文件，但篇内排名还是错的。Codex 诊断报告（`docs/ge-seidel-retrieval-diagnosis.md`）：五个维度的 BM25 输入完全一样——只有作者名+年份，维度词是中文，`_query_tokens` 只抽英文词和数字，维度词全消失；向量端也用整句中文问题加五组作者年份。两路都命中参考文献再经 RRF 奖励共有条目：Ge、Seidel 五个维度共 20 条次参考文献，去重后仅 7 个不同片段。配额对照实验证明提 per_paper_k 到 3/4 没用（RRF 前四全是参考文献；k=4 时 12000 字预算把 Ge、Seidel 全截掉）。重放验证：本地提交 1b4876b、LangSmith 记录 cb76f59f，用本地 Chroma 副本（5085 片段）、本地 BGE-M3 和实际 BM25 逐字重放五次，60/60 完全一致。
- **原因**：篇内排名的查询词不对，不是配额不够。BM25 和向量都带着五组作者年份去排，参考文献同时含多个作者名，天然占优。
- **怎么改的**（Codex，commit 2bc7182）：多篇分支定完文件后生成不含作者年份的英文维度 content_query 做篇内排名，向量和 BM25 都用它，每篇仍 2 条；只处理五个已验证维度、严格单维匹配、用户指定队列/指标/脑区/随访时间时保留限定，认不出退回原查询，无新 LLM 调用。本地验证：Ge/Seidel 20 条片段全来自正文，五个维度都有据可引，整表 verified（两处边角：Seidel 精确总样本量没在证据里；回答员把论文里的 `Sinarcsinh` 简写成 `arcsinh`）。
- **提效**：五篇对比表验证通过。教训：① 检索问题分层定位——选文件和排文件内是两层，别混在一起调；② 配额实验要先做，提 k 之前先看 RRF 前四是什么，证明没用就别调；③ 重放验证要逐字复现（同一提交、同一 LangSmith 记录、同一本地库），60/60 一致才算钉死。

## 32. P3 合并冲突：两个分支改同一个文件的同一函数（2026-11-29）

- **开始的效果**：P3 四条线并行做完（docs/sessions/fastapi/harness），依次合并。docs 和 sessions 干净合入，fastapi 和 harness 都改了 `app/main.py`，合并时冲突。
- **遇到的问题**：fastapi 改了 import 区，harness 改了 /ask 和 /ask/stream。合并后全量 3 failed / 415 passed。3 个失败是分支间行为不一致，不是代码 bug：① harness 给 `_call_llm` 的 OpenAI 构造加了 `timeout=` 参数，docs 分支的 `tests/test_phase3_coverage.py` 里 `_FakeOpenAI.__init__` 没跟上（harness 分支自己的 test_tracing.py 跟上了）；② `test_ask_structured_error` 期望 500，但 harness 的 /ask 设计是捕获异常返回 200 + `answer_status="error"`（harness 自己的 test_harness.py 就是这么断言的，后出的设计为准）。
- **原因**：两个分支都改同一个文件的同一函数，解法不是二选一，是先看两边各自的设计意图再组合。request_id 的来源用中间件的（和日志/响应头/SSE 同一个 ID），超时与错误结构用 harness 的。
- **怎么改的**：imports 全保留（starlette middleware + harness + agent 内部函数）；/ask 用中间件的 request_id + harness 的 `run_with_timeout` + 异常返回 200 的 error AskResponse；/ask/stream 的 events() 不再新生成 request_id，用外层中间件 ID，error 事件同时带 harness 的友好消息逻辑和 request_id。修测试：给 fake 补 `timeout=None`；改 test_ask_structured_error 断言 200 + error 状态 + 友好文本“问答失败，请稍后重试。”（`harness.error_message` 对非超时异常故意不泄露原文）。
- **提效**：修复 commit aab28cf，全量 418 passed；与 Codex 修复汇合后 432 passed。教训：① 测试冲突先判断哪个行为是后出的定版设计，再改旧测试跟上，不要为了让测试过而回退新设计；② 断言本身的意图不动，只改跟上新接口/新设计的部分；③ 并行任务用 git worktree + 独立分支隔离，但都改同一个文件的任务不能并行（第二阶段特意把 chart_read 接线留给主代理在合并后做；P3 里 3.1+3.4 合并成一条线正是因为两者都围绕 harness）。

## 33. 冻结测试：429 整轮无效，换模型重跑内容仍有差距（2026-11-29）

- **开始的效果**：P3 做完，跑冻结测试 T01–T10 做阶段验收。评测脚本刚加了 `--frozen` 入口（commit 8d11e11，结果写 results_frozen.json/md，多轮跳过，开发集结果不动）。
- **遇到的问题**：首次跑（2026-11-29 02:48）整轮无效：ModelScope 余额耗尽（429 insufficient balance），10 道题的答案全是 `[待接 LLM]` 占位符，`answer_status` 全是 error。换新 ModelScope 模型重跑（约 03:05，925.9 秒）：脚本口径已答 9/10、引用 8/9（88.9%）、路由 9/10、编造 0；但逐题核对内容口径：全对 1 道（T05），基本对 2 道（T02 缺 -1.96 阈值、T07 缺双相 190 人/精神分裂症 163 人），部分对 4 道（T01 常模 58,836 对但研究数据 1849/4540 与预期 1181/3233 不符、T03 方法 GPR 对但 274 人没答出、T04 因素不全且 253 人没答出、T10 答了 tau+PPA 但漏了 MMSE 和 AD），内容错 1 道（T09 把 Ge 的 37,407 当成 Parker 的，预期 56,173），失败 2 道（T06 回答员超时 404.5 秒；T08 误拒答，预期脑区就在摘要 p.1）。
- **原因**：429 是余额问题，不是代码问题；重跑的内容差距主要是检索没把摘要 p.1 里带关键数字的那句取出来——引用 full 只说明取到了 p.1 的某个片段，不等于取到了含答案的那句（一页会被切成多个片段）；加上回答员在相似内容里拿错数（T09）、新模型慢导致 T06 超时。
- **怎么改的**：没改代码。429 那轮按先例（第十轮 DeepSeek 版）判无效、不算验收跑；换新模型重跑；用户决定先接受结果往下走，不针对这 10 道题调（冻结规则：跑完报成绩不根据结果改模型/prompt/阈值）。
- **提效**：冻结测试验收完成，成绩记下来。教训：① 脚本的“引用”和“核查”只校验引用真实、不校验内容和预期答案是否一致，逐题核对不能只信终端汇总（第七轮 Q09 漏判、第十轮图表数字污染、第十一轮后 Q16 内容答错都是终端骗人的先例）；② 引用 full 不等于关键数字被取到了，页级引用会高估检索，块级才是真相；③ 评测重跑一次就保留、往下走，按停表规则不追个别题。

## 34. 3.3 + 3.4：文档删除一致性与检索层注入防护（2026-11-29）

- **开始的效果**：P3 遗留两项：3.3 文档删除一致性、3.4 检索层注入防护。3.4 的 harness 部分已做完（回答员 prompt 规则 5 + `validate_tool_params`），检索层和删除功能还没做。
- **遇到的问题**：① 没有删除文档的入口，删了文档 BM25 缓存还可能留着旧索引；② `retrieve()` 不校验输入，`agent.py` 的 retriever_node 直接调它、不经过 call_tool 的参数校验，非法输入（非字符串、超长、top_k 越界）会直接进检索和 prompt。
- **原因**：删除功能一直没做；harness 的 `validate_tool_params` 只拦 call_tool 的路，retriever_node 直接调 `retrieve()` 绕过去了。
- **怎么改的**：① 3.3：`app/rag.py` 加 `delete_document(source)`，按 `where={"source": source}` 查 id 再删，返回删掉的片段数，删完显式清空 `_BM25_CACHE`（不只依赖 count 变化——删后又入库同样数量片段时 count 不变，缓存会以为库没变、继续用旧索引）；`app/ingest.py` 加 `--delete` 入口，删完直接返回、不顺手重入库；Chroma 不可用、不存在的 source、空 source 都返回 0，不抛异常。② 3.4：`retrieve()` 入口校验，与 harness 的 `_PARAM_LIMITS` 对齐——query 非空字符串（非字符串、空串、全空白返回 `[]`，且 get_collection 根本不被调到）、超 2000 字符截断再检索、top_k 非整数用默认 10、超出 1~50 clamp 到范围；签名不变。回答员 prompt（规则 5）和 harness 的 `validate_tool_params` 没动。③ 测试：新增 `tests/test_delete_document.py`（4 个，真 Chroma：删一篇后检索查不到它、另一篇正常、删不存在的返回 0、BM25 缓存失效后重建）和 `tests/test_retrieval_injection.py`（6 个：藏指令的片段原样返回当数据、`build_prompt` 仍含规则 5 且毒文本只在上下文区、带注入文字的问题检索结果与干净问题一致、非法 query 不碰 Chroma、长 query 截断、top_k clamp）。
- **提效**：全量测试 443 passed（原来 433 个，新增 10 个），master 2ea7117 已推送。教训：入口校验要放在真正被调的函数里（`retrieve()`），不能只放在调用方——直接调用会绕过调用方的校验；删数据时缓存失效要显式做，不能只依赖计数变化。
