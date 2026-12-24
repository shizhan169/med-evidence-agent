"""LangGraph 三角色：检索员 -> 回答员 -> 核查员。轻量版多智能体。
框架 v2 第一阶段 1.1：入口加了 Router 节点（结构化路由），State 加了
route / plan / subtasks / tool_calls / figure / error，verified 改名
answer_status（四种最终状态）。1.2：planner / executor 节点已实现，
router 的 planning 分支走真正的 planner；2.3：chart_read 节点已实现，
router 的 vision 分支走 VLM 读图（没图可读时退回 retriever 兜底）。
1.4：历史管理抽到 app/memory.py；历史超限时被截掉的轮次先摘要进
State["history_summary"] 再丢，prompt 只拼最近 2 轮完整内容 + 摘要；
checkpointer 里仍是最近 6 轮完整历史，压缩不影响持久化。1.5：核查员加
失败归因（verify_failures：fabricated_citation / missing_citation /
insufficient_evidence / llm_error）+ 部分回答（partial：只留已核实部分，
标出未答的子任务）+ 只重跑失败的子任务（retry_target 决定回 executor
还是 answerer）；PubMed 引用接受 PMID/DOI/摘要三种形式。"""
import json
import os
import re
import time
from typing import TypedDict, List

from .config import CHECKPOINTS_DB, LLM_BASE_URL, LLM_MODEL, PUBMED_CANDIDATE_K, PUBMED_TOP_K, get_api_key, tracing_enabled
from . import evidence_trace, harness
from .memory import MAX_HISTORY_CHARS, MAX_HISTORY_TURNS
from . import memory
from .prompts import load_prompt
from .tools import call_tool, check_tool_permission, list_tools, tool_permission_context

REFUSAL = "根据现有文献无法回答。"

# 匹配所有 “论文名.pdf p.页码” 形式的引用，包括用分号并在一个括号里的多个引用；
# “来源：” 前缀不计入文件名，否则和检索片段的 source 对不上
CITE_RE = re.compile(r"(?:\[?来源：)?([^\s\[\]；,：]+\.pdf)\s+p\.(\d+)")


def _degrade(state, kind, detail="", **extra):
    """把一次降级/兜底追加进轨迹（返回新的 degradations 列表）。"""
    items = list(state.get("degradations") or [])
    item = {"kind": kind}
    if detail:
        item["detail"] = str(detail)
    item.update(extra)
    items.append(item)
    return items


def _policy_kwargs(state):
    return {
        "offline": bool(state.get("offline", False)),
        "allowed_tools": state.get("allowed_tools"),
        "forbidden_tools": state.get("forbidden_tools") or [],
    }


def _tool_event(event_type, tool, status=None, elapsed_ms=None):
    """发工具进度事件：只给工具名、状态、耗时，绝不透传参数/Prompt/
    原始异常（S2 事件契约）。无运行上下文或进度关时 emit 自动抑制。"""
    ctx = harness.get_run_context()
    if ctx is None:
        return
    fields = {"tool": tool}
    if status is not None:
        fields["status"] = status
    if elapsed_ms is not None:
        fields["elapsed_ms"] = elapsed_ms
    ctx.emit_progress(event_type, **fields)


def _call_tool_for_state(state, name, **params):
    """所有 agent 工具调用的统一入口：先按本轮策略校验，拦截时不执行
    工具函数（规划/重试/降级都走这里，无法绕过）。
    S2：派发前查取消/截止（预算预留与 tool 事件在 call_tool 真正执行
    工具函数时做，被拦截/参数不合法的调用不扣预算）。"""
    harness.checkpoint(where=f"tool:{name}")
    blocked = check_tool_permission(name, **_policy_kwargs(state))
    if blocked:
        return blocked
    with tool_permission_context(**_policy_kwargs(state)):
        return call_tool(name, **params)


def _initial_state(query, history, history_summary, retrieval_query,
                   use_pubmed=True, offline=False, allowed_tools=None,
                   forbidden_tools=None):
    return {
        "query": query, "chunks": [], "draft": "", "final": "", "answer_status": "",
        "route": {}, "plan": {}, "subtasks": [], "tool_calls": [], "figure": {}, "error": "",
        "history": history, "history_summary": history_summary,
        "retrieval_query": retrieval_query,
        "retries": 0, "retry": False, "verify_failures": [], "retry_target": "",
        "pubmed_results": [], "use_pubmed": use_pubmed,
        "offline": bool(offline),
        "allowed_tools": list(allowed_tools) if allowed_tools is not None else None,
        "forbidden_tools": list(forbidden_tools or []),
        "error_code": "", "retrieval_status": "", "degradations": [],
        "evidence_pool": [], "gap_ledger": {"entries": {}},
        # P2：实际送模证据清单 / 核查结果 / 补检保留结论 / 纠错反馈
        "p2_sent_evidence": [], "p2_result": {},
        "p2_preserved_claims": [], "p2_feedback": "",
        "p2_refill_rounds": 0, "p2_correction_rounds": 0,
    }


class State(TypedDict):
    query: str
    chunks: List[dict]
    draft: str
    final: str
    # 最终状态（原 verified 布尔字段改名）：verified / partial / refused / error。
    # verified 字段保留在 _to_response 的返回里（从 answer_status 派生），
    # 旧调用方（eval、Streamlit、/ask）读 verified 不受影响。
    # 初始值是 ""（还没定论）；verifier 会在定论时填上四种之一。
    answer_status: str
    # 路由（1.1）：Router 的结构化输出 {task_type, requires_planning,
    # requires_external_search, requires_vision}
    route: dict
    # 规划（1.2）：Planner 的总体计划；subtasks 是结构化子任务列表，
    # 每个子任务 {task_id, query, status, evidence_ids, result, retry_count}，
    # status 是 pending / running / completed / failed / insufficient_evidence
    plan: dict
    subtasks: List[dict]
    # 工具调用记录（1.3）：[{tool, params, result, success, error}]
    tool_calls: List[dict]
    # 图表信息（2.3 预留）：{paper, page, figure_no, image_path, caption}，
    # 这一步先留空
    figure: dict
    # 系统异常信息（answer_status=error 时填）
    error: str
    # 多轮对话：history 是最近几轮 [{"role": "user"/"assistant", "content": ...}]，
    # retrieval_query 是真正拿去检索的问题（追问会被拼上上文，见 _build_retrieval_query）；
    # history_summary 是较早轮次的压缩摘要（1.4）：历史超限时，被截掉的轮次先摘要
    # 再丢，摘要写在这里，不丢信息；prompt 只拼最近 2 轮完整内容 + 摘要。
    history: List[dict]
    history_summary: str
    retrieval_query: str
    # 核查重试：retries 是已重试次数，retry 是核查员要求再答一次的标志
    retries: int
    retry: bool
    # 1.5 核查升级：verify_failures 是失败归因 [{subtask_id, reason}]，
    # reason 是 fabricated_citation / missing_citation / insufficient_evidence /
    # llm_error（subtask_id 为 "" 表示整篇答案级的问题，不归属到某个子任务）；
    # retry_target 是重试去向（"executor" 只重跑失败的子任务，"answerer" 重答），
    # 只在 retry 为真时有效
    verify_failures: List[dict]
    retry_target: str
    # PubMed（第 5 步）：pubmed_results 是本次 PubMed 返回的文章列表
    # [{pmid, title, authors, journal, year, abstract}]，没调 PubMed 时为空；
    # use_pubmed 是本轮是否允许调 PubMed（评测传 False，保证 28 道题数字不变）
    pubmed_results: List[dict]
    use_pubmed: bool
    # S1.5 统一工具权限：直接路由、规划、重试、降级共用同一份策略
    offline: bool
    allowed_tools: list
    forbidden_tools: list
    # S1.2/S1.3：故障与降级轨迹。error_code 非空表示依赖/空库等系统故障，
    # 终态必须是 error，不能伪装成 refused；degradations 记录每次降级/兜底。
    error_code: str
    retrieval_status: str
    degradations: List[dict]
    # S3.3 统一证据池：本地/PubMed/读图证据同一结构（app.s3_quality）
    evidence_pool: List[dict]
    # P1/P2 共用缺项补检账本 {entries: {doc|field|task: {...}}}
    gap_ledger: dict
    # P2 逐项核查：送模证据（E 编号）、核查/渲染结果、补检保留的
    # 已支持结论（沿用原证据 ID）、纠错反馈与有界轮数
    p2_sent_evidence: List[dict]
    p2_result: dict
    p2_preserved_claims: List[dict]
    p2_feedback: str
    p2_refill_rounds: int
    p2_correction_rounds: int


# PubMed 引用的格式：PubMed PMID:38395541（冒号后面可带空格，中文冒号也认）
PMID_RE = re.compile(r"PubMed\s*PMID[:：]?\s*(\d+)")

# PubMed 引用放宽（1.5）：除 PMID 外，DOI 和摘要引用也接受，不强制全文页码。
# DOI 形如 DOI:10.1002/alz.14174；mcp_tools 只返回 pmid/title/authors/
# journal/year/abstract，没有结构化 DOI 字段，所以 DOI 只认“出现在本次返回的
# 标题/摘要文字里”的——编出来的 DOI 不在返回文字里，仍按编造处理。
# 摘要引用指草稿里原样引用了某篇返回文章的摘要文字（连续 40 字以上）；
# 摘要太短（<20 字）不认，避免一两个通用词就被当成引用。
DOI_RE = re.compile(r"doi[:：]?\s*(10\.\d+/[^\s,;，。）\)\]]+)", re.IGNORECASE)
MIN_ABSTRACT_QUOTE = 40


# 多轮对话的历史上限（定义在 app/memory.py，这里 import 进来，旧测试读
# agent.MAX_HISTORY_TURNS / MAX_HISTORY_CHARS 不受影响）。
# 历史保留最近 6 轮（一轮 = 一问一答），总字数不超过 4000 字，
# 太长就从最早的一轮开始丢；prompt 太长既费 token、模型也容易抓不住重点。
# 1.4 之后：被截掉的轮次先摘要进 history_summary 再丢（见 _append_turn_to_history），
# 摘要写进 State，不丢信息；压缩只影响传给 LLM 的 prompt 上下文。

# 追问标志词：问题里有这些词、又有历史时，说明它在指代上文（比如“那白质呢？”），
# 检索时要带上上一轮的问题，否则光凭“那白质呢”几个字检索不到白质体积的片段。
FOLLOWUP_MARKERS = ("那", "它", "这个", "那个", "呢")

# 核查重试：核查失败（引用不在检索结果中、或没给引用）后，回答员最多重答
# MAX_RETRIES 次（总共 1 + MAX_RETRIES 次机会），再不过就拒答；只重试回答，
# 不重新检索——一次只改一个变量。
MAX_RETRIES = 2

# 重答时的提醒：只准引用本次提供的片段里的页码。
# 文本在 prompts/retry/v1.txt，启动时读进来；改提醒就改那个文件。
RETRY_REMINDER = load_prompt("retry", "v1")

# PubMed 路径重答时的提醒：只准引用本次 PubMed 返回的 PMID。
# 文本在 prompts/pubmed_retry/v1.txt，启动时读进来。
PUBMED_RETRY_REMINDER = load_prompt("pubmed_retry", "v1")

# PubMed 触发：用户明确问新文献的标志词（中文直接匹配，英文小写后匹配）。
# 问的是“最新/最近/新文献”，要的是库外的新东西，哪怕本地库里有相关片段
# 也走 PubMed——用户要的新文献不在本地 26 篇里。
NEW_LITERATURE_MARKERS = ("最新", "最近", "新文献", "新论文", "新研究", "新文章")
NEW_LITERATURE_MARKERS_EN = ("latest", "recent", "new literature", "new paper", "new study", "new article")


def _asks_new_literature(query: str) -> bool:
    """用户是不是在明确问新文献（“最新 / 最近 / 新文献……”）。"""
    q = query or ""
    if any(m in q for m in NEW_LITERATURE_MARKERS):
        return True
    ql = q.lower()
    return any(m in ql for m in NEW_LITERATURE_MARKERS_EN)


# Router（框架 v2，第一阶段 1.1）：输出结构化路由，不是 4 选 1。
# {task_type: "simple"|"complex", requires_planning, requires_external_search, requires_vision}
# 三个布尔 flag 可组合。规则明确时直接分类；规则覆盖不了时调 LLM 分类；
# 没有“其余 → single_doc”兜底——规则覆盖不了的必须走 LLM，否则 LLM
# 兜底永远触发不了。LLM 也调不通时（没 key），退回简单事实问答（retriever）。
ROUTER_PROMPT = load_prompt("router", "v1")

# 规则分类的标志词：
# - 规划：比较/对比/多篇——需要拆解或综合（英文 whole-word 用小写匹配）
# - 读图：图 N / Figure N / Fig. N / 表 N / Table N
# - 外部搜索：复用 _asks_new_literature（最新/最近/新文献……）
PLANNING_MARKERS = ("比较", "对比", "五篇", "多篇", "几篇", "分别", "异同", "区别")
PLANNING_MARKERS_EN = ("compare", "contrast", "multiple papers", "several papers", "across papers", "across studies")
FIGURE_RE = re.compile(r"(?:图|Figure|Fig\.|表|Table)\s*(\d+)", re.IGNORECASE)

# “明显是简单事实问答”的判断：问的是一个具体事实（什么/几岁/多少/哪个……），
# 且没有推理词（为什么/怎么/如何/是否……）。只有这种才直接走 simple；
# 不满足的、规则又覆盖不了的，一律走 LLM 分类。
FACTOID_MARKERS = ("什么", "几岁", "多少", "哪个", "哪篇", "是谁", "哪里", "何时", "几年", "多大")
REASONING_MARKERS = ("为什么", "怎么", "如何", "是否", "能否", "可靠", "评价", "分析", "原因", "机制", "影响", "优缺点")


def _empty_route() -> dict:
    """默认路由：简单事实问答（单步可答，不规划、不搜外部、不读图）。"""
    return {"task_type": "simple", "requires_planning": False,
            "requires_external_search": False, "requires_vision": False}


def _classify_by_rules(query: str) -> dict | None:
    """规则分类：规则明确时返回路由；规则覆盖不了时返回 None（走 LLM）。
    三个 flag 各自独立判断，可组合；task_type 由 requires_planning 决定。"""
    q = query or ""
    ql = q.lower()
    # “比较了 8 种算法”是论文自身动作（开发 Q12），不是用户要求跨篇比较，
    # 不触发规划；“比较五篇/对比两篇”仍触发。
    planning_text = re.sub(r"比较[了过]", "", q)
    requires_planning = any(m in planning_text for m in PLANNING_MARKERS) or any(m in ql for m in PLANNING_MARKERS_EN)
    requires_external = _asks_new_literature(q)
    requires_vision = bool(FIGURE_RE.search(q))
    if requires_planning or requires_external or requires_vision:
        return {
            "task_type": "complex" if requires_planning else "simple",
            "requires_planning": requires_planning,
            "requires_external_search": requires_external,
            "requires_vision": requires_vision,
        }
    # 没有任何标志：是“明显简单事实问答”就直接 simple，否则交给 LLM 判断
    is_factoid = any(m in q for m in FACTOID_MARKERS)
    has_reasoning = any(m in q for m in REASONING_MARKERS)
    if is_factoid and not has_reasoning:
        return _empty_route()
    return None


def _classify_by_llm(query: str) -> dict:
    """LLM 分类：规则覆盖不了时调 LLM。输出解析失败、LLM 没调通时，
    退回简单事实问答（retriever）——分类失败不断问答。"""
    try:
        with harness.node("router"):
            raw = _call_llm(ROUTER_PROMPT.format(query=query))
    except Exception as e:
        print(f"[router] LLM 分类失败（{e}），退回简单问答")
        return _empty_route()
    if not raw:
        return _empty_route()
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
    except Exception as e:
        print(f"[router] 分类结果解析失败（{e}），退回简单问答")
        return _empty_route()
    route = _empty_route()
    for key in ("requires_planning", "requires_external_search", "requires_vision"):
        if isinstance(data.get(key), bool):
            route[key] = data[key]
    if data.get("task_type") in ("simple", "complex"):
        route["task_type"] = data["task_type"]
    elif route["requires_planning"]:
        route["task_type"] = "complex"
    return route


def router_node(state: State):
    """Router 节点：先规则分类，规则覆盖不了再调 LLM 分类；
    结果写进 State["route"]，供条件边分流。"""
    query = state.get("query", "")
    route = _classify_by_rules(query)
    if route is None:
        route = _classify_by_llm(query)
    print(f"[router] {query} → {route}")
    return {"route": route}


def _route_after_router(state: State) -> str:
    """router 之后的分流，优先级：planning → vision → 外部搜索 → 本地检索。
    返回的是逻辑目的地（"planner"/"chart_read"/"pubmed"/"retriever"），
    图里的映射把 chart_read 指向真正的 chart_read 节点（VLM 读图）。
    use_pubmed=False（评测）时不走 PubMed——评测的 28 道题测本地 RAG，
    外部搜索开关关了，路由也不触发。"""
    route = state.get("route") or {}
    if route.get("requires_planning"):
        return "planner"
    if route.get("requires_vision"):
        # chart_read 被离线/权限拦截时仍进 chart_read 节点，由节点记录
        # blocked 轨迹并降级到本地检索，不静默改路由。
        return "chart_read"
    if route.get("requires_external_search") and state.get("use_pubmed", True):
        return "pubmed"
    return "retriever"


def _to_pubmed_query(query: str) -> str:
    """把问题翻成 PubMed 能用的英文检索式。PubMed 只认英文，中文问题直接
    送过去一个都搜不到；只在 PubMed 路径上调一次 LLM 翻译（temperature 0）。
    2026-11-26 改：让 LLM 给核心概念的 2-3 个英文同义表达，用 OR 连接，
    扩大召回（之前是字面词组直译，搜到的太少——“纵向脑常模模型”只搜到 3 篇）。
    翻译失败、翻出来还是中文、没调通就原样返回——search_pubmed 自己会返回 []。
    纯英文问题不翻译，不多花一次调用。注意这只是给 PubMed 搜的，本地检索
    的中文问题翻英文（Q09 那个）还是以后再说，不是一回事。"""
    q = (query or "").strip()
    if not q:
        return q
    if not re.search(r"[\u4e00-\u9fff]", q):
        return q
    try:
        with harness.node("retriever"):
            translated = _call_llm(
                "把下面的中文问题翻译成 PubMed 英文检索式：找出核心概念，"
                "给出 2-3 个英文同义表达，每个加英文双引号，用 OR 连接。"
                "只输出检索式，不要解释：\n" + q
            )
    except Exception as e:
        print(f"[pubmed] 翻译查询失败（{e}），用原问题搜索")
        return q
    translated = (translated or "").strip().rstrip("。")
    if not translated or re.search(r"[\u4e00-\u9fff]", translated):
        return q
    # 整个输出被一对引号包起来时才去掉外层引号；OR 式里多个引号短语不动
    if len(translated) >= 2 and translated.startswith('"') and translated.endswith('"') and translated.count('"') == 2:
        translated = translated[1:-1]
    # 校验 OR 检索式：要有 OR、双引号成对；不合规就把词拼成空格分隔的关键词
    if "OR" not in translated.upper() or translated.count('"') % 2 != 0:
        words = re.findall(r"[A-Za-z][A-Za-z\- ]+", translated)
        fallback = " ".join(w.strip() for w in words if w.strip())
        print(f"[pubmed] 翻译格式不对，用关键词搜索：{fallback}")
        return fallback or q
    print(f"[pubmed] 查询翻译：{q} → {translated}")
    return translated


def _norm_pubmed_word(w: str) -> str:
    """PubMed 相关性打分用的词归一：小写；model/modeling/modelling/models
    归一成 model；复数去尾 s（charts→chart，centiles→centile），ss/us/is
    结尾的不去（analysis 这类）。"""
    w = (w or "").lower()
    if w in ("modelling", "modeling", "models", "modelled", "modeled"):
        return "model"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _phrase_hit(phrase: str, text_words: set) -> bool:
    """一个同义表达（引号里的短语）是否命中：表达里的词（归一后）都出现在
    标题+摘要的词集合里才算命中，不要求相邻。"""
    words = [_norm_pubmed_word(t) for t in re.findall(r"[A-Za-z]+", phrase)]
    return bool(words) and all(w in text_words for w in words)


def _pubmed_year(r: dict) -> int:
    """取一篇 PubMed 文章的年份（字符串或整数都行，取不到算 0，即排最后）。"""
    try:
        return int(r.get("year") or 0)
    except (TypeError, ValueError):
        return 0


def _rank_pubmed_results(results: list, en_query: str, top_k: int = PUBMED_TOP_K) -> list:
    """按题目相关性给 PubMed 候选排个序再取前 top_k。主键 = 命中几个 OR 检索
    式的同义表达（表达里的词都出现在标题+摘要里才算命中）；次键 = 年份倒序
    （同等相关时新的在前，问“最新”时这就是要的）。方向（研究领域对不对）
    不单独打分，靠回答员 v2 的相关度分档（直接相关/相关）再把关。不是 OR 式
    （纯英文问题没翻译、或翻译退回关键词）时按 PubMed 原顺序取前 top_k，不硬排。"""
    phrases = re.findall(r'"([^"]+)"', en_query or "")
    if not phrases:
        return results[:top_k]
    def key(r):
        text = f"{r.get('title', '')} {r.get('abstract', '')}"
        text_words = {_norm_pubmed_word(t) for t in re.findall(r"[A-Za-z]+", text)}
        hits = sum(1 for p in phrases if _phrase_hit(p, text_words))
        return (hits, _pubmed_year(r))
    return sorted(results, key=key, reverse=True)[:top_k]


def pubmed_node(state: State):
    """PubMed 工具节点：先过统一权限，再搜 PubMed（搜 + 取元数据）。
    被离线/allowed/forbidden 拦截时不启动 MCP 子进程，记录 blocked
    tool_call 与 degradation，返回空结果走本地/拒答分支；普通外部失败
    同样记录降级。候选池取 30 篇按相关性重排取前 10（旧行为不变）。"""
    from .mcp_tools import search_pubmed

    tool_calls = list(state.get("tool_calls") or [])
    blocked = check_tool_permission("pubmed_search", **_policy_kwargs(state))
    if blocked or not state.get("use_pubmed", True):
        reason = blocked["error"] if blocked else "use_pubmed=False，PubMed 已禁用"
        tool_calls.append({"tool": "pubmed_search", "params": {},
                           "result": None, "success": False,
                           "error": reason, "error_code": "tool_forbidden",
                           "blocked": True})
        return {"pubmed_results": [], "tool_calls": tool_calls,
                "degradations": _degrade(state, "pubmed_blocked", reason,
                                         tool="pubmed_search")}
    query = state.get("retrieval_query") or state["query"]
    en_query = _to_pubmed_query(query)
    ctx = harness.get_run_context()
    if ctx is not None:
        ctx.reserve_call("tool:pubmed_search")
    _tool_event("tool_started", "pubmed_search", status="running")
    _pubmed_timer = harness.Timer()
    try:
        with tool_permission_context(**_policy_kwargs(state)):
            candidates = search_pubmed(en_query, top_k=PUBMED_CANDIDATE_K, sort="relevance")
    except harness.RunControlError:
        _tool_event("tool_finished", "pubmed_search", status="error",
                    elapsed_ms=_pubmed_timer.elapsed_ms())
        raise
    except Exception as e:
        _tool_event("tool_finished", "pubmed_search", status="error",
                    elapsed_ms=_pubmed_timer.elapsed_ms())
        tool_calls.append({"tool": "pubmed_search", "params": {"query": en_query},
                           "result": None, "success": False, "error": str(e),
                           "error_code": getattr(e, "error_code", "tool_error"),
                           "blocked": getattr(e, "error_code", "") == "tool_forbidden"})
        return {"pubmed_results": [], "tool_calls": tool_calls,
                "degradations": _degrade(state, "pubmed_failed", e,
                                         tool="pubmed_search")}
    _tool_event("tool_finished", "pubmed_search", status="success",
                elapsed_ms=_pubmed_timer.elapsed_ms())
    results = _rank_pubmed_results(candidates, en_query)
    if results:
        print(f"[pubmed] 候选 {len(candidates)} 篇，取前 {len(results)} 篇：{', '.join(r['pmid'] for r in results)}")
    tool_calls.append({"tool": "pubmed_search", "params": {"query": en_query},
                       "result": {"count": len(results)}, "success": True,
                       "error": None, "blocked": False})
    out = {"pubmed_results": results, "tool_calls": tool_calls}
    if not results:
        out["degradations"] = _degrade(state, "pubmed_zero_hit", en_query,
                                       tool="pubmed_search")
    return out


def _route_after_retriever(state: State) -> str:
    """检索员之后：PubMed 关了（评测）→ 直接回答（没证据就拒答，和原来一样）；
    本地有证据且用户没问新文献 → 直接回答；本地没证据、或用户明确问新文献
    → 走 PubMed 工具节点（有结果就用 PubMed 回答，没结果再按老路走）。"""
    if state.get("error_code"):
        return "answerer"
    if not state.get("use_pubmed", True):
        return "answerer"
    if state.get("chunks") and not _asks_new_literature(state.get("query", "")):
        return "answerer"
    return "pubmed"


# Planner / Executor（框架 v2，第一阶段 1.2）。
# Planner 只负责拆解，不执行、不选工具；Executor 只在单个子任务内做
# 有限自主选工具（不是全量 ReAct：Planner 先定子任务结构）。
PLANNER_PROMPT = load_prompt("planner", "v1")
EXECUTOR_PROMPT = load_prompt("executor", "v1")

# Executor：总共最多 MAX_EXECUTOR_STEPS 次工具调用，超了就停，返回部分结果；
# 每个子任务最多重试 MAX_SUBTASK_RETRIES 次（失败只重跑失败的子任务）。
MAX_EXECUTOR_STEPS = 8
MAX_SUBTASK_RETRIES = 1


def _parse_plan(raw: str) -> tuple:
    """解析 Planner 的 JSON 输出，返回 (goal, 子任务 query 列表)。
    解析失败、结构不对、子任务为空，都返回 ("", [])——调用方退回单个子任务。
    子任务最多取 5 个。"""
    if not raw:
        return "", []
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
    except Exception:
        return "", []
    if not isinstance(data, dict):
        return "", []
    goal = data.get("goal") if isinstance(data.get("goal"), str) else ""
    subtasks = data.get("subtasks")
    if not isinstance(subtasks, list):
        return goal.strip(), []
    queries = []
    for s in subtasks:
        if isinstance(s, dict) and isinstance(s.get("query"), str) and s["query"].strip():
            queries.append(s["query"].strip())
    return goal.strip(), queries[:5]


def _parse_plan_tasks(raw: str) -> list:
    """解析 Planner 子任务的依赖/工具/参数（S3.5，旧 _parse_plan 不变）。
    返回 [{query, depends_on, tool, params}]，与 _parse_plan 同序同上限。"""
    if not raw:
        return []
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
    except Exception:
        return []
    if not isinstance(data, dict) or not isinstance(data.get("subtasks"), list):
        return []
    out = []
    for item in data["subtasks"]:
        if isinstance(item, dict) and isinstance(item.get("query"), str) \
                and item["query"].strip():
            deps = item.get("depends_on") or []
            out.append({
                "query": item["query"].strip(),
                "depends_on": [str(d) for d in deps] if isinstance(deps, list) else [],
                "tool": item.get("tool") if isinstance(item.get("tool"), str) else "",
                "params": item.get("params") if isinstance(item.get("params"), dict) else {},
            })
    return out[:5]


def planner_node(state: State):
    """Planner 节点：把复杂问题拆解成结构化子任务，写进 State["subtasks"]。
    触发条件是“需要拆解”，不是“跨文献”——单篇内需要多步推理的复杂问题
    也可以拆（Router 的 requires_planning 为真就进这里，不再判断是不是跨文献）。
    拆解失败（LLM 没调通、返回的不是合法 JSON、子任务为空）时退回单个子任务
    （就是原问题本身），问答不断。"""
    query = state.get("query", "")
    goal, queries = "", []
    plan_tasks = []
    try:
        with harness.node("planner"):
            raw = _call_llm(PLANNER_PROMPT.format(query=query))
        goal, queries = _parse_plan(raw)
        plan_tasks = _parse_plan_tasks(raw)
    except Exception as e:
        print(f"[planner] 拆解失败（{e}），退回单个子任务")
        degradations = _degrade(state, "planner_failed", e)
    else:
        degradations = list(state.get("degradations") or [])
    if not queries:
        if not degradations or degradations[-1].get("kind") != "planner_failed":
            degradations = _degrade({**state, "degradations": degradations},
                                    "planner_fallback_single_subtask")
        goal, queries = query, [query]
    subtasks = [
        {"task_id": f"S{i + 1}", "query": q, "status": "pending",
         "evidence_ids": [], "result": "", "retry_count": 0,
         "depends_on": (plan_tasks[i]["depends_on"] if i < len(plan_tasks) else []),
         "tool": (plan_tasks[i]["tool"] if i < len(plan_tasks) else ""),
         "params": (plan_tasks[i]["params"] if i < len(plan_tasks) else {})}
        for i, q in enumerate(queries)
    ]
    # S3.5：依赖无环/工具参数/预算校验，不过则退回单子任务并记降级
    from .s3_quality import validate_plan
    plan_errors = validate_plan(
        subtasks, known_tools={t["name"] for t in list_tools()})
    if plan_errors:
        degradations = _degrade(
            {**state, "degradations": degradations},
            "plan_invalid_fallback_single", "; ".join(plan_errors))
        goal, subtasks = query, [
            {"task_id": "S1", "query": query, "status": "pending",
             "evidence_ids": [], "result": "", "retry_count": 0,
             "depends_on": [], "tool": "", "params": {}}]
    # P1 规划覆盖：覆盖所问论文/字段、不加未给出的限定、比较依赖列明。
    # 直检与规划共用同一套文献解析/字段检索/证据组装（local_search 内）。
    from .p1_retrieval import p1_enabled, repair_plan
    if p1_enabled("field_retrieval"):
        subtasks, repair_notes = repair_plan(query, subtasks)
        if repair_notes:
            degradations = _degrade(
                {**state, "degradations": degradations},
                "p1_plan_repair", "; ".join(repair_notes))
    print(f"[planner] {query} → {len(subtasks)} 个子任务")
    return {"plan": {"goal": goal, "total": len(subtasks)}, "subtasks": subtasks,
            "degradations": degradations}


def _build_executor_prompt(subtask_query: str) -> str:
    """给 Executor 选工具用的 prompt：工具列表（名字 + 描述）+ 子任务。"""
    tools_text = "\n".join(
        f"- {t['name']}：{t['description']}" for t in list_tools()
    )
    return EXECUTOR_PROMPT.format(tools=tools_text, subtask=subtask_query)


def _parse_tool_call(raw: str) -> tuple:
    """解析 Executor 的选工具 JSON，返回 (工具名, 参数 dict)。
    解析失败、工具名不在注册表里、参数不是 dict，都退回
    ("local_search", {})——本地检索是默认工具，选不出来也不断问答；
    调用方会把子任务的 query 补进 local_search 的参数。"""
    if not raw:
        return "local_search", {}
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
    except Exception:
        return "local_search", {}
    if not isinstance(data, dict):
        return "local_search", {}
    tool = data.get("tool")
    params = data.get("params")
    if not isinstance(tool, str) or tool not in {t["name"] for t in list_tools()}:
        return "local_search", {}
    if not isinstance(params, dict):
        params = {}
    return tool, params


def _merge_chunks(existing: list, new: list) -> list:
    """把新检索到的片段并进已有片段。P1 开时合并保留全部归属
    （子问/字段/名次/命中类型/原始位置），主命中不降级；关时按
    (source, page, text) 去重（整改前行为）。"""
    from .p1_retrieval import merge_evidence, p1_enabled
    if p1_enabled("assembly"):
        return merge_evidence(list(existing) + list(new))
    seen = {(str(c.get("source")), str(c.get("page")), str(c.get("text"))) for c in existing}
    out = list(existing)
    for c in new:
        key = (str(c.get("source")), str(c.get("page")), str(c.get("text")))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _merge_pubmed_results(existing: list, new: list) -> list:
    """把新的 PubMed 文章并进已有结果，按 PMID 去重。"""
    seen = {str(r.get("pmid", "")) for r in existing}
    out = list(existing)
    for r in new:
        pmid = str(r.get("pmid", ""))
        if pmid and pmid not in seen:
            seen.add(pmid)
            out.append(r)
    return out


def executor_node(state: State):
    """Executor 节点：按子任务顺序执行。
    每个子任务：LLM 按子任务 + 工具描述选工具 → 校验参数并执行 →
    结果写回 State（子任务的 result、evidence_ids、status）。
    有限循环：总共最多 MAX_EXECUTOR_STEPS 次工具调用，超了就停，
    剩下的子任务保持 pending，返回已有的部分结果。
    失败只重跑失败的子任务（每个子任务最多重试 MAX_SUBTASK_RETRIES 次，
    重试时重新选工具），不重跑全流程。
    chart_read 是占位（available=False），选到它时子任务记为
    insufficient_evidence，不重试。每个工具调用都记进 tool_calls。"""
    subtasks = [dict(s) for s in state.get("subtasks") or []]
    tool_calls = list(state.get("tool_calls") or [])
    chunks = list(state.get("chunks") or [])
    pubmed_results = list(state.get("pubmed_results") or [])
    degradations = list(state.get("degradations") or [])
    evidence_pool = list(state.get("evidence_pool") or [])
    executor_error_code = ""
    executor_error = ""
    steps = 0
    for st in subtasks:
        if steps >= MAX_EXECUTOR_STEPS:
            break
        if st.get("status") != "pending":
            continue
        st["status"] = "running"
        while steps < MAX_EXECUTOR_STEPS:
            # 选工具：LLM 按子任务 + 工具描述选；选不出来用默认 local_search
            try:
                with harness.node("executor"):
                    raw = _call_llm(_build_executor_prompt(st.get("query", "")))
            except Exception as e:
                print(f"[executor] 选工具失败（{e}），用默认 local_search")
                raw = ""
            tool_name, params = _parse_tool_call(raw)
            if tool_name in ("local_search", "pubmed_search") and not params.get("query"):
                params["query"] = st.get("query", "")
            result = _call_tool_for_state(state, tool_name, **params)
            steps += 1
            from .s3_quality import make_tool_execution
            tool_calls.append({
                "tool": tool_name, "params": params,
                "result": result.get("data"), "success": result.get("success", False),
                "error": result.get("error"),
                "error_code": result.get("error_code"),
                "blocked": bool(result.get("blocked")),
                "execution": make_tool_execution(
                    task_id=st.get("task_id", ""), tool=tool_name,
                    request_summary=str(params.get("query") or st.get("query", "")),
                    attempts=st.get("retry_count", 0) + 1,
                    status="success" if result.get("success") else "failed",
                    evidence_ids=st.get("evidence_ids") or [],
                    error_type=result.get("error_code")),
            })
            if result.get("blocked"):
                degradations = _degrade(
                    {**state, "degradations": degradations},
                    "tool_blocked", result.get("error"), tool=tool_name)
            # chart_read 占位：工具本身“成功”但返回 available=False，
            # 说明现在读不了图——子任务记 insufficient_evidence，不重试
            if (tool_name == "chart_read" and isinstance(result.get("data"), dict)
                    and result["data"].get("available") is False):
                st["status"] = "insufficient_evidence"
                st["result"] = result["data"].get("reason", "VLM 未实现")
                break
            if result.get("success"):
                data = result.get("data") or {}
                if tool_name == "local_search":
                    # 打子任务标：answerer 上下文预算按子任务轮转保锚点，
                    # 否则合并列表前段（第一个子任务）会挤掉后面子任务的证据
                    new_chunks = [{**c, "subtask_id": st.get("task_id", "")}
                                  for c in (data.get("chunks") or [])]
                    chunks = _merge_chunks(chunks, new_chunks)
                    st["evidence_ids"] = [f"{c.get('source', '未知')} p.{c.get('page', '?')}" for c in new_chunks]
                    st["result"] = f"检索到 {len(new_chunks)} 个片段"
                    st["status"] = "completed" if new_chunks else "insufficient_evidence"
                elif tool_name == "pubmed_search":
                    new_results = data.get("results") or []
                    pubmed_results = _merge_pubmed_results(pubmed_results, new_results)
                    st["evidence_ids"] = [str(r.get("pmid", "")) for r in new_results]
                    st["result"] = f"检索到 {len(new_results)} 篇文献"
                    st["status"] = "completed"
                elif tool_name == "chart_read":
                    from .s3_quality import chart_evidence
                    ev = chart_evidence(data, subtask_id=st.get("task_id", ""))
                    evidence_pool.append(ev)
                    if data.get("source"):
                        chunks = _merge_chunks(chunks, [{
                            "source": data.get("source"), "page": data.get("page"),
                            "text": data.get("reading") or data.get("caption") or "",
                            "chunk_id": ev["evidence_id"]}])
                    st["evidence_ids"] = [ev["evidence_id"]]
                    st["result"] = data.get("reading") or "读图完成"
                    st["status"] = "completed" if ev["text"] else "insufficient_evidence"
                elif tool_name == "chart_locate":
                    if data.get("found"):
                        st["evidence_ids"] = [str(data.get("source", ""))]
                        st["result"] = data.get("caption", "")
                        st["status"] = "completed"
                    else:
                        st["evidence_ids"] = []
                        st["result"] = "未找到该图表"
                        st["status"] = "insufficient_evidence"
                else:
                    st["result"] = str(data)
                    st["status"] = "completed"
                break
            # 工具执行失败：还有重试次数就重新选工具再试一次（只重跑这个子任务），
            # 用完就记 failed
            if st.get("retry_count", 0) < MAX_SUBTASK_RETRIES:
                st["retry_count"] = st.get("retry_count", 0) + 1
                print(f"[executor] 子任务 {st.get('task_id')} 失败，重试 {st['retry_count']}/{MAX_SUBTASK_RETRIES}")
                continue
            st["status"] = "failed"
            st["result"] = result.get("error") or "工具执行失败"
            if result.get("error_code") in ("empty_store", "retrieval_dependency_error"):
                executor_error_code = result.get("error_code")
                executor_error = result.get("error") or ""
                degradations = _degrade(
                    {**state, "degradations": degradations},
                    "retrieval_dependency_error", result.get("error"),
                    tool=tool_name, error_code=result.get("error_code"))
            break
    # 步骤上限打断时，正在跑的子任务改回 pending（它没执行完，不是失败）
    for st in subtasks:
        if st.get("status") == "running":
            st["status"] = "pending"
    chunks, tool_calls, degradations, gap_ledger = _gap_refill(
        state, chunks, tool_calls, degradations,
        dependency_error=bool(executor_error_code))
    out = {"subtasks": subtasks, "tool_calls": tool_calls, "chunks": chunks,
           "pubmed_results": pubmed_results, "degradations": degradations,
           "evidence_pool": evidence_pool, "gap_ledger": gap_ledger}
    if executor_error_code and not chunks and not pubmed_results:
        # 全部证据都因空库/依赖失败拿不到：系统故障，不是子任务证据不足拒答
        out.update({"error": executor_error, "error_code": executor_error_code,
                    "retrieval_status": executor_error_code})
    return out


def _normalize_history(history) -> List[dict]:
    """把调用方传来的 history 洗成干净的 [{"role", "content"}] 列表。
    逻辑在 app/memory.py（normalize_history），这里只做兼容包装：
    只保留最近 MAX_HISTORY_TURNS 轮；再按总字数截断，超了就从最早的一轮
    开始丢。返回的一定是整轮。被截掉的轮次由调用方拿 memory.normalize_history
    的 dropped 再摘要（见 _append_turn_to_history、run），这里不摘要——
    短历史不产生额外 LLM 调用。"""
    kept, _dropped = memory.normalize_history(history)
    return kept


def _build_retrieval_query(query: str, history: List[dict]) -> str:
    """给检索用的问题。追问（带指代词）先改写成完整独立的问题（指代消解、
    省略补全，见 rag.rewrite_query_for_retrieval），改写后的问题才拿去检索；
    普通问题原样返回，不加东西。改写调一次 LLM，失败时退回老做法（把上
    一轮用户问题拼在前面）。中文翻英文不在这里做——检索时 retrieve() 内
    部再翻向量检索词，这样 PubMed 路径的 _to_pubmed_query 仍能拿到中文
    原问题做 OR 拓宽。"""
    from .rag import rewrite_query_for_retrieval

    return rewrite_query_for_retrieval(query, history, llm_call=_call_llm)


def _extract_paper_and_figure(query: str):
    """从图表问题里抽论文名和图号。
    图号：第一个 "图 N"；论文：问题开头的拉丁作者名（连续的拉丁词，
    遇到数字/中文就停），去空格、去重音后返回，供 chart_locate 的子串匹配用
    （Di Biase→dibiase、Coupé→coupe，对上文件名里的 dibiase/coupe）。
    抽不到图号返回 (None, None)，调用方退回 retriever。"""
    import unicodedata

    q = query or ""
    m = re.search(r"图\s*(\d+)", q)
    if not m:
        return None, None
    figure_no = m.group(1)
    lead = re.match(r"^[A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+)*", q.strip())
    if not lead:
        return None, figure_no
    norm = unicodedata.normalize("NFKD", lead.group(0)).encode("ascii", "ignore").decode()
    paper = re.sub(r"\s+", "", norm).lower()
    return (paper or None), figure_no


def _retrieve_with_events(query):
    """本地检索的统一派发点：查取消/截止、预留调用预算、发
    tool_started/tool_finished（只带工具名/状态/耗时）。RetrievalError
    原样上抛由调用方按 S1 故障语义处理；取消/预算异常直接穿透。"""
    from .rag import retrieve

    ctx = harness.get_run_context()
    if ctx is not None:
        ctx.reserve_call("tool:local_search")
    _tool_event("tool_started", "local_search", status="running")
    timer = harness.Timer()
    try:
        with harness.node("retriever"):
            chunks = retrieve(query, top_k=10, llm_call=_call_llm)
    except BaseException:
        _tool_event("tool_finished", "local_search", status="error",
                    elapsed_ms=timer.elapsed_ms())
        raise
    _tool_event("tool_finished", "local_search", status="success",
                elapsed_ms=timer.elapsed_ms())
    return chunks


def chart_read_node(state: State):
    """图表题节点：VLM 读图（先过统一权限），没图/被拦截时降级 retriever。
    降级必须进 degradations 轨迹；本地检索本身空库/依赖失败时记
    error_code，终态 error，不伪装拒答。"""
    from .rag import RetrievalError, retrieve

    query = state.get("query", "")
    tool_calls = list(state.get("tool_calls") or [])
    degradations = list(state.get("degradations") or [])
    paper, figure_no = _extract_paper_and_figure(query)
    if paper and figure_no:
        result = _call_tool_for_state(
            state, "chart_read", paper=paper, figure_no=figure_no, question=query)
        tool_calls.append({
            "tool": "chart_read",
            "params": {"paper": paper, "figure_no": figure_no, "question": query},
            "result": result.get("data"), "success": result.get("success", False),
            "error": result.get("error"), "error_code": result.get("error_code"),
            "blocked": bool(result.get("blocked")),
        })
        data = result.get("data") or {}
        if result.get("success") and data.get("available"):
            source = data.get("source") or ""
            page = data.get("page")
            reading = data.get("reading") or ""
            caption = data.get("caption") or ""
            text = f"图注：{caption}\nVLM 读图：{reading}" if caption else reading
            if data.get("downgraded"):
                text += "\n（注意：VLM 读出的部分数字与图注不符，以下数字可能不准）"
                degradations = _degrade({**state, "degradations": degradations},
                                        "vlm_reading_downgraded", tool="chart_read")
            chunk = {"source": source, "page": page, "text": text}
            figure = {"paper": source, "page": page, "figure_no": data.get("figure_no") or figure_no,
                      "image_path": "", "caption": caption}
            from .s3_quality import chart_evidence
            pool = list(state.get("evidence_pool") or [])
            pool.append(chart_evidence(data))
            return {"chunks": [chunk], "tool_calls": tool_calls, "figure": figure,
                    "degradations": degradations, "evidence_pool": pool}
        reason = data.get("reason") or result.get("error") or "VLM 不可用"
        print(f"[chart_read] VLM 不可用（{reason}），退回 retriever")
        degradations = _degrade(
            {**state, "degradations": degradations},
            "chart_read_fallback_to_retriever", reason, tool="chart_read",
            blocked=bool(result.get("blocked")))
    else:
        print("[chart_read] 问题里抽不出论文/图号，退回 retriever")
        degradations = _degrade({**state, "degradations": degradations},
                                "chart_read_fallback_to_retriever",
                                "问题里抽不出论文/图号", tool="chart_read")
    try:
        with harness.node("retriever"):
            chunks = _retrieve_with_events(state.get("retrieval_query") or query)
    except RetrievalError as e:
        tool_calls.append({"tool": "local_search", "params": {"query": query},
                           "result": None, "success": False, "error": str(e),
                           "error_code": e.error_code, "blocked": False})
        degradations = _degrade({**state, "degradations": degradations},
                                e.error_code, e, tool="local_search")
        return {"chunks": [], "tool_calls": tool_calls, "degradations": degradations,
                "error": str(e), "error_code": e.error_code,
                "retrieval_status": e.status}
    tool_calls.append({"tool": "local_search", "params": {"query": query},
                       "result": {"count": len(chunks)}, "success": True,
                       "error": None, "blocked": False})
    return {"chunks": chunks, "tool_calls": tool_calls, "degradations": degradations,
            "retrieval_status": "ok" if chunks else "zero_hit"}


def _gap_refill(state, chunks, tool_calls, degradations,
                dependency_error=False):
    """P1 只补检缺项一次（直检/规划共用）。账本在 state.gap_ledger，
    P2 核查补检共用同一份，不叠加轮数。成功子任务不重执行。"""
    from .p1_retrieval import GapLedger, p1_enabled, refill_missing
    ledger = GapLedger.from_dict(state.get("gap_ledger"))
    if not p1_enabled("gap_refill"):
        return chunks, tool_calls, degradations, ledger.to_dict()
    query = state.get("query", "")
    from .p1_retrieval import parse_question
    parsed = parse_question(query)
    if not parsed["paper_refs"] or not parsed["fields"] \
            or parsed["missing_user_input"] or dependency_error:
        return chunks, tool_calls, degradations, ledger.to_dict()
    try:
        from .rag import resolve_query_documents, retrieve_in_document
        documents = resolve_query_documents(query)
    except Exception as e:
        degradations = _degrade({**state, "degradations": degradations},
                                "gap_refill_unavailable", e)
        return chunks, tool_calls, degradations, ledger.to_dict()

    def search_fn(doc, field, q):
        ctx = harness.get_run_context()
        if ctx is not None:
            ctx.reserve_call("tool:local_search")
        _tool_event("tool_started", "local_search", status="running")
        timer = harness.Timer()
        try:
            with harness.node("retriever"):
                found = retrieve_in_document(doc, field, q)
        except BaseException:
            _tool_event("tool_finished", "local_search", status="error",
                        elapsed_ms=timer.elapsed_ms())
            raise
        _tool_event("tool_finished", "local_search", status="success",
                    elapsed_ms=timer.elapsed_ms())
        tool_calls.append({
            "tool": "local_search",
            "params": {"query": q, "gap_refill": {"doc": doc, "field": field}},
            "result": {"count": len(found)}, "success": True,
            "error": None, "blocked": False})
        return found

    out = refill_missing(query=query, chunks=chunks, documents=documents,
                         search_fn=search_fn, ledger=ledger,
                         dependency_error=dependency_error)
    for item in out["uncovered"]:
        degradations = _degrade(
            {**state, "degradations": degradations},
            "p1_refill_uncovered",
            f"{item.get('doc_id')}|{item.get('field')}:{item.get('reason')}")
    for item in out["skipped"]:
        if item.get("reason") == "ambiguous_document":
            degradations = _degrade(
                {**state, "degradations": degradations},
                "ambiguous_document", "同年多篇无法消歧，补检先行消歧未果")
    return out["chunks"], tool_calls, degradations, out["ledger"].to_dict()


def retriever_node(state: State):
    """本地检索节点：零命中返回空 chunks（可拒答）；空库/依赖失败记
    error_code + degradation，终态 error。每次检索都记 local_search
    tool_call，评测只读本次轨迹。"""
    from .rag import RetrievalError, retrieve

    query = state.get("retrieval_query") or state["query"]
    tool_calls = list(state.get("tool_calls") or [])
    blocked = check_tool_permission("local_search", **_policy_kwargs(state))
    if blocked:
        tool_calls.append({"tool": "local_search", "params": {"query": query},
                           "result": None, "success": False,
                           "error": blocked["error"],
                           "error_code": "tool_forbidden", "blocked": True})
        return {"chunks": [], "tool_calls": tool_calls,
                "degradations": _degrade(state, "tool_blocked", blocked["error"],
                                         tool="local_search"),
                "error": blocked["error"], "error_code": "tool_forbidden",
                "retrieval_status": "blocked"}
    try:
        with harness.node("retriever"):
            chunks = _retrieve_with_events(query)
    except RetrievalError as e:
        tool_calls.append({"tool": "local_search", "params": {"query": query},
                           "result": None, "success": False, "error": str(e),
                           "error_code": e.error_code, "blocked": False})
        return {"chunks": [], "tool_calls": tool_calls,
                "degradations": _degrade(state, e.error_code, e, tool="local_search"),
                "error": str(e), "error_code": e.error_code,
                "retrieval_status": e.status}
    tool_calls.append({"tool": "local_search", "params": {"query": query},
                       "result": {"count": len(chunks)}, "success": True,
                       "error": None, "blocked": False})
    chunks, tool_calls, degradations, gap_ledger = _gap_refill(
        state, chunks, tool_calls, list(state.get("degradations") or []))
    return {"chunks": chunks, "tool_calls": tool_calls,
            "degradations": degradations, "gap_ledger": gap_ledger,
            "retrieval_status": "ok" if chunks else "zero_hit"}


def _call_llm(prompt: str) -> str:
    """有 key 才调 Qwen/DeepSeek（OpenAI 兼容接口），无 key 返回空，由调用方走占位分支。
    Harness（3.4）：每次调用都记耗时和 Token（request_id + 节点 + 耗时 + Token
    的统一日志，节点名来自 harness.node() 上下文，由调用方节点包一层 with
    设定）；HTTP 超时走 LLM_TIMEOUT_SECONDS；累计 Token 超预算时记
    一条告警、降级继续，不掐断。"""
    api_key = get_api_key()
    if not api_key:
        # 未真正发送也记一条（sent=False），与技术故障分开定位
        evidence_trace.record_llm_request(
            [{"role": "user", "content": prompt}], model=LLM_MODEL,
            node=harness.get_node(), sent=False, error="no_api_key")
        return ""
    # S2：每次真实 LLM 派发前查取消/截止并预留调用预算（重试是新派发，
    # 重新检查；总截止不因重试刷新）。取消/超预算以 BaseException 穿透
    # 各节点的 except Exception 降级分支，不再派发新调用。
    ctx = harness.get_run_context()
    if ctx is not None:
        ctx.reserve_call("llm")
    from openai import OpenAI

    # max_retries=0：SDK 默认自动重试会把一次 120 秒读超时放大成多次
    # 串行等待，绕过 harness 的截止/预算语义；重试策略由节点显式决定
    # （如 answerer 超时后缩减上下文重试一次），不在客户端层偷偷发生。
    client = OpenAI(api_key=api_key, base_url=LLM_BASE_URL,
                    timeout=harness.LLM_TIMEOUT_SECONDS, max_retries=0)
    if tracing_enabled():
        # LangSmith 追踪开着时，把这次 LLM 调用也记进 trace（能看到 prompt、
        # 返回、耗时）；langsmith 没装或包不上就用原 client，问答不受影响。
        # 图本身的执行过程（检索→回答→核查）由 LangChain 的追踪自动记，
        # 不用这里操心——只要 LANGSMITH_TRACING=true 且装了 langsmith。
        try:
            from langsmith.wrappers import wrap_openai
            client = wrap_openai(client)
        except Exception:
            pass
    messages = [{"role": "user", "content": prompt}]
    # P0 发送边界：所有拼接/裁剪之后、真正派发之前，从实际请求提取清单
    trace_record = evidence_trace.record_llm_request(
        messages, model=LLM_MODEL, temperature=0, node=harness.get_node())
    timer = harness.Timer()
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0,
        )
    except Exception as e:
        evidence_trace.update_record(
            trace_record, error=f"{type(e).__name__}: {e}"[:200])
        raise
    finally:
        elapsed = timer.elapsed_ms()
    usage = getattr(resp, "usage", None)
    if usage is not None and getattr(usage, "total_tokens", None):
        evidence_trace.update_record(
            trace_record, tokens=usage.total_tokens,
            token_method="provider_usage")
    text = (resp.choices[0].message.content or "").strip()
    tokens = harness.estimate_tokens(prompt) + harness.estimate_tokens(text)
    node = harness.get_node() or "llm"
    budget = harness.get_token_budget()
    if budget is not None and not budget.consume_tokens(tokens):
        harness.log_event(harness.get_request_id(), node,
                          "Token 预算已超，降级继续", elapsed_ms=elapsed, tokens=tokens)
    else:
        harness.log_event(harness.get_request_id(), node,
                          "LLM 调用完成", elapsed_ms=elapsed, tokens=tokens)
    return text


def _is_timeout_error(exc: Exception) -> bool:
    """判断 LLM 调用失败是不是超时（决定要不要缩减上下文重试一次）。
    OpenAI SDK 的 APITimeoutError、httpx 的 TimeoutException、内置
    TimeoutError 都算；普通 API 错误（鉴权/参数/限流）不算——重试
    只会重复付费或重复失败。"""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "timeout" in msg


def _chunk_identity(chunk):
    """证据身份键：chunk_id 优先，否则来源+页+原文（缩句后用 full_text）。"""
    cid = chunk.get("chunk_id") or chunk.get("id")
    if cid:
        return ("id", str(cid))
    return ("loc", str(chunk.get("source")), str(chunk.get("page")),
            str(chunk.get("full_text") or chunk.get("text")))


def answerer_node(state: State):
    from .rag import (apply_context_budget, apply_context_budget_with_report,
                      build_prompt, build_pubmed_prompt,
                      chunk_block, context_budget_chars, pubmed_block)

    # 1.4 压缩：prompt 用的历史不是 state["history"] 原样——历史超限时，
    # 只拼最近 2 轮完整内容 + 摘要（memory.prompt_history），较早轮次在摘要里；
    # 没摘要时原样返回，和原来一模一样。
    if state.get("error_code"):
        return {"draft": f"[系统故障] {state.get('error') or state['error_code']}"}
    prompt_hist = memory.prompt_history(state.get("history") or [], state.get("history_summary") or [])
    pubmed_results = state.get("pubmed_results") or []
    degradations = list(state.get("degradations") or [])
    from .p2_verify import (build_sent_evidence, expected_units, p2_enabled,
                            structured_instruction)
    p2_structured = p2_enabled("structured")
    subtasks = state.get("subtasks") or []
    sent_evidence = []

    def finish_prompt(base, chunks, articles):
        # 每次裁剪和超时重建都必须重新编号、计算缺项，核查也只看这一轮。
        nonlocal sent_evidence
        if p2_enabled():
            sent_evidence = build_sent_evidence(
                chunks, articles, figure=state.get("figure") or None)
        if not p2_structured:
            return base + sub_suffix
        units = expected_units(state["query"], subtasks, sent_evidence,
                               degradations)
        suffix = structured_instruction(
            units, sent_evidence, feedback=state.get("p2_feedback"),
            preserved=state.get("p2_preserved_claims"))
        if state.get("retries", 0) > 0:
            suffix += "\n不要自己编 PMID。" if articles else "\n不要自己编页码。"
        return base + suffix

    if pubmed_results:
        # PubMed 路径：只用 PubMed 返回的文章回答，本地片段不用——两种引用
        # 体系（PubMed PMID / 本地论文 p.页码）不混在一道答案里，核查也只认 PMID
        reminder = PUBMED_RETRY_REMINDER

        def make_prompt(_budget_chars):
            descriptors = [
                evidence_trace.pubmed_descriptor(
                    r, pubmed_block(
                        r, label=f"E{i + 1}" if p2_structured else None),
                    intended=True, rank=i + 1)
                for i, r in enumerate(pubmed_results)]
            base = build_pubmed_prompt(
                state["query"], pubmed_results, history=prompt_hist,
                evidence_labels=p2_structured)
            return finish_prompt(base, [], pubmed_results), descriptors
    elif state["chunks"]:
        reminder = RETRY_REMINDER

        allocation_box = {}

        def make_prompt(budget_chars):
            # P1 组装：合并保留归属后轮流分配直接证据，预算含标签分隔符；
            # 开关关时 apply_context_budget_with_report 走整改前逻辑。
            chunks_for_prompt, allocation = apply_context_budget_with_report(
                list(state["chunks"]), max_chars=budget_chars,
                query=state["query"])
            allocation_box["allocation"] = allocation
            allocation_box["candidate_count"] = len(state["chunks"])
            token_trimmed = set()
            while True:
                base = build_prompt(state["query"], chunks_for_prompt,
                                    history=prompt_hist,
                                    evidence_labels=p2_structured)
                p = finish_prompt(base, chunks_for_prompt, [])
                if (len(chunks_for_prompt) <= 1 or
                        harness.estimate_tokens(p) <= harness.MAX_PROMPT_TOKENS):
                    break
                token_trimmed.add(_chunk_identity(chunks_for_prompt[-1]))
                chunks_for_prompt = chunks_for_prompt[:-1]
            # P0 候选清单：全部候选（合并后）+ 是否送入 + 未送入原因。
            # 送入块用分配后的实际文本（可能缩为最小完整句组），与
            # prompt 逐字一致，发送边界才能定位。
            sent_by_id = {_chunk_identity(c): c for c in chunks_for_prompt}
            sent_index = {_chunk_identity(c): i + 1
                          for i, c in enumerate(chunks_for_prompt)}
            dropped_reasons = {}
            candidates = list(state["chunks"])
            if allocation:
                candidates = allocation.get("merged") or candidates
                dropped_reasons = {d["chunk_id"]: d["reason"]
                                   for d in allocation.get("dropped") or []}
            ranks, counters = {}, {}
            for c in candidates:
                key = c.get("subtask_id") or ""
                counters[key] = counters.get(key, 0) + 1
                ranks[id(c)] = counters[key]
            descriptors = []
            for c in candidates:
                sent_item = sent_by_id.get(_chunk_identity(c))
                intended = sent_item is not None
                reason = None
                if not intended:
                    if _chunk_identity(c) in token_trimmed:
                        reason = "token_budget_trimmed"
                    else:
                        reason = dropped_reasons.get(
                            str(c.get("chunk_id") or c.get("id") or ""),
                            "context_budget_trimmed")
                block_item = sent_item if intended else c
                label = (f"E{sent_index[_chunk_identity(c)]}"
                         if intended and p2_structured else None)
                descriptors.append(evidence_trace.chunk_descriptor(
                    block_item, chunk_block(block_item, label=label),
                    intended=intended,
                    rank=ranks[id(c)], not_sent_reason=reason))
            return p, descriptors
    else:
        return {"draft": REFUSAL, "p2_sent_evidence": []}
    sub_suffix = ""
    if subtasks and not p2_structured:
        # 2.2 汇总缺口修法：规划任务的回答员必须覆盖全部子任务。
        # 原来 prompt 里只有问题和片段，没有子任务清单，回答员可能悄悄漏掉
        # 一个维度/一篇论文，核查还报 verified（引用都是真的、子任务也都有证据，
        # 只是答案里没用上）。这里把子任务清单写进 prompt，要求每个都覆盖、
        # 每个至少引用一次它的证据。
        sub_lines = "\n".join(
            f"- {st.get('task_id', '')}：{st.get('query', '')}"
            for st in subtasks if st.get("query")
        )
        if sub_lines:
            sub_suffix = (
                "\n\n注意：这是一个多步骤任务，答案必须覆盖以下全部子任务，"
                "每个子任务至少引用一次它的证据，不要漏掉任何一个：\n" + sub_lines + "\n"
            )
    if not p2_structured and state.get("retries", 0) > 0:
        # 重答：提醒模型只引用本次提供的依据，上一轮就是引用错了才回来的
        sub_suffix += reminder
    budget = context_budget_chars()
    prompt, descriptors = make_prompt(budget)
    if harness.estimate_tokens(prompt) > harness.MAX_PROMPT_TOKENS:
        harness.log_event(harness.get_request_id(), "answerer",
                          "prompt 仍超 Token 预算，降级继续",
                          tokens=harness.estimate_tokens(prompt))
    if not pubmed_results and budget > 0 and state.get("chunks"):
        allocation = allocation_box.get("allocation") if state["chunks"] else None
        if allocation:
            report = allocation.get("report") or {}
            if report.get("selected_count", 0) < report.get("candidate_count", 0):
                degradations = _degrade(
                    {**state, "degradations": degradations},
                    "context_budget_trimmed",
                    f"证据 {report.get('candidate_count')} 片段压到 "
                    f"{report.get('selected_count')} 片段/"
                    f"{report.get('evidence_chars')} 字符（预算 {budget}，含标签）")
            if allocation.get("uncovered"):
                degradations = _degrade(
                    {**state, "degradations": degradations},
                    "p1_uncovered_fields",
                    "; ".join(
                        f"{u.get('doc_id')}|{u.get('field')}|{u.get('task_id')}:"
                        f"{u.get('reason')}"
                        for u in allocation["uncovered"]))
    route_name = (state.get("route") or {}).get("task_type") or "answerer"
    try:
        with harness.node("answerer"), evidence_trace.pending_evidence(
                descriptors, budget_chars=budget, route=route_name):
            draft = _call_llm(prompt)
    except Exception as e:
        print(f"[answerer] LLM 调用失败：{e}")
        draft = ""
        # 超时有界降级：只重试一次，且本地路径把上下文预算减半重建
        # Prompt（长上下文是超时的已知放大器；原样重试大概率再超时
        # 一次、再付一遍）。非超时错误不重试。重试仍失败走原 error
        # 语义（[待接 LLM] → verifier 判 error，不是 refused/partial）。
        # 回退：MEDEV_ANSWERER_TIMEOUT_RETRY=off 关闭。
        retry_enabled = os.getenv(
            "MEDEV_ANSWERER_TIMEOUT_RETRY", "").strip().lower() not in (
                "off", "0", "false", "no")
        if _is_timeout_error(e) and retry_enabled:
            reduced = max(4000, budget // 2) if budget > 0 else 6000
            retry_prompt, retry_descriptors = make_prompt(reduced)
            degradations = _degrade(
                {**state, "degradations": degradations},
                "answerer_timeout_retry",
                f"首次超时（Prompt {len(prompt)} 字符），"
                f"缩减上下文预算到 {reduced} 字符重试一次"
                f"（Prompt {len(retry_prompt)} 字符）")
            try:
                with harness.node("answerer"), evidence_trace.pending_evidence(
                        retry_descriptors, budget_chars=reduced,
                        route=route_name):
                    draft = _call_llm(retry_prompt)
                prompt = retry_prompt
            except Exception as e2:
                print(f"[answerer] 缩减重试仍失败：{e2}")
                draft = ""
    if not draft:
        # 无 key 或调用失败：不编造答案，明确告诉用户只生成了 prompt
        return {"draft": f"[待接 LLM] 已生成 Prompt（{len(prompt)} 字符），请在 .env 填入 QWEN_API_KEY 或 DEEPSEEK_API_KEY 后重试。",
                "degradations": degradations,
                "p2_sent_evidence": sent_evidence}
    return {"draft": draft, "degradations": degradations,
            "p2_sent_evidence": sent_evidence}


def _append_turn_to_history(state: State, final: str) -> dict:
    """把本轮（一问一答）追加到历史里，供 checkpointer 持久化。
    只在核查员给出最终答案时调（重试时不调，那轮还没定论）。
    历史照样只留最近 6 轮、4000 字（memory.normalize_history 的上限）；
    被截掉的轮次先摘要进 history_summary（调一次 LLM，失败退回规则式），
    再丢——摘要写进 State，不丢信息；短历史不截断、不调 LLM，和原来一样。
    返回 {"history": ..., "history_summary": ...}，调用方用 ** 展开进返回的 state。"""
    history = list(state.get("history") or [])
    history.append({"role": "user", "content": state.get("query", "")})
    history.append({"role": "assistant", "content": final})
    kept, dropped = memory.normalize_history(history)
    with harness.node("memory"):
        new_summary = memory.append_summary(state.get("history_summary") or "", dropped, llm_call=_call_llm)
    return {"history": kept, "history_summary": new_summary}


# ---- 1.5 核查升级：失败归因、部分回答、只重跑失败的子任务 ----

def _norm_text(text: str) -> str:
    """摘要引用比对用的归一：小写、空白折叠。"""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _abstract_windows(pubmed_results: list):
    """从本次 PubMed 返回的每篇文章摘要里切出 40 字的窗口（步长 5），
    返回 [(窗口, pmid)]。草稿里出现任一窗口，就算引用了该篇的摘要。
    摘要太短（<20 字）不切，避免通用短语被当成引用。"""
    windows = []
    for r in pubmed_results or []:
        abstract = _norm_text(r.get("abstract", ""))
        if len(abstract) < 20:
            continue
        pmid = str(r.get("pmid", ""))
        if len(abstract) <= MIN_ABSTRACT_QUOTE:
            windows.append((abstract, pmid))
            continue
        for i in range(0, len(abstract) - MIN_ABSTRACT_QUOTE + 1, 5):
            windows.append((abstract[i:i + MIN_ABSTRACT_QUOTE], pmid))
    return windows


def _abstract_cited_pmids(draft: str, windows) -> set:
    """草稿里原样引用了哪些文章的摘要（按窗口匹配）。"""
    norm_draft = _norm_text(draft)
    return {pmid for w, pmid in windows if w and w in norm_draft}


def _pubmed_refs(draft: str, pubmed_results: list):
    """PubMed 路径的引用提取。返回 (cited_pmids, cited_dois, abstract_pmids)：
    cited_pmids 是 PubMed PMID:xxx 形式的；cited_dois 是 DOI:10.xxx 形式的
    （归一小写）；abstract_pmids 是草稿里原样引用了其摘要文字的文章 PMID。"""
    cited_pmids = set(PMID_RE.findall(draft or ""))
    cited_dois = {d.lower() for d in DOI_RE.findall(draft or "")}
    windows = _abstract_windows(pubmed_results)
    abstract_pmids = _abstract_cited_pmids(draft, windows)
    return cited_pmids, cited_dois, abstract_pmids


def _doi_in_returned(dois: set, pubmed_results: list) -> set:
    """哪些 DOI 出现在本次 PubMed 返回的标题/摘要文字里（即可接受的 DOI）。"""
    text = " ".join(
        _norm_text(f"{r.get('title', '')} {r.get('abstract', '')}")
        for r in pubmed_results or []
    )
    return {d for d in dois if d in text}


def _local_evidence_pool(chunks: list):
    """本地证据池：{(source, page)}，以及 {source} 文件名集合。"""
    cites = set()
    sources = set()
    for c in chunks or []:
        sources.add(str(c.get("source", "未知")))
        cites.add((str(c.get("source", "未知")), str(c.get("page", "?"))))
    return cites, sources


def _parse_evidence_id(eid: str):
    """把子任务的 evidence_id 还原成可核对的形式：
    - "paper.pdf p.3" → ("local", source, page)
    - "38395541"（纯数字）→ ("pmid", pmid)
    - 其他（chart_locate 的文件名）→ ("source", filename)：图注定位工具
      本身成功就是证据（它不产生检索片段，进不了 chunks 池），直接认。"""
    s = str(eid)
    m = re.match(r"^(.*) p\.(\?|\d+)$", s)
    if m:
        return ("local", m.group(1), m.group(2))
    if s.strip().isdigit():
        return ("pmid", s.strip())
    return ("source", s)


def _check_subtasks(subtasks, local_cites, chunk_sources, real_pmids):
    """逐个子任务核查证据。返回 (verified_ids, failures)：
    verified 的条件：status == "completed"，且 evidence_ids 非空、且每条都
    能在证据池里找到（本地 (source, page)、PMID；chart_locate 的文件名直接认）。
    其余（insufficient_evidence / failed / pending / running、或 evidence_ids
    为空、或证据不在池里）→ insufficient_evidence。
    注意：failed / insufficient 的子任务 evidence_ids 本来就是空的（Executor
    只在工具成功时填 evidence_ids），所以“证据不在池里”实际只发生在
    completed 但 evidence 被漏掉的极端情况。"""
    verified = set()
    failures = []
    for st in subtasks or []:
        tid = st.get("task_id", "")
        if st.get("status") != "completed":
            failures.append({"subtask_id": tid, "reason": "insufficient_evidence"})
            continue
        eids = st.get("evidence_ids") or []
        if not eids:
            failures.append({"subtask_id": tid, "reason": "insufficient_evidence"})
            continue
        ok = True
        for eid in eids:
            kind, *rest = _parse_evidence_id(eid)
            if kind == "local":
                if (rest[0], rest[1]) not in local_cites:
                    ok = False
                    break
            elif kind == "pmid":
                if rest[0] not in real_pmids:
                    ok = False
                    break
            # ("source", ...) 是 chart_locate 的文件名：工具成功即证据，直接认
        if ok:
            verified.add(tid)
        else:
            failures.append({"subtask_id": tid, "reason": "insufficient_evidence"})
    return verified, failures


def _verified_evidence_keys(subtasks, verified_ids):
    """已核实子任务的证据键：本地 {(source, page)}、PubMed {pmid}。
    partial 过滤句子时用：只留引用全在这个集合里的句子。"""
    local_keys = set()
    pmid_keys = set()
    by_id = {st.get("task_id"): st for st in subtasks or []}
    for tid in verified_ids:
        for eid in (by_id.get(tid) or {}).get("evidence_ids") or []:
            kind, *rest = _parse_evidence_id(eid)
            if kind == "local":
                local_keys.add((rest[0], rest[1]))
            elif kind == "pmid":
                pmid_keys.add(rest[0])
    return local_keys, pmid_keys


def _filter_partial_draft(draft, verified_local, verified_pmids, is_pubmed, windows):
    """partial 答案只留已核实的部分：按句过滤。
    保留：一句里的引用全在已核实证据集合里（本地 (source, page)；PubMed PMID）。
    DOI/摘要引用无法归属到具体子任务，全局核查已通过就保留。
    没引用的句子没法归属到已核实的子任务，去掉。
    过滤完是空的就原样返回（防御性：能进 partial 说明至少一个子任务已核实，
    而草稿的引用都已通过全局核查，正常到不了这里）。"""
    sentences = [s for s in re.split(r"(?<=[。！？；\n])", draft or "") if s.strip()]
    kept = []
    for s in sentences:
        if is_pubmed:
            pmids = PMID_RE.findall(s)
            if pmids:
                if all(p in verified_pmids for p in pmids):
                    kept.append(s)
                continue
            # 没 PMID：DOI 引用或摘要引用（全局已核查通过）就保留，否则去掉
            norm_s = _norm_text(s)
            if DOI_RE.search(s) or any(w and w in norm_s for w, _ in windows):
                kept.append(s)
        else:
            cites = [(m.group(1), m.group(2)) for m in CITE_RE.finditer(s)]
            if cites and all(c in verified_local for c in cites):
                kept.append(s)
    if not kept:
        return draft
    return "".join(kept)


def _partial_note(failed_subtasks):
    """partial 答案末尾的标注：哪些子任务因证据不足没答（用子任务的 query 点名）。"""
    items = [st.get("query", "") for st in failed_subtasks if st.get("query")]
    if not items:
        return "\n\n【部分回答】部分内容因证据不足，本次未作回答。"
    return "\n\n【部分回答】以下内容因证据不足，本次未作回答：" + "；".join(items)


def _retry_failed_subtasks(state, failed_ids):
    """把失败的子任务重置为 pending（只重跑失败的，通过的不动），retry_count +1。
    返回 (更新后的 subtasks 列表, 被重置的 task_id 列表)。
    retry_count 已用完（>= MAX_SUBTASK_RETRIES）的子任务不重置——它没重试额度了。"""
    out = []
    reset = []
    for st in state.get("subtasks") or []:
        s = dict(st)
        if s.get("task_id") in failed_ids and s.get("retry_count", 0) < MAX_SUBTASK_RETRIES:
            s["status"] = "pending"
            s["retry_count"] = s.get("retry_count", 0) + 1
            reset.append(s.get("task_id"))
        out.append(s)
    return out, reset


def _verification_failed(state: State, reason: str, failures, retry_target="answerer") -> dict:
    """核查失败的统一收尾：记失败归因（verify_failures）；还有重试次数就按
    retry_target 回去（answerer 重答 / executor 只重跑失败的子任务），
    用完就拒答——绝不编造。重试时 answer_status 还没定论（不写），
    最终定论时由 verifier 填 verified / partial / refused / error。
    注意：引用编造/缺失走 answerer（生成问题，重答能修）；子任务证据不足
    走 executor（证据问题，重答修不了，得重新检索）——两类失败的重试去向不同。"""
    print(f"[verifier] {reason}")
    retries = state.get("retries", 0)
    if retries < MAX_RETRIES:
        return {"final": "", "retry": True, "retry_target": retry_target,
                "retries": retries + 1, "verify_failures": failures}
    return {"final": REFUSAL, "answer_status": "refused", "retry": False,
            "retry_target": "", "verify_failures": failures,
            **_append_turn_to_history(state, REFUSAL)}


# 内容拒答判定（R06 类修复）：模型常在拒答句后加解释和引用
# （“根据现有文献无法回答。现有片段仅提到…未提供…[来源：…]。”），
# 旧逻辑只认 draft == REFUSAL 全等，这类正文拒答带真实引用就一路
# 通过引用核查被判 verified。判定按分段做：每段要么是拒答句、要么
# 是“片段缺什么”的说明，全部如此才算整题拒答；只要有一段给出
# 实质内容（哪怕另一段拒答），就不算——那是部分回答，走原有
# verified/partial 逻辑，不能误判成 refused。
_REFUSAL_LACK_RE = re.compile(
    r"无法回答|未提供|未包含|未给出|没有提供|未提及|未报告|未说明|"
    r"仅提到|仅提及|仅说明|仅给出|仅报告|仅出现|仅以|不包含|无相关|没有相关")


def _is_content_refusal(draft: str) -> bool:
    text = (draft or "").strip()
    if not text:
        return False
    if text == REFUSAL:
        return True
    # 去掉引用标记后按行/句分段；子任务标签（S1：、- 患者组：）不算内容
    text = re.sub(r"\[来源：[^\]]*\]", "", text)
    segments = []
    for part in re.split(r"[\n。；;]+", text):
        seg = part.strip(" \t-•·")
        seg = re.sub(r"^(S\d+|子任务\s*\d+)\s*[:：]\s*", "", seg)
        if seg:
            segments.append(seg)
    if not segments:
        return False
    if not any("无法回答" in s for s in segments):
        return False
    return all(_REFUSAL_LACK_RE.search(s) for s in segments)


def _verifier_legacy(state: State):
    """核查员（1.5）：引用存在性 + 子任务证据逐项核查 + 失败归因。
    顺序：终态（拒答/LLM 异常/无证据）→ 引用核查 → 子任务核查 → 定论。
    - 引用编造/缺失是生成问题：回 answerer 重答（提醒只引用本次提供的依据）。
    - 子任务证据不足是证据问题：回 executor 只重跑失败的子任务（通过的不动），
      每个子任务最多重试 1 次（复用 1.2 的 retry_count），整体重试上限 2 次。
    - 预算用完：有已核实的子任务 → partial（只留已核实部分，标出未答部分）；
      一个都没通过 → refused。error（LLM 没调通）与 refused（文献没依据）区分。
    注意：核查只看 draft 引用 vs chunks/pubmed_results，不读 history_summary——
    摘要只是 prompt 里的上下文入口，不是用户原话，不参与引用校验。"""
    draft = state.get("draft", "")
    pubmed_results = state.get("pubmed_results") or []
    chunks = state.get("chunks") or []
    subtasks = state.get("subtasks") or []

    # --- 终态：不用重试 ---
    if state.get("error_code") or draft.startswith("[系统故障]"):
        # 空库/依赖/权限故障：error 终态，不写普通会话历史
        failures = [{"subtask_id": "", "reason": state.get("error_code") or "dependency_error"}]
        return {"final": "系统暂时不可用，请稍后重试。", "answer_status": "error",
                "retry": False, "retry_target": "", "verify_failures": failures,
                "error": state.get("error") or draft,
                "error_code": state.get("error_code") or "dependency_error"}
    if _is_content_refusal(draft):
        # 回答员主动拒答（含拒答句后带解释/引用的写法，R06 类）：
        # 正确收尾，不是失败；正文原样保留，解释对用户有用
        return {"final": draft, "answer_status": "refused", "retry": False,
                "retry_target": "", "verify_failures": [],
                **_append_turn_to_history(state, draft)}
    if draft.startswith("[待接 LLM]"):
        # LLM 没调通：系统异常 error（不是知识不足的 refused），不重试
        failures = [{"subtask_id": "", "reason": "llm_error"}]
        # 缺模型/LLM 故障记 error，且不写普通会话历史
        return {"final": draft, "answer_status": "error", "retry": False,
                "retry_target": "", "verify_failures": failures,
                "error": "LLM 调用失败", "error_code": "llm_error"}
    if not chunks and not pubmed_results:
        # 完全没证据：拒答（回答员这时本来就该返回 REFUSAL；防御性收尾）
        return {"final": REFUSAL, "answer_status": "refused", "retry": False,
                "retry_target": "", "verify_failures": [],
                **_append_turn_to_history(state, REFUSAL)}

    # --- 引用核查（路径不同，规则不同）---
    is_pubmed = bool(pubmed_results)
    if is_pubmed:
        # PubMed 路径：引用接受 PMID、DOI、摘要三种形式，不强制全文页码；
        # 假 PMID、假 DOI、混入本地式引用仍按编造处理。
        real_pmids = {str(r.get("pmid", "")) for r in pubmed_results}
        cited_pmids, cited_dois, abstract_pmids = _pubmed_refs(draft, pubmed_results)
        if list(CITE_RE.finditer(draft)):
            return _verification_failed(
                state, "PubMed 回答里混入了本地式引用",
                [{"subtask_id": "", "reason": "fabricated_citation"}])
        bad_pmids = sorted(cited_pmids - real_pmids)
        if bad_pmids:
            return _verification_failed(
                state, f"引用的 PMID 不在本次 PubMed 返回结果中：{bad_pmids}",
                [{"subtask_id": "", "reason": "fabricated_citation"}])
        bad_dois = sorted(cited_dois - _doi_in_returned(cited_dois, pubmed_results))
        if bad_dois:
            return _verification_failed(
                state, f"引用的 DOI 不在本次 PubMed 返回结果中：{bad_dois}",
                [{"subtask_id": "", "reason": "fabricated_citation"}])
        if not cited_pmids and not cited_dois and not abstract_pmids:
            return _verification_failed(
                state, "回答没有给出引用（PMID/DOI/摘要）",
                [{"subtask_id": "", "reason": "missing_citation"}])
    else:
        # 本地路径：每个 [来源：... p.X] 必须对应一个真实检索片段
        cited = set((m.group(1), m.group(2)) for m in CITE_RE.finditer(draft))
        local_cites, _ = _local_evidence_pool(chunks)
        if not cited:
            return _verification_failed(
                state, "回答没有给出引用",
                [{"subtask_id": "", "reason": "missing_citation"}])
        if not cited.issubset(local_cites):
            bad = sorted(cited - local_cites)
            return _verification_failed(
                state, f"引用不在检索结果中：{bad}",
                [{"subtask_id": "", "reason": "fabricated_citation"}])

    # --- S3.4 数字/图号核查（开关开启时）：句中数字须在被引片段原文中 ---
    from .s3_quality import s3_quality_enabled, verify_draft
    if s3_quality_enabled() and not is_pubmed:
        draft_failures = [f for f in verify_draft(draft, chunks)
                          if f["kind"] in ("number_not_in_evidence",
                                           "figure_mismatch")]
        if draft_failures:
            return _verification_failed(
                state, f"S3 核查未通过：{draft_failures}",
                [{"subtask_id": "", "reason": f["kind"], **f}
                 for f in draft_failures])

    # --- 子任务证据核查（有子任务时才做；简单问答没子任务，引用对了就通过）---
    if not subtasks:
        return {"final": draft, "answer_status": "verified", "retry": False,
                "retry_target": "", "verify_failures": [],
                **_append_turn_to_history(state, draft)}
    local_cites, chunk_sources = _local_evidence_pool(chunks)
    real_pmids = {str(r.get("pmid", "")) for r in pubmed_results}
    verified_ids, sub_failures = _check_subtasks(subtasks, local_cites, chunk_sources, real_pmids)
    if not sub_failures:
        return {"final": draft, "answer_status": "verified", "retry": False,
                "retry_target": "", "verify_failures": [],
                **_append_turn_to_history(state, draft)}

    # 有子任务失败：还能重试就只重跑失败的（通过的不动）；预算用完就定论
    by_id = {st.get("task_id"): st for st in subtasks}
    failed_ids = [f["subtask_id"] for f in sub_failures]
    retryable = [tid for tid in failed_ids
                 if (by_id.get(tid) or {}).get("retry_count", 0) < MAX_SUBTASK_RETRIES]
    if retryable and state.get("retries", 0) < MAX_RETRIES:
        new_subtasks, reset = _retry_failed_subtasks(state, set(retryable))
        print(f"[verifier] 子任务证据不足，只重跑失败的：{reset}")
        return {"final": "", "retry": True, "retry_target": "executor",
                "retries": state.get("retries", 0) + 1,
                "subtasks": new_subtasks, "verify_failures": sub_failures}
    if verified_ids:
        # 部分通过 → partial：只留已核实部分，标出未答的子任务
        failed_sts = [by_id[tid] for tid in failed_ids if tid in by_id]
        verified_local, verified_pmids = _verified_evidence_keys(subtasks, verified_ids)
        windows = _abstract_windows(pubmed_results) if is_pubmed else []
        kept = _filter_partial_draft(draft, verified_local, verified_pmids, is_pubmed, windows)
        final = kept + _partial_note(failed_sts)
        return {"final": final, "answer_status": "partial", "retry": False,
                "retry_target": "", "verify_failures": sub_failures,
                **_append_turn_to_history(state, final)}
    # 一个子任务都没通过：拒答
    return {"final": REFUSAL, "answer_status": "refused", "retry": False,
            "retry_target": "", "verify_failures": sub_failures,
            **_append_turn_to_history(state, REFUSAL)}


def _p2_gap_refill(state, missing_units):
    """P2 缺证据补检：共用 P1 缺项账本，先 try_reserve，同一缺项
    全程只补一次（不叠加轮数）。返回 (chunks, tool_calls, degradations,
    gap_ledger, found_new, searched)。歧义/无文献线索不盲目补检。"""
    from .p1_retrieval import GapLedger
    from .p2_verify import _unit_doc_matches
    ledger = GapLedger.from_dict(state.get("gap_ledger"))
    chunks = list(state.get("chunks") or [])
    tool_calls = list(state.get("tool_calls") or [])
    degradations = list(state.get("degradations") or [])
    targets = []
    for u in missing_units:
        if not u.get("field") or u.get("ambiguous"):
            continue
        doc = u.get("doc_id") or ""
        if not doc and u.get("ref"):
            try:
                from .rag import resolve_query_documents
                docs = {cand["source"] for cand in resolve_query_documents(state["query"])
                        if cand.get("status") == "resolved" and cand.get("source")
                        and _unit_doc_matches(cand["source"], u["ref"])}
                if len(docs) == 1:
                    doc = docs.pop()
            except Exception:
                doc = ""
        if doc:
            targets.append({**u, "doc_id": doc})
    if not targets:
        return chunks, tool_calls, degradations, ledger.to_dict(), False, False
    found_new, searched = False, False
    existing = {_chunk_identity(c) for c in chunks}
    for unit in targets:
        doc, field = unit["doc_id"], unit["field"]
        # P1 按整道问题补过的字段已用掉机会，规划后的任务编号不能重置账本。
        if ledger.key(doc, field) in ledger.entries:
            continue
        if not ledger.try_reserve(doc, field, unit.get("task_id") or "",
                                  phase="P2"):
            continue
        searched = True
        try:
            from .rag import retrieve_in_document
            ctx = harness.get_run_context()
            if ctx is not None:
                ctx.reserve_call("tool:local_search")
            with harness.node("retriever"):
                found = retrieve_in_document(doc, field, state["query"])
        except Exception as e:
            ledger.record_outcome(doc, field, unit.get("task_id") or "",
                                  status="refill_error")
            degradations = _degrade(
                {**state, "degradations": degradations},
                "p2_refill_uncovered", f"{doc}|{field}:refill_error")
            tool_calls.append({
                "tool": "local_search",
                "params": {"query": state["query"],
                           "gap_refill": {"doc": doc, "field": field,
                                          "phase": "P2"}},
                "result": None, "success": False, "error": str(e)[:200],
                "error_code": "refill_error", "blocked": False})
            continue
        tool_calls.append({
            "tool": "local_search",
            "params": {"query": state["query"],
                       "gap_refill": {"doc": doc, "field": field,
                                      "phase": "P2"}},
            "result": {"count": len(found)}, "success": True,
            "error": None, "blocked": False})
        tagged = []
        for rank, c in enumerate(found, start=1):
            item = dict(c)
            if not item.get("attributions"):
                item["attributions"] = [{
                    "task_id": unit.get("task_id") or "", "field": field,
                    "doc_id": doc, "rank": rank, "hit_type": "main",
                    "route": "p2_gap_refill", "objects": []}]
            tagged.append(item)
            if _chunk_identity(item) not in existing:
                found_new = True
                existing.add(_chunk_identity(item))
        chunks = _merge_chunks(chunks, tagged)
        ledger.record_outcome(
            doc, field, unit.get("task_id") or "",
            status="refilled" if tagged else "no_direct_evidence")
        if not tagged:
            degradations = _degrade(
                {**state, "degradations": degradations},
                "p2_refill_uncovered",
                f"{doc}|{field}:refill_no_direct_evidence")
    return (chunks, tool_calls, degradations, ledger.to_dict(),
            found_new, searched)


def _p2_summary(result):
    """对外 trace 摘要：状态分开记录、逐字段结果、纠错与渲染核对。"""
    return {
        "status_detail": result.get("status_detail") or {},
        "field_results": [
            {"label": f.get("label"), "field": f.get("field"),
             "doc_id": f.get("doc_id"), "task_id": f.get("task_id"),
             "status": f.get("status"), "reason": f.get("reason") or ""}
            for f in result.get("field_results") or []],
        "decisions": result.get("decisions") or [],
        "corrections": result.get("corrections") or [],
        "render_check": result.get("render_check") or {},
        "citation_mapping": result.get("citation_mapping") or [],
        "actual_citations": result.get("actual_citations") or [],
        "unverified_additional": result.get(
            "unverified_additional") or [],
        "format_ok": result.get("format_ok"),
        "format_error": result.get("format_error", ""),
        "draft_chars": result.get("draft_chars", 0),
        "declared_missing": result.get("declared_missing") or [],
        "refusal_flag": result.get("refusal_flag"),
    }


def _verifier_p2(state: State):
    """P2 核查：结构化结论逐条核查 -> 局部纠错/补检 -> 渲染终态。

    与旧路径共用终态语义（error/refused 区分、子任务证据门、重试
    上限）；正文只由核查通过结论生成，未核查草稿不原样放行。"""
    from .p1_retrieval import parse_question
    from .p2_verify import build_sent_evidence, p2_enabled, process_draft
    draft = state.get("draft", "")
    pubmed_results = state.get("pubmed_results") or []
    chunks = state.get("chunks") or []
    subtasks = state.get("subtasks") or []
    if state.get("error_code") or draft.startswith("[系统故障]"):
        failures = [{"subtask_id": "",
                     "reason": state.get("error_code")
                     or "dependency_error"}]
        return {"final": "系统暂时不可用，请稍后重试。",
                "answer_status": "error", "retry": False,
                "retry_target": "", "verify_failures": failures,
                "error": state.get("error") or draft,
                "error_code": state.get("error_code")
                or "dependency_error",
                "p2_result": {"status_detail": {
                    "tool_status": "", "evidence_status": "empty",
                    "subtask_complete": None, "final_status": "error",
                    "reason": failures[0]["reason"]},
                    "render_check": {"ok": True}}}
    if draft.startswith("[待接 LLM]"):
        failures = [{"subtask_id": "", "reason": "llm_error"}]
        return {"final": draft, "answer_status": "error", "retry": False,
                "retry_target": "", "verify_failures": failures,
                "error": "LLM 调用失败", "error_code": "llm_error",
                "p2_result": {"status_detail": {
                    "tool_status": "", "evidence_status": "empty",
                    "subtask_complete": None, "final_status": "error",
                    "reason": "llm_error"},
                    "render_check": {"ok": True}}}
    if not chunks and not pubmed_results:
        return {"final": REFUSAL, "answer_status": "refused",
                "retry": False, "retry_target": "", "verify_failures": [],
                "p2_result": {"status_detail": {
                    "tool_status": "success_empty",
                    "evidence_status": "empty", "subtask_complete": None,
                    "final_status": "refused", "reason": "no_evidence"},
                    "render_check": {"ok": True},
                    "actual_citations": []},
                **_append_turn_to_history(state, REFUSAL)}
    sent = state.get("p2_sent_evidence")
    if sent is None:  # 兼容未经过 answerer 的直接调用；空清单不能回退到候选池。
        sent = build_sent_evidence(chunks, pubmed_results,
                                   figure=state.get("figure") or None)
    tool_calls = state.get("tool_calls") or []
    if tool_calls and all(tc.get("success") for tc in tool_calls):
        tool_status = "success" if (chunks or pubmed_results) \
            else "success_empty"
    elif tool_calls:
        tool_status = "partial_failure"
    else:
        tool_status = ""
    parsed_q = parse_question(state.get("query", ""))
    result = process_draft(
        draft, query=state.get("query", ""), subtasks=subtasks, sent=sent,
        tool_status=tool_status,
        missing_user_input=bool(parsed_q["missing_user_input"]),
        degradations=state.get("degradations") or [],
        preserved_claims=state.get("p2_preserved_claims") or [],
        evidence_round=state.get("retries", 0) + 1)
    if evidence_trace.enabled():
        evidence_trace.record_claims([
            {"claim_id": c.get("claim_id"), "task_id": c.get("task_id"),
             "doc_id": c.get("doc_id"),
             "evidence_ids": c.get("verified_evidence_ids"),
             "support_quote": c.get("support_quote") or c.get("quote"),
             "decision": "verified", "evidence_round": c.get("evidence_round")}
            for c in result["claims"] if not c.get("preserved")])
    retries = state.get("retries", 0)
    if parsed_q["missing_user_input"]:
        return {"final": result["final"], "answer_status": "refused",
                "retry": False, "retry_target": "",
                "verify_failures": result["verify_failures"],
                "p2_result": _p2_summary(result),
                **_append_turn_to_history(state, result["final"])}

    missing = result["missing_units"]
    dropped_reasons = {r for d in result["dropped_claims"]
                       for r in d.get("reasons") or []}
    rounds = state.get("p2_correction_rounds", 0)

    def correction(reason):
        return {"final": "", "retry": True, "retry_target": "answerer",
                "retries": retries + 1, "p2_correction_rounds": rounds + 1,
                "p2_preserved_claims": result["claims"],
                "p2_feedback": reason + "。只补未通过项，核对对象、数值、单位与所选编号。",
                "verify_failures": result["verify_failures"],
                "p2_result": _p2_summary(result)}

    # 结构损坏先修一次，不拿同一问题盲目补检，也不把故障记为无证据。
    if result["format_error"]:
        if not rounds and retries < MAX_RETRIES:
            return correction("上次格式无效，请返回完整的紧凑 JSON")
        if result["status"] == "error":
            return {"final": result["final"], "answer_status": "error",
                    "retry": False, "retry_target": "",
                    "error_code": "invalid_structured_response",
                    "error": "回答格式无效",
                    "verify_failures": result["verify_failures"],
                    "p2_result": _p2_summary(result)}
    invalid_citation = dropped_reasons & {
        "fabricated_citation", "missing_citation", "embedded_citation"}
    uncited = (not result["format_ok"] and not result["format_error"]
               and not result.get("refusal_flag") and draft.strip()
               and draft.strip() != REFUSAL)
    if ((invalid_citation or uncited) and retries < MAX_RETRIES and sent
            and not result["format_error"] and (not rounds or not result["claims"])):
        return correction("引用缺失或无效，只用本轮证据编号")

    # 子任务证据门（旧语义）：一个都没通过 -> 只重跑失败子任务或拒答
    if subtasks:
        local_cites, chunk_sources = _local_evidence_pool(chunks)
        real_pmids = {str(r.get("pmid", "")) for r in pubmed_results}
        verified_ids, sub_failures = _check_subtasks(
            subtasks, local_cites, chunk_sources, real_pmids)
        if sub_failures:
            by_id = {st.get("task_id"): st for st in subtasks}
            retryable = [f["subtask_id"] for f in sub_failures
                         if (by_id.get(f["subtask_id"]) or {}).get(
                             "retry_count", 0) < MAX_SUBTASK_RETRIES]
            if retryable and retries < MAX_RETRIES:
                new_subtasks, reset = _retry_failed_subtasks(
                    state, set(retryable))
                print(f"[verifier-p2] 子任务证据不足，只重跑失败的：{reset}")
                completed = {cid for f in result["field_results"]
                             if f["status"] == "answered" and f["task_id"] in verified_ids
                             for cid in f["claim_ids"]}
                return {"final": "", "retry": True,
                        "retry_target": "executor",
                        "retries": retries + 1, "subtasks": new_subtasks,
                        "p2_preserved_claims": [c for c in result["claims"]
                                                if c["claim_id"] in completed],
                        "p2_feedback": "只补答未完成的任务。",
                        "verify_failures": sub_failures,
                        "p2_result": _p2_summary(result)}
            if not verified_ids:
                return {"final": REFUSAL, "answer_status": "refused",
                        "retry": False, "retry_target": "",
                        "verify_failures": sub_failures,
                        "p2_result": _p2_summary(result),
                        **_append_turn_to_history(state, REFUSAL)}
    degradations = list(state.get("degradations") or [])
    gap_ledger = state.get("gap_ledger") or {"entries": {}}
    # 缺证据补检（耗 P1 剩余机会，账本共用只补一次）；找到新证据才
    # 重新组装重答，已支持结论保留沿用原证据 ID
    if missing and result["status"] in ("partial", "refused") \
            and p2_enabled("refill") and not result["format_error"] \
            and not pubmed_results \
            and state.get("p2_refill_rounds", 0) < 1 \
            and retries < MAX_RETRIES:
        (new_chunks, new_tool_calls, degradations, gap_ledger,
         found_new, searched) = _p2_gap_refill(state, missing)
        if found_new:
            feedback = "已补检，仅依据本轮提供的片段补答缺项。"
            return {"final": "", "retry": True, "retry_target": "answerer",
                    "retries": retries + 1, "chunks": new_chunks,
                    "tool_calls": new_tool_calls,
                    "degradations": degradations, "gap_ledger": gap_ledger,
                    "p2_refill_rounds":
                        state.get("p2_refill_rounds", 0) + 1,
                    "p2_preserved_claims": result["claims"],
                    "p2_feedback": feedback,
                    "verify_failures": result["verify_failures"],
                    "p2_result": _p2_summary(result)}
        if searched:
            tool_calls = new_tool_calls
    # 局部重选证据后仍有错误，只重答一次。单纯缺证据或拒答不空转。
    correctable = dropped_reasons & {
        "number_not_in_evidence", "wrong_attribution", "unit_mismatch",
        "qualifier_mismatch", "unrelated_number", "panel_mismatch",
        "figure_mismatch", "direction_mismatch", "relation_mismatch"}
    if (correctable and missing and sent and not rounds and retries < MAX_RETRIES
            and not result["format_error"]
            and result["status"] in ("partial", "refused")):
        return {**correction("、".join(sorted(correctable))),
                "tool_calls": tool_calls, "degradations": degradations,
                "gap_ledger": gap_ledger}
    final = result["final"]
    return {"final": final, "answer_status": result["status"],
            "tool_calls": tool_calls,
            "retry": False, "retry_target": "",
            "verify_failures": result["verify_failures"],
            "degradations": degradations, "gap_ledger": gap_ledger,
            "p2_result": _p2_summary(result),
            **_append_turn_to_history(state, final)}


def verifier_node(state: State):
    """核查员入口：P2 开走逐项核查，MEDEV_P2=off 复现 P1 原流程。"""
    from .p2_verify import p2_enabled
    if p2_enabled():
        return _verifier_p2(state)
    return _verifier_legacy(state)



def _route_after_verifier(state: State) -> str:
    """核查后的走向：通过（verified/partial）就结束；要求重试就按 retry_target
    回去（executor 只重跑失败的子任务，answerer 重答）；否则结束。"""
    if state.get("answer_status") in ("verified", "partial"):
        return "end"
    if state.get("retry"):
        return state.get("retry_target") or "answerer"
    return "end"


def _get_checkpointer_cm():
    """SQLite checkpointer（LangGraph 会话持久化）的上下文管理器，
    用 with 语句进出（开关数据库连接）。
    没有 langgraph-checkpoint-sqlite 包时返回 None，图按原来无
    checkpointer 的方式编译，问答照常、只是不跨重启持久化。
    from_conn_string 在 0.2 和 1.x 里都是 @contextmanager，用法一样；
    连接用 check_same_thread=False，服务进程多线程调 run() 也安全。"""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except Exception as e:
        print(f"[checkpointer] SQLite checkpointer 不可用（{e}），会话不跨重启持久化")
        return None
    try:
        os.makedirs(os.path.dirname(CHECKPOINTS_DB) or ".", exist_ok=True)
        return SqliteSaver.from_conn_string(CHECKPOINTS_DB)
    except Exception as e:
        print(f"[checkpointer] 打开 {CHECKPOINTS_DB} 失败（{e}），会话不跨重启持久化")
        return None


def _restore_history(graph, config) -> List[dict]:
    """从 checkpointer 里恢复上次保存的对话历史（断点续聊）。
    没存过、读失败都返回 []，不影响本次问答。"""
    try:
        snapshot = graph.get_state(config)
    except Exception as e:
        print(f"[checkpointer] 恢复历史失败（{e}），按无历史处理")
        return []
    if not snapshot or not snapshot.values:
        return []
    return snapshot.values.get("history") or []


def _restore_history_summary(graph, config) -> str:
    """从 checkpointer 里恢复上次保存的历史摘要（1.4，和 history 一起存）。
    没存过、读失败都返回 ""——摘要只是 prompt 上下文，没有也能问答。"""
    try:
        snapshot = graph.get_state(config)
    except Exception as e:
        print(f"[checkpointer] 恢复历史摘要失败（{e}），按无摘要处理")
        return ""
    if not snapshot or not snapshot.values:
        return ""
    return snapshot.values.get("history_summary") or ""


# S2 节点阶段事件：节点进入时报进度（只报阶段，不报推理内容）。
_NODE_PROGRESS = {
    "router": "planning", "planner": "planning",
    "executor": "retrieving", "retriever": "retrieving",
    "chart_read": "retrieving", "pubmed": "retrieving",
    "verifier": "verifying",
    # answerer 不单独报：正文 token 必须核查后才发，生成阶段由
    # heartbeat 覆盖，避免客户端误以为已核查正文在流出。
}


def _run_node(name, fn, state):
    """图节点统一包装（图路径与顺序兜底共用）：进入前查取消/截止并发
    阶段事件；返回前再查一次——取消发生在节点执行期间时在这里抛出，
    该节点的 state 更新（含 verifier 追加的历史）不会被 checkpointer
    持久化，迟到结果丢弃。verifier 决定重试时发 retrying。"""
    ctx = harness.get_run_context()
    if ctx is not None:
        ctx.checkpoint(where=f"node:{name}")
        progress = _NODE_PROGRESS.get(name)
        if progress:
            ctx.emit_progress(progress)
    result = fn(state)
    if ctx is not None:
        if name == "verifier" and isinstance(result, dict) and result.get("retry"):
            ctx.emit_progress("retrying", attempt=int(state.get("retries", 0)) + 1)
        ctx.checkpoint(where=f"after:{name}")
    return result


def _wrap_node(name, fn):
    def wrapped(state):
        return _run_node(name, fn, state)
    wrapped.__name__ = getattr(fn, "__name__", name)
    return wrapped


def _build_graph(checkpointer=None):
    from langgraph.graph import StateGraph, END

    graph = StateGraph(State)
    graph.add_node("router", _wrap_node("router", router_node))
    graph.add_node("planner", _wrap_node("planner", planner_node))
    graph.add_node("executor", _wrap_node("executor", executor_node))
    graph.add_node("retriever", _wrap_node("retriever", retriever_node))
    graph.add_node("chart_read", _wrap_node("chart_read", chart_read_node))
    graph.add_node("pubmed", _wrap_node("pubmed", pubmed_node))
    graph.add_node("answerer", _wrap_node("answerer", answerer_node))
    graph.add_node("verifier", _wrap_node("verifier", verifier_node))
    graph.set_entry_point("router")
    # router 之后的分流：vision 分支走 chart_read 节点（VLM 读图，
    # 没图可读时节点内部退回 retriever）；planning 走 planner，外部搜索走 pubmed。
    graph.add_conditional_edges("router", _route_after_router, {
        "planner": "planner",
        "chart_read": "chart_read",
        "pubmed": "pubmed",
        "retriever": "retriever",
    })
    graph.add_edge("planner", "executor")
    # executor 执行完，证据已汇总进 chunks / pubmed_results，直接去回答员；
    # 不再经过 retriever（证据已经由子任务的工具调用拿到，不用再查一遍）。
    graph.add_edge("executor", "answerer")
    graph.add_edge("chart_read", "answerer")
    graph.add_conditional_edges("retriever", _route_after_retriever, {"answerer": "answerer", "pubmed": "pubmed"})
    graph.add_edge("pubmed", "answerer")
    graph.add_edge("answerer", "verifier")
    # 1.5：核查失败的重试有两个去向——引用错回 answerer 重答，子任务证据不足
    # 回 executor 只重跑失败的子任务（retry_target 由 verifier 定）。
    graph.add_conditional_edges("verifier", _route_after_verifier, {"answerer": "answerer", "executor": "executor", "end": END})
    return graph.compile(checkpointer=checkpointer)


def _dedupe_citations(chunks: List[dict]) -> List[dict]:
    """同一论文同一页只显示一次：多个片段可能来自同一页，引用列表按 (source, page) 去重。"""
    seen = set()
    out = []
    for c in chunks:
        key = (str(c.get("source", "未知")), str(c.get("page", "?")))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _dedupe_pubmed_citations(results: List[dict]) -> List[dict]:
    """PubMed 引用列表：按 PMID 去重；每篇只留展示用的字段（来源固定写 PubMed，
    页码没有——PubMed 的引用就是 PMID 本身）。"""
    seen = set()
    out = []
    for r in results:
        pmid = str(r.get("pmid", ""))
        if not pmid or pmid in seen:
            continue
        seen.add(pmid)
        out.append({
            "source": "PubMed",
            "pmid": pmid,
            "title": r.get("title", ""),
            "journal": r.get("journal", ""),
            "year": r.get("year", ""),
        })
    return out


def _actual_citations(answer: str, chunks: list, pubmed_results: list) -> list:
    """正文实际引用：只认 final 正文里出现的引用，候选片段不算引用。
    本地认 [来源：x.pdf p.N]；PubMed 认 PMID / DOI / 摘要原样引用，
    并映射回候选文章的展示字段。顺序按正文出现顺序去重。"""
    answer = answer or ""
    out, seen = [], set()
    chunk_by_key = {}
    for c in chunks or []:
        chunk_by_key.setdefault((str(c.get("source", "未知")), str(c.get("page", "?"))), c)
    for m in CITE_RE.finditer(answer):
        key = (m.group(1), m.group(2))
        if key in seen:
            continue
        seen.add(key)
        cand = chunk_by_key.get(key) or {}
        page = cand.get("page", int(m.group(2)))
        out.append({"source": m.group(1), "page": page})
    if pubmed_results:
        cited_pmids, cited_dois, abstract_pmids = _pubmed_refs(answer, pubmed_results)
        doi_pmids = set()
        if cited_dois:
            for r in pubmed_results:
                text = _norm_text(f"{r.get('title', '')} {r.get('abstract', '')}")
                if any(d in text for d in cited_dois):
                    doi_pmids.add(str(r.get("pmid", "")))
        wanted = cited_pmids | abstract_pmids | doi_pmids
        # 按正文 PMID 出现顺序优先，其余按候选顺序
        ordered = []
        for pmid in PMID_RE.findall(answer):
            if pmid in wanted and pmid not in ordered:
                ordered.append(pmid)
        for r in pubmed_results:
            pmid = str(r.get("pmid", ""))
            if pmid in wanted and pmid not in ordered:
                ordered.append(pmid)
        by_pmid = {str(r.get("pmid", "")): r for r in pubmed_results}
        for pmid in ordered:
            r = by_pmid.get(pmid)
            if r is None:
                out.append({"source": "PubMed", "pmid": pmid})
            else:
                out.append({"source": "PubMed", "pmid": pmid,
                            "title": r.get("title", ""), "journal": r.get("journal", ""),
                            "year": r.get("year", "")})
    return out


def _to_response(result: dict, request_id: str = None, elapsed_ms=None) -> dict:
    """State -> 对外响应。

    citations 兼容字段 = actual_citations（正文实际引用），不再是候选
    片段列表；candidate_chunks/candidate_citations 单独保留候选。
    trace 记录本次 route/tools/retries/degradations/elapsed/request_id，
    评测只读本次轨迹，不为评分重跑路由。
    """
    answer_status = result.get("answer_status") or "refused"
    verified = answer_status == "verified"
    verify_failures = result.get("verify_failures") or []
    chunks = result.get("chunks") or []
    pubmed_results = result.get("pubmed_results") or []
    answer = result.get("final", REFUSAL)
    actual = _actual_citations(answer, chunks, pubmed_results)
    if answer_status in ("refused", "error"):
        # 拒答/故障正文即使残留引用字样也不计实际引用
        actual = []
    candidate_citations = _dedupe_citations(chunks)
    candidate_citations = [{"source": c.get("source"), "page": c.get("page")}
                           for c in candidate_citations]
    if pubmed_results:
        candidate_citations = candidate_citations + _dedupe_pubmed_citations(pubmed_results)
    tool_calls = result.get("tool_calls") or []
    degradations = result.get("degradations") or []
    trace = {
        "request_id": request_id or result.get("request_id") or "",
        "route": result.get("route") or {},
        "tools": [tc.get("tool") for tc in tool_calls if tc.get("tool")],
        "tool_calls": tool_calls,
        "retries": result.get("retries", 0),
        "degradations": degradations,
        "fallbacks": degradations,
        "elapsed_ms": elapsed_ms,
        "elapsed_seconds": (round(elapsed_ms / 1000, 3) if elapsed_ms is not None else None),
        "error_code": result.get("error_code") or "",
        "retrieval_status": result.get("retrieval_status") or "",
        "subtasks": result.get("subtasks") or [],
        "offline": bool(result.get("offline", False)),
        "allowed_tools": result.get("allowed_tools"),
        "forbidden_tools": result.get("forbidden_tools") or [],
    }
    response = {
        "answer": answer,
        "verified": verified,
        "answer_status": answer_status,
        "citations": actual,
        "actual_citations": actual,
        "candidate_citations": candidate_citations,
        "candidate_chunks": chunks,
        "verify_failures": verify_failures,
        "trace": trace,
        "error": result.get("error") or "",
        "error_code": result.get("error_code") or "",
    }
    if result.get("p2_result"):
        trace["p2"] = result["p2_result"]
        if answer_status in ("verified", "partial") and \
                result["p2_result"].get("actual_citations") is not None:
            # 正文与 actual_citations 同源于核查映射（已反向解析核对）
            actual = result["p2_result"]["actual_citations"]
            response_actual = actual
        else:
            response_actual = actual
    else:
        response_actual = actual
    from .s3_quality import (evidence_pool_from_chunks,
                             evidence_pool_from_pubmed, s3_quality_enabled)
    if evidence_trace.enabled():
        records = evidence_trace.annotate_cited(
            evidence_trace.get_records(), actual)
        if records:
            response["evidence_trace"] = {
                "schema_version": evidence_trace.SCHEMA_VERSION,
                "requests": records,
            }
    response["citations"] = response_actual
    response["actual_citations"] = response_actual
    if s3_quality_enabled():
        # 对外只展示实际采用且通过核查的依据（S3.3）
        cited_keys = {(str(c.get("source")), str(c.get("page")))
                      for c in actual if c.get("source") != "PubMed"}
        cited_pmids = {str(c.get("pmid")) for c in actual if c.get("pmid")}
        evidence = [e for e in evidence_pool_from_chunks(chunks)
                    if (str(e["source"]), str(e["page"])) in cited_keys]
        evidence += [e for e in evidence_pool_from_pubmed(pubmed_results)
                     if str(e["pmid"]) in cited_pmids]
        evidence += [e for e in (result.get("evidence_pool") or [])
                     if e.get("source_type") == "chart"]
        response["evidence"] = evidence if answer_status in (
            "verified", "partial") else []
        trace["tool_executions"] = [
            tc["execution"] for tc in tool_calls if tc.get("execution")]
        trace["gaps"] = [f.get("subtask_id") for f in verify_failures
                         if f.get("subtask_id")]
    return response


def _run_sequential(initial: dict) -> dict:
    """LangGraph 不可用时的顺序执行兜底，流程和图里一致（含 Router、PubMed 分支和重试循环）。"""
    state: State = dict(initial)
    state.update(_run_node("router", router_node, state))
    dest = _route_after_router(state)
    if dest == "planner":
        state.update(_run_node("planner", planner_node, state))
        state.update(_run_node("executor", executor_node, state))
    elif dest == "chart_read":
        state.update(_run_node("chart_read", chart_read_node, state))
    elif dest == "pubmed":
        state.update(_run_node("pubmed", pubmed_node, state))
    else:
        state.update(_run_node("retriever", retriever_node, state))
        if _route_after_retriever(state) == "pubmed":
            state.update(_run_node("pubmed", pubmed_node, state))
    while True:
        state.update(_run_node("answerer", answerer_node, state))
        state.update(_run_node("verifier", verifier_node, state))
        if state.get("answer_status") in ("verified", "partial") or not state.get("retry"):
            break
        if state.get("retry_target") == "executor":
            # 子任务证据不足：只重跑失败的子任务，再回回答员重新汇总
            state.update(_run_node("executor", executor_node, state))
    return state


def _run_with_graph(query: str, history=None, use_pubmed: bool = True,
                    offline: bool = False, allowed_tools=None,
                    forbidden_tools=None, request_id: str = None,
                    started_at=None, history_summary=None) -> dict:
    """无持久化的问答路径：建图、invoke。
    S2 回退收窄：先建图（执行前初始化），建图失败且尚未调用任何模型/
    工具时才退回顺序执行；已派发调用后图执行失败直接上抛，绝不从头
    重跑（避免重复调用、重复写入）。取消/截止/预算异常永远上抛。
    1.4：传入的历史超限时，被截掉的轮次先摘要进 history_summary（调一次
    LLM，失败退回规则式），再丢；短历史不截断、不调 LLM，和原来一样。
    history_summary 显式传入时以它为已有摘要（执行层从会话恢复时用）。"""
    graph = None
    try:
        graph = _build_graph()
    except harness.RunControlError:
        raise
    except Exception as e:
        ctx = harness.get_run_context()
        if ctx is not None and ctx.call_count > 0:
            raise
        print(f"[run] LangGraph 不可用，顺序执行：{e}")
    kept, dropped = memory.normalize_history(history)
    with harness.node("memory"):
        summary = memory.append_summary(history_summary or "", dropped,
                                        llm_call=_call_llm)
    history = kept
    retrieval_query = _build_retrieval_query(query, history)
    initial = _initial_state(query, history, summary, retrieval_query,
                             use_pubmed=use_pubmed, offline=offline,
                             allowed_tools=allowed_tools,
                             forbidden_tools=forbidden_tools)
    with tool_permission_context(offline=offline, allowed_tools=allowed_tools,
                                 forbidden_tools=forbidden_tools):
        if graph is not None:
            result = graph.invoke(initial)
        else:
            result = _run_sequential(initial)
    elapsed_ms = ((time.monotonic() - started_at) * 1000
                  if started_at is not None else None)
    return _to_response(result, request_id=request_id, elapsed_ms=elapsed_ms)


def run(query: str, history=None, thread_id=None, use_pubmed: bool = True,
        request_id: str = None, offline: bool = False, allowed_tools=None,
        forbidden_tools=None, run_context=None, history_summary=None) -> dict:
    """问答入口（Harness 包装）：统一运行上下文（S2）全程挂在
    ContextVar 上——request_id、截止时间、调用预算、取消状态、会话
    版本、事件出口都在 run_context 里；不传时新建一份无截止的上下文
    （直调/评测旧行为：不限时，但调用预算与取消检查点照样生效）。
    普通 /ask 与 SSE 由执行层传入同一份上下文、共用一份执行结果。
    offline/allowed_tools/forbidden_tools 是本轮统一工具权限（默认不
    改变普通产品行为；评测显式传 offline=True 并禁用出网工具）。"""
    ctx = run_context
    rid = request_id or (ctx.request_id if ctx is not None else None) \
        or harness.new_request_id()
    if ctx is None:
        ctx = harness.RunContext(rid, session_id=thread_id or "")
    evidence_trace.begin_run(rid)
    budget = ctx.token_budget or harness.TokenBudget()
    ctx.token_budget = budget
    timer = harness.Timer()
    harness.log_event(rid, "run", "问答开始")
    token = harness.set_request_context(rid, budget, run_context=ctx)
    result = {}
    try:
        ctx.checkpoint(where="run:start")
        result = _run_inner(query, history, thread_id, use_pubmed,
                            offline=offline, allowed_tools=allowed_tools,
                            forbidden_tools=forbidden_tools, request_id=rid,
                            started_at=time.monotonic(),
                            history_summary=history_summary)
        ctx.checkpoint(where="run:done")
    finally:
        harness.reset_request_context(token)
        harness.log_event(rid, "run",
                          f"问答结束：{result.get('answer_status', '') if isinstance(result, dict) else ''}",
                          elapsed_ms=timer.elapsed_ms(), tokens=budget.used)
    return result


def _run_inner(query: str, history=None, thread_id=None, use_pubmed: bool = True,
               offline: bool = False, allowed_tools=None, forbidden_tools=None,
               request_id: str = None, started_at=None,
               history_summary=None) -> dict:
    """问答入口。history 可选，不传就是原来的单轮问答；
    传了就是多轮：最近 6 轮进 prompt，追问拼上文去检索。
    thread_id 可选：传了就用 SQLite checkpointer 把这轮对话存下来，
    下次只传 query + thread_id（history 不传）就能接着聊——history
    会从 checkpointer 里恢复；不传就是原来的无状态问答。
    S2 回退收窄：checkpointer 只在执行前初始化失败（还没调用模型/
    工具）时退回无持久化；已派发调用后失败直接上抛，不从头重跑。
    history_summary 显式传入时用它作已有摘要（执行层恢复会话时透传，
    避免 staging 线程读不到 canonical 摘要而丢失长历史压缩结果）。
    use_pubmed：本轮是否允许调 PubMed（默认 True）。评测传 False。"""
    if thread_id:
        cm = _get_checkpointer_cm()
        if cm is not None:
            ctx = harness.get_run_context()
            calls_before = ctx.call_count if ctx is not None else 0
            try:
                with cm as checkpointer:
                    graph = _build_graph(checkpointer)
                    config = {"configurable": {"thread_id": thread_id}}
                    if history is None:
                        # 没传 history：从 checkpointer 里恢复上一轮的（历史 + 摘要一起恢复）
                        history = _restore_history(graph, config)
                        existing_summary = _restore_history_summary(graph, config)
                    elif history_summary is not None:
                        existing_summary = history_summary
                    else:
                        # 传了 history：用传来的，摘要从传入的历史现算（不用库里的）
                        existing_summary = ""
                    kept, dropped = memory.normalize_history(history)
                    with harness.node("memory"):
                        summary = memory.append_summary(existing_summary, dropped,
                                                        llm_call=_call_llm)
                    history = kept
                    retrieval_query = _build_retrieval_query(query, history)
                    initial = _initial_state(
                        query, history, summary, retrieval_query,
                        use_pubmed=use_pubmed, offline=offline,
                        allowed_tools=allowed_tools,
                        forbidden_tools=forbidden_tools)
                    with tool_permission_context(
                            offline=offline, allowed_tools=allowed_tools,
                            forbidden_tools=forbidden_tools):
                        result = graph.invoke(initial, config=config)
                    elapsed_ms = ((time.monotonic() - started_at) * 1000
                                  if started_at is not None else None)
                    return _to_response(result, request_id=request_id,
                                        elapsed_ms=elapsed_ms)
            except harness.RunControlError:
                raise
            except Exception as e:
                if ctx is not None and ctx.call_count > calls_before:
                    # 已调用模型/工具：不得退回无持久化从头再跑
                    raise
                print(f"[run] checkpointer 不可用，退回无持久化：{e}")
    return _run_with_graph(query, history, use_pubmed=use_pubmed, offline=offline,
                           allowed_tools=allowed_tools,
                           forbidden_tools=forbidden_tools,
                           request_id=request_id, started_at=started_at,
                           history_summary=history_summary)
