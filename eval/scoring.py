"""S1 评测器：以题目元数据为主的确定性评分 + B0/B1 离线重算。

新 JSONL schema（协调者约定）：
  id, legacy_id, question, primary_type, answerable,
  required_facts[{id,text,evidence_groups[[{source,page,quote,...}]],
                  units,tolerance}],
  allowed_routes, required_tools, forbidden_tools, refusal_reason,
  similarity_group, source_papers

旧 Markdown 题只走显式标注的 legacy_migration 兼容迁移（题号推断、
次要来源都收在这里并标 metadata_source="legacy_migration"），
不再散落在评测主逻辑里。

评分原则：
- error / partial / refused / verified 互斥；缺记录/无终态记 error，
  error 占总分母。
- 引用分只认正文实际引用（actual_citations 或从 answer 解析），
  candidate_chunks/candidate_citations/旧 citations 候选列表不给分。
- 必答事实内容无法确定性判定时标 needs_review，fully_correct=None，
  不冒充通过。
- 路由/工具/子任务只读本次 trace，禁止为评分重跑路由。
"""
import json
import re
from pathlib import Path

STATUSES = ("verified", "partial", "refused", "error")

# ---- 旧题兼容迁移（显式标注，非主逻辑） ----
# 旧 Markdown 题库没有 allowed_routes/required_facts 元数据，下面两张表
# 只用于把旧题迁移成新 schema 以便 B0/B1 重算；新题必须自带元数据。
LEGACY_SECONDARY_SOURCES = {
    "Q18": [{"file": "2020-pomponio-harmonization-mri-datasets.pdf", "pages": [2, 3]}],
    "Q19": [{"file": "2026-ho-unified-multi-cohort-harmonisation.pdf", "pages": [2]}],
}
LEGACY_ROUTE_MIGRATION = {
    "Q04": ["planning"],
    "Q12": ["planning"],
    "R05": ["external_search"],
}
# 旧图表题（F/FR 前缀）迁移为 vision；仅 legacy_migration 使用。
LEGACY_FIGURE_PREFIXES = ("F", "FR")

BLOCK_RE = re.compile(r"^###\s+(Q\d+|R\d+|FR\d+|F\d+|T\d+)\s*$", re.M)
FIELD_RE = re.compile(r"^(问题|类型|预期答案|预期来源|拒答原因)：(.*)$")
SOURCE_RE = re.compile(r"^(.+\.pdf)\s+p\.(.+)$")
CITE_RE = re.compile(r"(?:\[?来源：)?([^\s\[\]；,：]+\.pdf)\s+p\.(\d+)")
PMID_RE = re.compile(r"PubMed\s*PMID[:：]?\s*(\d+)")
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_sources(source_text: str) -> list:
    """解析旧预期来源文本 -> [{file, pages}]，支持分号多来源。"""
    sources = []
    if not source_text:
        return sources
    for part in re.split(r"[;；]", source_text):
        part = part.strip()
        if not part:
            continue
        m = SOURCE_RE.match(part)
        if m:
            sources.append({
                "file": m.group(1),
                "pages": [int(n) for n in re.findall(r"\d+", m.group(2))],
            })
    return sources


def _legacy_allowed_routes(qid: str) -> list:
    if qid in LEGACY_ROUTE_MIGRATION:
        return list(LEGACY_ROUTE_MIGRATION[qid])
    if qid.startswith(LEGACY_FIGURE_PREFIXES):
        return ["vision"]
    return ["simple"]


def _facts_from_expected_sources(expected_sources, expected_answer=""):
    """旧预期来源 -> required_facts：每个来源一个必答事实，
    该来源的多个页码是 evidence_groups 的备选组（引到任一页即可）。"""
    facts = []
    for i, src in enumerate(expected_sources or [], 1):
        groups = [[{"source": src["file"], "page": page, "quote": ""}]
                  for page in (src.get("pages") or [None])]
        facts.append({
            "id": f"legacy-source-{i}",
            "text": expected_answer or "",
            "evidence_groups": groups,
            "units": "",
            "tolerance": None,
        })
    return facts


def normalize_question(raw: dict) -> dict:
    """把新 JSONL / 旧迁移 dict 归一成统一题目元数据（保留旧字段兼容）。"""
    q = dict(raw or {})
    _raw_keys = set(q)
    qid = str(q.get("id") or q.get("legacy_id") or "")
    q["id"] = qid
    q.setdefault("legacy_id", qid)
    q.setdefault("question", "")
    q.setdefault("primary_type", q.get("type") or "")
    if "answerable" not in q or q["answerable"] is None:
        q["answerable"] = q.get("type") != "应拒答"
    q["answerable"] = bool(q["answerable"])
    q.setdefault("type", "可回答" if q["answerable"] else "应拒答")
    q.setdefault("section", "original")
    q.setdefault("expected_answer", "")
    q.setdefault("expected_source", "")
    q.setdefault("refuse_reason", q.get("refusal_reason") or "")
    q.setdefault("refusal_reason", q.get("refuse_reason") or "")
    q.setdefault("similarity_group", "")
    q.setdefault("source_papers", [])
    q.setdefault("required_tools", [])
    q.setdefault("forbidden_tools", [])
    if "metadata_source" not in q:
        # 无新 schema 标志（primary_type/allowed_routes）但有旧字段的 dict
        # 按旧题迁移处理；新 JSONL 题自带元数据，不走题号推断。
        legacy_like = ("type" in _raw_keys or "expected_source" in _raw_keys) and \
            "primary_type" not in _raw_keys and "allowed_routes" not in _raw_keys
        q["metadata_source"] = "legacy_migration" if legacy_like else "metadata"

    expected_sources = q.get("expected_sources")
    if expected_sources is None:
        expected_sources = parse_sources(q.get("expected_source", ""))
        if q.get("metadata_source") == "legacy_migration":
            for extra in LEGACY_SECONDARY_SOURCES.get(qid, []):
                if extra["file"] not in [s["file"] for s in expected_sources]:
                    expected_sources.append(extra)
    q["expected_sources"] = expected_sources
    if expected_sources:
        q.setdefault("expected_file", expected_sources[0]["file"])
        q.setdefault("expected_pages", expected_sources[0]["pages"])
    else:
        q.setdefault("expected_file", "")
        q.setdefault("expected_pages", [])

    if not q.get("required_facts"):
        q["required_facts"] = _facts_from_expected_sources(
            expected_sources, q.get("expected_answer", ""))
    else:
        facts = []
        for i, fact in enumerate(q["required_facts"], 1):
            f = dict(fact or {})
            f.setdefault("id", f"fact-{i}")
            f.setdefault("text", "")
            f.setdefault("evidence_groups", [])
            f.setdefault("units", "")
            f.setdefault("tolerance", None)
            facts.append(f)
        q["required_facts"] = facts
    if not q.get("allowed_routes"):
        if q.get("metadata_source") == "legacy_migration":
            q["allowed_routes"] = _legacy_allowed_routes(qid)
        else:
            q["allowed_routes"] = []
    if not q["source_papers"]:
        papers = []
        for fact in q["required_facts"]:
            for group in fact.get("evidence_groups") or []:
                for ev in group or []:
                    src = ev.get("source") or ev.get("file")
                    if src and src not in papers:
                        papers.append(src)
        q["source_papers"] = papers
    return q


def parse_legacy_markdown(text: str) -> list:
    """旧 Markdown 题库 -> 新 schema（metadata_source=legacy_migration）。"""
    blocks = [(m.group(1), m.start()) for m in BLOCK_RE.finditer(text or "")]
    questions = []
    for i, (qid, start) in enumerate(blocks):
        end = blocks[i + 1][1] if i + 1 < len(blocks) else len(text)
        fields = {}
        for line in text[start:end].splitlines():
            m = FIELD_RE.match(line.strip())
            if m:
                fields[m.group(1)] = m.group(2).strip()
        qtype = fields.get("类型", "")
        questions.append(normalize_question({
            "id": qid,
            "legacy_id": qid,
            "section": "frozen" if qid.startswith("T") else (
                "figure" if qid.startswith("F") else "original"),
            "question": fields.get("问题", ""),
            "type": qtype,
            "primary_type": qtype,
            "answerable": qtype != "应拒答",
            "expected_answer": fields.get("预期答案", ""),
            "expected_source": fields.get("预期来源", ""),
            "refuse_reason": fields.get("拒答原因", ""),
            "refusal_reason": fields.get("拒答原因", ""),
            "metadata_source": "legacy_migration",
        }))
    return questions


def load_questions(path) -> list:
    """按扩展名加载题库：.jsonl 新 schema，.md 旧兼容迁移。"""
    path = Path(path)
    if path.suffix == ".jsonl":
        questions = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                questions.append(normalize_question(json.loads(line)))
        return questions
    return parse_legacy_markdown(path.read_text(encoding="utf-8"))


def is_refusal(answer: str) -> bool:
    first = re.split(r"[。！？；\n]", (answer or "").strip(), maxsplit=1)[0]
    return "无法回答" in first


def extract_actual_citations(answer: str, result: dict = None) -> list:
    """正文实际引用。result 带 actual_citations 时用它（agent 已按正文
    解析）；否则从 answer 文本解析。旧记录的 citations 是候选列表，
    绝不拿来当实际引用。"""
    result = result or {}
    if isinstance(result.get("actual_citations"), list):
        return [dict(c) for c in result["actual_citations"]]
    out, seen = [], set()
    for m in CITE_RE.finditer(answer or ""):
        key = (m.group(1), int(m.group(2)))
        if key not in seen:
            seen.add(key)
            out.append({"source": key[0], "page": key[1]})
    for pmid in PMID_RE.findall(answer or ""):
        key = ("PubMed", pmid)
        if key not in seen:
            seen.add(key)
            out.append({"source": "PubMed", "pmid": pmid})
    return out


def _citation_key(citation):
    if not isinstance(citation, dict):
        return None
    if citation.get("pmid"):
        return ("PubMed", str(citation["pmid"]))
    source = citation.get("source") or citation.get("file")
    if not source:
        return None
    page = citation.get("page")
    try:
        page = int(page) if page is not None else None
    except (TypeError, ValueError):
        page = None
    return (str(source), page)


def _evidence_key(evidence):
    if not isinstance(evidence, dict):
        return None
    if evidence.get("pmid"):
        return ("PubMed", str(evidence["pmid"]))
    source = evidence.get("source") or evidence.get("file")
    if not source:
        return None
    page = evidence.get("page")
    try:
        page = int(page) if page is not None else None
    except (TypeError, ValueError):
        page = None
    return (str(source), page)


def _key_matches(actual_key, evidence_key):
    if actual_key is None or evidence_key is None:
        return False
    if actual_key[0] != evidence_key[0]:
        return False
    # 证据未指定页码时只对来源；指定了必须页码一致
    return evidence_key[1] is None or actual_key[1] == evidence_key[1]


def _fact_evidence_covered(fact, actual_keys):
    """evidence_groups 是备选组：任一组内全部证据都被正文引用即覆盖。"""
    groups = fact.get("evidence_groups") or []
    if not groups:
        return None
    for group in groups:
        if group and all(
                any(_key_matches(a, _evidence_key(ev)) for a in actual_keys)
                for ev in group):
            return True
    return False


def _numbers(text):
    # 归一化负号：金标准常用 U+2212，答案常用 ASCII '-'，不归一化会把
    # -0.65 与 0.65 判成不同数值（第二复核定向复核 note 4）。
    normalized = (text or "").replace("−", "-").replace("－", "-")
    nums = []
    for tok in _NUMBER_RE.findall(normalized):
        try:
            nums.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return nums


def _parse_tolerance(tolerance):
    """容差可为数值、'exact' 或 '±0.15 (figure reading)' 类字符串。"""
    if isinstance(tolerance, (int, float)):
        return float(tolerance)
    if isinstance(tolerance, str):
        m = re.search(r"±\s*(\d+(?:\.\d+)?)", tolerance)
        if m:
            return float(m.group(1))
    return 0.0


# 单位同义词（S3.4 评分器侧）：B1 Q01/Q07 假阴性——答案写“123,984例”
# “653名”，金标准单位是“次/人”，字面匹配判错。同义词组与线上核查共用
# app.s3_quality.UNIT_SYNONYMS 口径；此处内联避免 eval 依赖 app 包路径。
_UNIT_SYNONYMS = {
    "次": {"次", "例"}, "例": {"例", "次"},
    "人": {"人", "名", "位"}, "名": {"名", "人", "位"},
    "岁": {"岁", "年"}, "年": {"年"},
    "%": {"%", "％", "百分之"}, "天": {"天", "日"},
    "小时": {"小时", "h"},
}

# 定性事实的评价/方向词：事实与答案须同词（不相关≠相关，单独成词）
_QUALITATIVE_TERMS = (
    "不相关", "相关", "很小", "显著", "低估", "高估", "增加", "减少",
    "上升", "下降", "扩大", "缩小", "最早", "最晚", "峰值", "加速",
    "减速", "高于", "低于", "优于", "劣于", "无效", "有效",
)
_QUALITATIVE_STOP_BIGRAMS = {
    "的是", "了的", "在的", "和的", "与的", "对的", "为的", "是的",
    "一个", "一种", "这个", "那个", "进行", "通过", "以及", "或者",
}


def _qualitative_covered(text, answer):
    """定性事实确定性判定（S3.4）：评价/方向词同词 + 主体二元组重合。
    判不了返回 None（needs_review），不冒充通过；明确反向返回 False。
    B1 Q04-F1/Q06-F5 曾因无数值一律 needs_review（人工裁定实质全对）。"""
    ans = answer or ""
    fact_terms = [t for t in _QUALITATIVE_TERMS if t in text]
    # “不相关”包含“相关”：事实是不相关时，答案只有相关（无不）算反向
    if "不相关" in text and "不相关" not in ans and "相关" in ans:
        return False
    if "相关" in text and "不相关" not in text and "不相关" in ans \
            and ans.count("相关") == ans.count("不相关"):
        return False
    bigrams = set()
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for i in range(len(seg) - 1):
            bg = seg[i:i + 2]
            if bg not in _QUALITATIVE_STOP_BIGRAMS:
                bigrams.add(bg)
    hit_bigrams = {b for b in bigrams if b in ans}
    if fact_terms:
        term_hit = any(t in ans for t in fact_terms)
        if term_hit and len(hit_bigrams) >= 2:
            return True
        if not term_hit and len(hit_bigrams) >= max(2, len(bigrams) // 2):
            return None  # 主体对但评价词缺失，人工看
        return None
    # 无评价/方向词的定性事实判不了（主体重合不等于结论一致），needs_review
    return None


def _fact_content_covered(fact, answer):
    """确定性内容判定：事实文本里的数值（排除年份样数值）须在答案中
    容差内出现，units 若给出须出现（同义词口径）。定性事实走
    _qualitative_covered；判不了返回 None（needs_review）。"""
    text = fact.get("text") or ""
    units = (fact.get("units") or "").strip()
    wanted = [n for n in _numbers(text) if not (1900 <= n <= 2099 and float(n).is_integer())]
    if not wanted:
        return _qualitative_covered(text, answer)
    got = _numbers(answer)
    tol = _parse_tolerance(fact.get("tolerance"))
    for w in wanted:
        if not any(abs(g - w) <= max(tol, abs(w) * tol if tol < 1 else 0) for g in got):
            return False
    if units and units != "qualitative":
        # 复合单位（人/岁、%/年）按分量出现判定，同义词算出现
        parts = [u for u in units.split("/") if u]
        for part in parts:
            options = _UNIT_SYNONYMS.get(part, {part})
            if not any(o in (answer or "") for o in options):
                return False
    return True


def _route_labels(route):
    if not isinstance(route, dict) or not route:
        return None
    labels = set()
    if route.get("requires_planning"):
        labels.add("planning")
    if route.get("requires_vision"):
        labels.add("vision")
    if route.get("requires_external_search"):
        labels.add("external_search")
    if not labels:
        labels.add("simple")
    if route.get("task_type") == "complex":
        labels.add("complex")
    return labels


_ROUTE_ALIASES = {
    "local": "simple", "local_search": "simple", "single": "simple",
    "external": "external_search", "pubmed": "external_search",
    "pubmed_search": "external_search", "chart": "vision",
    "chart_read": "vision", "plan": "planning", "planner": "planning",
    "executor": "planning", "retriever": "simple",
}


def _route_correct(allowed_routes, route):
    if not allowed_routes:
        return None
    labels = _route_labels(route)
    if labels is None:
        return None
    for allowed in allowed_routes:
        if isinstance(allowed, dict):
            if all(route.get(k) == v for k, v in allowed.items()):
                return True
        else:
            name = _ROUTE_ALIASES.get(str(allowed), str(allowed))
            if name in labels:
                return True
    return False


def _trace_of(result):
    trace = result.get("trace") if isinstance(result, dict) else None
    return trace if isinstance(trace, dict) else {}


def _terminal_status(question, result):
    """互斥终态。缺记录/无终态/系统故障 -> error。"""
    if not isinstance(result, dict) or not result:
        return "error", "missing_record"
    if result.get("error"):
        return "error", str(result["error"])
    status = result.get("answer_status") or result.get("status") or ""
    if status in STATUSES:
        return status, ""
    answer = result.get("answer") or ""
    if not answer:
        return "error", "missing_terminal_status"
    if "[待接 LLM]" in answer or answer.startswith("[系统故障]"):
        return "error", "llm_or_dependency_error"
    if result.get("refused") or is_refusal(answer):
        return "refused", ""
    if result.get("verified") is True:
        return "verified", ""
    # 有回答但没有终态标记：不能冒充 verified，按无终态 error 计
    return "error", "missing_terminal_status"


def score_record(question: dict, result: dict = None) -> dict:
    """给一题打分。result 是 agent 响应或旧评测记录；只读本次 trace。"""
    q = normalize_question(question)
    result = result if isinstance(result, dict) else {}
    status, error_reason = _terminal_status(q, result)
    answer = result.get("answer") or ""
    trace = _trace_of(result)
    actual = extract_actual_citations(answer, result)
    if status in ("refused", "error"):
        actual = []
    actual_keys = [_citation_key(c) for c in actual]

    fact_scores = []
    for fact in q["required_facts"]:
        evidence_covered = _fact_evidence_covered(fact, actual_keys)
        content_covered = (
            _fact_content_covered(fact, answer)
            if status in ("verified", "partial") else False)
        fact_scores.append({
            "id": fact.get("id"),
            "evidence_covered": evidence_covered,
            "content_covered": content_covered,
            "needs_review": content_covered is None and status in ("verified", "partial"),
        })
    evidence_judged = [f for f in fact_scores if f["evidence_covered"] is not None]
    evidence_covered_n = sum(1 for f in evidence_judged if f["evidence_covered"])
    citation_pair_recall = (
        round(evidence_covered_n / len(evidence_judged), 4) if evidence_judged else None)
    if not evidence_judged:
        citation_status = "none"
    elif evidence_covered_n == len(evidence_judged):
        citation_status = "full"
    elif evidence_covered_n:
        citation_status = "partial"
    else:
        citation_status = "miss"
    # 实际引用配对精确率：正文引用中有多少命中任一必答证据
    all_evidence_keys = [
        _evidence_key(ev)
        for fact in q["required_facts"]
        for group in (fact.get("evidence_groups") or [])
        for ev in (group or [])]
    if actual_keys and all_evidence_keys:
        paired = sum(1 for a in actual_keys
                     if any(_key_matches(a, e) for e in all_evidence_keys))
        citation_pair_precision = round(paired / len(actual_keys), 4)
    else:
        citation_pair_precision = None

    content_values = [f["content_covered"] for f in fact_scores]
    if status not in ("verified", "partial"):
        content_status = "not_answered"
        fact_coverage = 0.0 if fact_scores else None
    elif any(v is False for v in content_values):
        content_status = "failed"
        judged = [v for v in content_values if v is not None]
        fact_coverage = round(sum(1 for v in judged if v) / len(fact_scores), 4) if fact_scores else None
    elif any(v is None for v in content_values) or not fact_scores:
        content_status = "needs_review"
        fact_coverage = None
    else:
        content_status = "covered"
        fact_coverage = 1.0

    refusal_correct = None
    fabrication = False
    if not q["answerable"]:
        refusal_correct = status == "refused"
        fabrication = status in ("verified", "partial")
    elif status == "refused":
        refusal_correct = False

    route = trace.get("route") or result.get("route") or {}
    route_correct = _route_correct(q["allowed_routes"], route)

    tool_calls = trace.get("tool_calls") or result.get("tool_calls") or []
    executed_tools = []
    blocked_tools = []
    for tc in tool_calls:
        if not isinstance(tc, dict) or not tc.get("tool"):
            continue
        if tc.get("blocked"):
            blocked_tools.append(tc["tool"])
        else:
            executed_tools.append(tc["tool"])
    if not tool_calls and trace.get("tools"):
        executed_tools = list(trace["tools"])
    required_tools = list(q["required_tools"] or [])
    forbidden_tools = list(q["forbidden_tools"] or [])
    missing_required_tools = [t for t in required_tools if t not in executed_tools]
    forbidden_executed = [t for t in forbidden_tools if t in executed_tools]
    tool_correct = None
    if required_tools or forbidden_tools:
        if tool_calls or trace.get("tools") is not None:
            tool_correct = not missing_required_tools and not forbidden_executed

    subtasks = trace.get("subtasks") or result.get("subtasks") or []
    verify_failures = result.get("verify_failures") or []
    if subtasks:
        subtask_complete = all(
            st.get("status") == "completed" and bool(st.get("evidence_ids"))
            for st in subtasks if isinstance(st, dict))
        if verify_failures:
            subtask_complete = False
    elif verify_failures:
        subtask_complete = False
    elif "planning" in (_route_labels(route) or set()):
        subtask_complete = None
    else:
        subtask_complete = True

    if status == "error":
        fully_correct = False
    elif not q["answerable"]:
        fully_correct = bool(refusal_correct) and not forbidden_executed
        if route_correct is False or tool_correct is False:
            fully_correct = False
    elif status != "verified":
        fully_correct = False
    elif citation_status not in ("full", "none"):
        fully_correct = False
    elif content_status == "failed" or subtask_complete is False:
        fully_correct = False
    elif route_correct is False or tool_correct is False or forbidden_executed:
        fully_correct = False
    elif content_status == "needs_review" or subtask_complete is None:
        fully_correct = None
    else:
        fully_correct = True

    return {
        "id": q["id"],
        "legacy_id": q["legacy_id"],
        "status": status,
        "error_reason": error_reason,
        "answerable": q["answerable"],
        "actual_citations": actual,
        "citation_status": citation_status,
        "citation_pair_recall": citation_pair_recall,
        "citation_pair_precision": citation_pair_precision,
        "required_facts": fact_scores,
        "fact_coverage": fact_coverage,
        "content_status": content_status,
        "needs_review": content_status == "needs_review",
        "refusal_correct": refusal_correct,
        "fabrication": fabrication,
        "route": route,
        "route_correct": route_correct,
        "executed_tools": executed_tools,
        "blocked_tools": blocked_tools,
        "missing_required_tools": missing_required_tools,
        "forbidden_executed": forbidden_executed,
        "tool_correct": tool_correct,
        "subtask_complete": subtask_complete,
        "fully_correct": fully_correct,
    }


def summarize_scores(scores: list, questions: list = None) -> dict:
    """汇总新指标。分母 = 题目总数（error 在内），缺记录已由调用方补 error。"""
    total = len(questions) if questions is not None else len(scores)
    counts = {s: 0 for s in STATUSES}
    for score in scores:
        if score.get("status") in counts:
            counts[score["status"]] += 1
    # 记录数少于题数时，差额按 error 计入分母
    if sum(counts.values()) < total:
        counts["error"] += total - sum(counts.values())

    def rate(n, d):
        return round(n / d, 4) if d else 0.0

    answerable = [s for s in scores if s.get("answerable")]
    unanswerable = [s for s in scores if not s.get("answerable")]
    citation_judged = [s for s in scores if s.get("citation_pair_recall") is not None]
    route_judged = [s for s in scores if s.get("route_correct") is not None]
    fact_judged = [s for s in scores if s.get("fact_coverage") is not None]
    return {
        "total": total,
        "status_counts": counts,
        "verified_rate": rate(counts["verified"], total),
        "partial_rate": rate(counts["partial"], total),
        "refused_rate": rate(counts["refused"], total),
        "error_rate": rate(counts["error"], total),
        "answerable_total": len(answerable),
        "answerable_verified": sum(1 for s in answerable if s["status"] == "verified"),
        "should_refuse_total": len(unanswerable),
        "should_refuse_correct": sum(1 for s in unanswerable if s.get("refusal_correct")),
        "refusal_accuracy": rate(
            sum(1 for s in unanswerable if s.get("refusal_correct")), len(unanswerable)),
        "fabrication_count": sum(1 for s in scores if s.get("fabrication")),
        "citation_pair_recall": (
            round(sum(s["citation_pair_recall"] for s in citation_judged)
                  / len(citation_judged), 4) if citation_judged else None),
        "citation_full_count": sum(1 for s in scores if s.get("citation_status") == "full"),
        "fact_coverage": (
            round(sum(s["fact_coverage"] for s in fact_judged) / len(fact_judged), 4)
            if fact_judged else None),
        "needs_review_count": sum(1 for s in scores if s.get("needs_review")),
        "route_total": len(route_judged),
        "route_correct": sum(1 for s in route_judged if s["route_correct"]),
        "route_accuracy": rate(
            sum(1 for s in route_judged if s["route_correct"]), len(route_judged)),
        "forbidden_tool_violations": sum(
            len(s.get("forbidden_executed") or []) for s in scores),
        "blocked_tool_attempts": sum(len(s.get("blocked_tools") or []) for s in scores),
        "subtask_incomplete_count": sum(
            1 for s in scores if s.get("subtask_complete") is False),
        "fully_correct_count": sum(1 for s in scores if s.get("fully_correct") is True),
        "fully_correct_rate": rate(
            sum(1 for s in scores if s.get("fully_correct") is True), total),
    }


def _question_from_record(record: dict) -> dict:
    """无题库文件时从旧记录字段迁移题目元数据（B0/B1 重算）。"""
    return normalize_question({
        "id": record.get("id", ""),
        "legacy_id": record.get("legacy_id") or record.get("id", ""),
        "section": record.get("section", "original"),
        "question": record.get("question", ""),
        "type": record.get("type", ""),
        "primary_type": record.get("primary_type") or record.get("type", ""),
        "answerable": record.get("answerable", record.get("type") != "应拒答"),
        "expected_answer": record.get("expected_answer", ""),
        "expected_source": record.get("expected_source", ""),
        "expected_sources": record.get("expected_sources"),
        "required_facts": record.get("required_facts"),
        "allowed_routes": record.get("allowed_routes"),
        "required_tools": record.get("required_tools"),
        "forbidden_tools": record.get("forbidden_tools"),
        "refusal_reason": record.get("refusal_reason") or record.get("refuse_reason", ""),
        "similarity_group": record.get("similarity_group", ""),
        "source_papers": record.get("source_papers"),
        "metadata_source": "legacy_migration",
    })


def recalculate_results(payload, questions: list = None) -> dict:
    """离线重算已有结果 JSON（B0/B1）：不跑 agent、不重跑路由。

    payload 是 {"records": [...], "summary"/"metrics": {...}} 或记录列表。
    questions 给定时按 id/legacy_id 对齐，缺记录记 error；未给定时从
    记录自身字段迁移题目元数据。返回 {metrics, scores, records}，
    records 是原记录加 score 字段。
    """
    if isinstance(payload, dict):
        records = payload.get("records") or []
        old_metrics = payload.get("metrics") or payload.get("summary") or {}
    elif isinstance(payload, list):
        records, old_metrics = payload, {}
    else:
        records, old_metrics = [], {}

    if questions is None:
        questions = [_question_from_record(r) for r in records]
        by_id = {}
        for r in records:
            by_id.setdefault(str(r.get("id", "")), r)
        scores, enriched = [], []
        for q, r in zip(questions, records):
            score = score_record(q, r)
            scores.append(score)
            enriched.append({**r, "score": score})
    else:
        questions = [normalize_question(q) for q in questions]
        by_id = {}
        for r in records:
            for key in (r.get("id"), r.get("legacy_id")):
                if key:
                    by_id.setdefault(str(key), r)
        scores, enriched = [], []
        for q in questions:
            record = by_id.get(str(q["id"])) or by_id.get(str(q["legacy_id"]))
            score = score_record(q, record)
            scores.append(score)
            enriched.append({**(record or {"id": q["id"]}), "score": score})

    metrics = summarize_scores(scores, questions)
    # 保留旧结果里的 store 口径（重算不重新查库）
    for key in ("store_count", "expected_chunk_count", "index_version"):
        if key in old_metrics:
            metrics[key] = old_metrics[key]
    return {"metrics": metrics, "scores": scores, "records": enriched}
