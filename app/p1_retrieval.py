"""P1 检索与上下文：按论文×所问字段取证，固定预算内保留直接证据。

三部分（各自开关，MEDEV_P1=off 全关复现整改前 A）：
- assembly：合并保留全部归属（子问/字段/名次/命中类型/原始位置），
  先轮流分配每组直接证据、再补断句邻接，最终证据区含标签分隔符
  不超过预算；放不下找更短完整句组，半句不当完整证据，未覆盖记原因。
- field_retrieval：解析所问（论文指代/字段/对象/时间/单位/比较），
  作者年份过滤+同年消歧（歧义标记不拼凑），中文原意+英文补充查询，
  作者列表/单位/参考文献降权，断词粘连保留原文与可回指检索文本。
  不重建主索引，只读既有索引与缓存片段。
- gap_refill：只补检缺项一次，与 P2 共用缺项账本（state.gap_ledger）。

保留原模型与回答提示词；运行侧只读用户问题、文献与通用配置，
不读题库/金标准。字段词表是通用文献字段，不针对具体题目。
"""
import os
import re
import unicodedata

# ---- 开关 -----------------------------------------------------------------

_PART_ENV = {
    "assembly": "MEDEV_P1_ASSEMBLY",
    "field_retrieval": "MEDEV_P1_FIELD_RETRIEVAL",
    "gap_refill": "MEDEV_P1_GAP_REFILL",
}
_OFF = ("off", "0", "false", "no")


def p1_enabled(part=None):
    if os.getenv("MEDEV_P1", "").strip().lower() in _OFF:
        return False
    if part is None:
        return True
    return os.getenv(_PART_ENV[part], "").strip().lower() not in _OFF


def switch_status():
    return {part: p1_enabled(part) for part in _PART_ENV}


# ---- 通用字段词表 ----------------------------------------------------------
# field -> (中文问法模式, 英文检索词, 正文直接证据词)
# 泛化词（模型/方法）只在用户确实问方法时才是字段；问样本/年龄/结局时
# 不让它覆盖所问字段（见 parse_question 的意图保护）。

FIELDS = {
    "sample_size": (
        r"样本量|样本数|多少[人名例]|纳入多少|共多少|人数|受试者数|扫描数|多少.*扫描|sample size|how many (?:participants|subjects|scans)",
        ["participants", "subjects", "sample", "included", "scans", "individuals"],
        ["participant", "subject", "individual", "included", "sample", "scan",
         "受试者", "参与者", "纳入", "样本"]),
    "age": (
        r"年龄|几岁|岁数|\bage\b|years old",
        ["age", "years", "aged", "mean age"],
        ["age", "aged", "years old", "年龄", "岁"]),
    "sex": (
        r"性别|男女|男性|女性|\bsex\b|\bgender\b|male|female",
        ["sex", "male", "female", "gender"],
        ["male", "female", "sex", "gender", "男性", "女性"]),
    "cohort": (
        r"哪些队列|什么队列|队列是|数据集|人群特征|研究对象|\bcohorts?\b|\bdatasets?\b|\bpopulation\b",
        ["cohort", "datasets", "dataset", "population", "participants"],
        ["cohort", "dataset", "population", "队列", "数据集"]),
    "followup": (
        r"随访|纵向设计|纵向随访|时长|持续多久|follow-?up|longitudinal design|duration",
        ["follow-up", "longitudinal", "years", "duration", "visits"],
        ["follow-up", "follow up", "longitudinal", "visit", "随访", "纵向"]),
    "outcome": (
        r"结局|结果变量|预测变量|协变量|暴露|变量|\boutcomes?\b|\bpredictors?\b|\bcovariates?\b|\bexposure\b",
        ["outcome", "predictors", "covariates", "variables"],
        ["outcome", "predictor", "covariate", "variable", "结局", "变量"]),
    "method": (
        r"模型|算法|方法|建模|统计|\bmodels?\b|\balgorithms?\b|\bmethods?\b|\bregression\b",
        ["model", "algorithms", "algorithm", "regression", "method"],
        ["model", "algorithm", "regression", "method", "模型", "方法"]),
    "result": (
        r"结果(?!变量)|发现|准确率|性能|峰值|变化率|\bresults?\b|\bfindings?\b|\baccuracy\b|\bperformance\b|\bpeak\b",
        ["results", "findings", "accuracy", "performance"],
        ["result", "finding", "accuracy", "performance", "结果", "发现"]),
    "limitation": (
        r"局限|偏倚|限制|\blimitations?\b|\bbias\b",
        ["limitations", "bias", "generalisability"],
        ["limitation", "bias", "局限", "偏倚"]),
    "figure": (
        r"图\s*\d|表\s*\d|figure\s*\d|table\s*\d|图注|表注",
        ["figure", "table", "caption"],
        ["figure", "fig.", "table", "图", "表"]),
    "authors": (
        r"作者|谁写的|通讯作者|author",
        ["authors", "corresponding author"],
        ["author", "作者"]),
    "affiliation": (
        r"单位|机构|affiliation|institution|university",
        ["affiliation", "department", "university"],
        ["affiliation", "department", "university", "单位"]),
    "references": (
        r"参考文献|引用了哪些|reference",
        ["references"],
        ["references", "参考文献"]),
}

# 直接证据判定要排除的版面（用户明确问这些字段时除外）
_NON_DIRECT_SECTIONS = ("author_list", "affiliation", "references")
_SECTION_ASKED_FIELD = {"author_list": "authors", "affiliation": "affiliation",
                        "references": "references"}


def field_terms(field):
    spec = FIELDS.get(field or "")
    return list(spec[2]) if spec else []


def field_query_terms(field):
    spec = FIELDS.get(field or "")
    return list(spec[1]) if spec else []


# ---- 版面分类 --------------------------------------------------------------

_AFFIL_RE = re.compile(
    r"\b(department of|university|institute of|hospital|corresponding author|"
    r"e-?mail|affiliation)\b|@[\w.-]+\.\w+", re.I)
_REF_RE = re.compile(r"^\s*(references|bibliography|参考文献)\b", re.I | re.M)
_AUTHOR_LINE_RE = re.compile(
    r"^([A-Z][a-zÀ-ÿ'’-]+(?:\s+[A-Z]\.?){0,2}(?:,\s*|\s+and\s+|\s*&\s*)){2,}")


def classify_section(chunk):
    """片段版面：caption/table_header/abstract/author_list/affiliation/
    references/body。只用于直接证据判定与降权，不改原文。"""
    text = (chunk.get("text") or "").strip()
    if chunk.get("type") == "caption":
        return "caption"
    head = text[:400]
    if _REF_RE.search(head):
        return "references"
    if re.match(r"(?i)(table|figure|fig\.)\s*\d+[.:]", head):
        return "table_header" if head.lower().startswith("table") else "caption"
    if re.match(r"(?i)(abstract|摘要)\b", head):
        return "abstract"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and _AUTHOR_LINE_RE.match(lines[0]) and _AFFIL_RE.search(head):
        return "author_list"
    if _AFFIL_RE.search(head) and not re.search(r"\d", head.replace(
            "Department", "")) and len(text) < 1200:
        # 纯单位/通讯信息块（无数值事实）
        if not re.search(r"(?i)participant|subject|cohort|included|age", text):
            return "affiliation"
    if _AFFIL_RE.search(head) and re.search(
            r"(?i)corresponding author|e-?mail", head) and \
            not re.search(r"(?i)abstract|methods|results", head):
        return "author_list"
    return "body"


def _section_direct_ok(section, field):
    if section not in _NON_DIRECT_SECTIONS:
        return True
    return _SECTION_ASKED_FIELD.get(section) == field


# ---- 断词/粘连：保留原文 + 可回指检索文本 -----------------------------------

def searchable_text(text):
    """可回指检索文本：原文保留，另附修复形（连字符断词、异常空格、
    连字、相邻短碎片拼接），供字段检索匹配；引用仍指原文片段。"""
    original = text or ""
    repaired = unicodedata.normalize("NFKC", original)
    repaired = repaired.replace("ﬁ", "fi").replace("ﬂ", "fl")
    repaired = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", repaired)
    repaired = re.sub(r"([A-Za-z])-\s+([a-z]{2,})", r"\1\2", repaired)
    repaired = re.sub(r"\s+", " ", repaired)
    # 粘连/断词的拼接形：相邻词两两拼接成附加 token（如 norma tive）
    words = re.findall(r"[A-Za-z]{2,}", repaired.lower())
    glued = " ".join(a + b for a, b in zip(words, words[1:]))
    return (original + "\n" + repaired + "\n" + glued).lower()


def _term_in(term, lowered_text):
    term = term.lower()
    if re.fullmatch(r"[a-z][a-z-]*", term):
        return bool(re.search(r"\b" + re.escape(term) + r"\b", lowered_text))
    return term in lowered_text


# ---- 句子组 ----------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+(?=[A-Z0-9\"“\u4e00-\u9fff])")
_TERMINAL_RE = re.compile(r"[.!?。！？:：)）\]]\s*$")


def split_sentences(text):
    """切句并保留表头/图注行作为独立单元。半句（无终止标点）单独标出，
    调用方不得把半句当完整证据。"""
    units = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"(?i)(table|figure|fig\.)\s*\d+", line) or "|" in line:
            units.append(line)
            continue
        for part in _SENT_SPLIT_RE.split(line):
            part = part.strip()
            if part:
                units.append(part)
    return units


def _is_complete_unit(unit):
    if "|" in unit:  # 表格行
        return True
    if re.match(r"(?i)(table|figure|fig\.)\s*\d+", unit):
        return True
    return bool(_TERMINAL_RE.search(unit))


def minimal_sentence_group(text, terms, objects=None):
    """能直接支持所问字段的最小完整句组：命中字段词（及对象）的完整句，
    保留表头/图注行与紧随的限定句（only/however/仅/但）。找不到完整句
    返回 None（半句不当完整证据）。"""
    units = split_sentences(text)
    if not units:
        return None
    terms = [t.lower() for t in (terms or []) if t]
    objects = [o.lower() for o in (objects or []) if o]
    headers = [u for u in units
               if re.match(r"(?i)(table|figure|fig\.)\s*\d+", u) or "|" in u]
    best = None
    for i, unit in enumerate(units):
        if not _is_complete_unit(unit) or "|" in unit or \
                re.match(r"(?i)(table|figure|fig\.)\s*\d+", unit):
            continue
        low = unit.lower()
        if terms and not any(_term_in(t, low) for t in terms):
            continue
        if objects and not any(_term_in(o, low) for o in objects):
            continue
        group = [unit]
        # 紧随限定句一并保留（条件/例外不能丢）
        if i + 1 < len(units) and re.search(
                r"(?i)\b(only|however|limited to|except)\b|仅|但是|但限", units[i + 1]) \
                and _is_complete_unit(units[i + 1]):
            group.append(units[i + 1])
        if headers:
            rows = [u for u in units if "|" in u and re.search(r"\d", u)][:3]
            cand = "\n".join(headers[:2] + rows + group)
        else:
            cand = " ".join(group)
        if best is None or len(cand) < len(best):
            best = cand
    if best is None and headers and terms:
        # 表格型证据：表头+含字段/数值的数据行
        rows = [u for u in units if "|" in u and re.search(r"\d", u)]
        if rows and any(_term_in(t, " ".join(headers + rows).lower())
                        for t in terms):
            return "\n".join(headers[:3] + rows[:3])
    return best


def _ends_incomplete(text):
    units = split_sentences(text)
    return bool(units) and not _is_complete_unit(units[-1])


def _starts_incomplete(text):
    t = (text or "").lstrip()
    return bool(t) and (t[0].islower() or t[0] in ",;:，。；：")


# ---- 合并保留全部归属 --------------------------------------------------------

def _chunk_key(chunk):
    cid = chunk.get("chunk_id") or chunk.get("id")
    if cid:
        return ("id", str(chunk.get("doc_version") or chunk.get("source") or ""),
                str(cid))
    return ("loc", str(chunk.get("source") or ""), str(chunk.get("page")),
            str(chunk.get("chunk_start", 0)),
            re.sub(r"\s+", " ", (chunk.get("text") or "").strip().lower())[:200])


def _norm_content(text):
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _synth_attribution(chunk, rank):
    return {
        "task_id": chunk.get("subtask_id") or "",
        "field": chunk.get("field") or "",
        "doc_id": chunk.get("source") or "",
        "rank": chunk.get("rank") or rank,
        "hit_type": "adjacent" if chunk.get("adjacent") else "main",
        "route": chunk.get("route") or "",
    }


def merge_evidence(chunks):
    """按文档版本+片段 ID 合并；相同内容（同篇）合并展示。
    每段保留所有子问/字段/名次/命中类型与全部原始位置；任一路主命中
    不因先作邻接出现而降级。输出顺序与到达顺序无关（确定性排序）。"""
    groups = {}
    order_counters = {}
    for chunk in chunks or []:
        c = dict(chunk)
        atts = [dict(a) for a in (c.get("attributions") or [])]
        if not atts:
            task = c.get("subtask_id") or ""
            order_counters[task] = order_counters.get(task, 0) + 1
            atts = [_synth_attribution(c, order_counters[task])]
        for a in atts:
            a.setdefault("task_id", c.get("subtask_id") or "")
            a.setdefault("field", c.get("field") or "")
            a.setdefault("doc_id", c.get("source") or "")
            a.setdefault("rank", 999)
            a.setdefault("hit_type",
                         "adjacent" if c.get("adjacent") else "main")
            a.setdefault("route", "")
        c["attributions"] = atts
        key = _chunk_key(c)
        content_key = (str(c.get("source") or ""), _norm_content(c.get("text")))
        target = None
        for existing_key, existing in groups.items():
            if existing_key == key or (
                    content_key[1] and existing["_content_key"] == content_key):
                target = existing
                break
        location = {"source": c.get("source"), "page": c.get("page"),
                    "chunk_id": c.get("chunk_id") or c.get("id"),
                    "chunk_start": c.get("chunk_start", 0),
                    "doc_version": c.get("doc_version") or "unknown"}
        if target is None:
            c["_content_key"] = content_key
            c["locations"] = [location]
            groups[key] = c
        else:
            seen = {(a.get("task_id"), a.get("field"), a.get("doc_id"),
                     a.get("rank"), a.get("hit_type"), a.get("route"),
                     a.get("adjacent_to")) for a in target["attributions"]}
            for a in atts:
                sig = (a.get("task_id"), a.get("field"), a.get("doc_id"),
                       a.get("rank"), a.get("hit_type"), a.get("route"),
                       a.get("adjacent_to"))
                if sig not in seen:
                    target["attributions"].append(a)
                    seen.add(sig)
            if location not in target["locations"]:
                target["locations"].append(location)
            # 代表片段取确定性最小位置（页、chunk_start、chunk_id）
            def loc_sig(x):
                return (x.get("page") if isinstance(x.get("page"), int) else 9999,
                        x.get("chunk_start") or 0, str(x.get("chunk_id") or ""))
            if loc_sig(location) < loc_sig({
                    "page": target.get("page"),
                    "chunk_start": target.get("chunk_start", 0),
                    "chunk_id": target.get("chunk_id") or target.get("id")}):
                keep_atts, keep_locs = target["attributions"], target["locations"]
                keep_content = target["_content_key"]
                target.update(c)
                target["attributions"], target["locations"] = keep_atts, keep_locs
                target["_content_key"] = keep_content
    out = []
    for c in groups.values():
        c = dict(c)
        c.pop("_content_key", None)
        c["attributions"] = sorted(
            c["attributions"],
            key=lambda a: (str(a.get("task_id")), str(a.get("field")),
                           str(a.get("doc_id")), a.get("rank") or 999,
                           str(a.get("hit_type")), str(a.get("route"))))
        c["locations"] = sorted(
            c["locations"],
            key=lambda loc: (str(loc.get("source")),
                             loc.get("page") if isinstance(loc.get("page"), int) else 9999,
                             loc.get("chunk_start") or 0,
                             str(loc.get("chunk_id") or "")))
        hit = "main" if any(a.get("hit_type") == "main"
                            for a in c["attributions"]) else "adjacent"
        c["hit_type"] = hit
        if hit == "adjacent":
            c["adjacent"] = True
        else:
            c.pop("adjacent", None)
        task_ids = sorted({a["task_id"] for a in c["attributions"]
                           if a.get("task_id")})
        c["subtask_ids"] = task_ids
        if len(task_ids) == 1:
            c["subtask_id"] = task_ids[0]
        elif task_ids:
            c["subtask_id"] = task_ids[0]
        fields = sorted({a["field"] for a in c["attributions"] if a.get("field")})
        if fields:
            c["fields"] = fields
        out.append(c)

    def sort_key(c):
        best_rank = min((a.get("rank") or 999 for a in c["attributions"]),
                        default=999)
        return (best_rank, str(c.get("source") or ""),
                c.get("page") if isinstance(c.get("page"), int) else 9999,
                c.get("chunk_start") or 0,
                str(c.get("chunk_id") or c.get("id") or ""))

    return sorted(out, key=sort_key)


# ---- 预算分配：先直接证据，再补上下文 ---------------------------------------

def evidence_block_cost(chunk, text=None):
    """最终证据区成本：正文 + 引用标签 + 分隔符（与 rag.chunk_block 一致）。"""
    body = chunk.get("text") or "" if text is None else text
    label = f"[来源：{chunk.get('source', '未知')} p.{chunk.get('page', '?')}]"
    return len(body) + 1 + len(label) + 2  # 换行 + 块间分隔


def _direct_status(chunk, attribution):
    """(is_direct, reason)：版面/字段词/对象三关。错页同数、同页错段、
    错误队列都不能标作已支持——字段或对象对不上即非直接。"""
    field = attribution.get("field") or ""
    section = classify_section(chunk)
    if not _section_direct_ok(section, field):
        return False, "only_non_direct_section"
    text_low = searchable_text(chunk.get("text") or "")
    objects = attribution.get("objects") or []
    if objects and not any(_term_in(o, text_low) for o in objects):
        # 只有明确写了其他队列/数据集才算对象错配；目标文献内没复述
        # 队列名的样本句仍可直接支持（文献已过滤）
        named_cohorts = re.findall(
            r"([a-z][a-z0-9-]*)\s+(?:cohort|dataset)\b", text_low)
        named_cohorts += re.findall(r"([\u4e00-\u9fff]{2,8})队列",
                                    chunk.get("text") or "")
        if named_cohorts:
            return False, "object_mismatch"
    terms = field_terms(field)
    if terms and not any(_term_in(t, text_low) for t in terms):
        return False, "field_mismatch"
    compact = re.sub(r"\s+", "", text_low)
    if field == "sample_size" and not re.search(
            r"\d[\d,]*(?:participants?|subjects?|individuals?|scans?|"
            r"人|名|例)|(?:participants?|subjects?|sample|受试者|样本)"
            r"[^.。]{0,40}\d", compact):
        return False, "field_mismatch"
    if field == "age" and not re.search(
            r"\d+(?:\.\d+)?(?:years?|岁)|(?:mean)?age(?:was|is|of|:|=)?\d|"
            r"年龄(?:为|是|:|：)?\d", compact):
        return False, "field_mismatch"
    return True, ""


def allocate_evidence(chunks, budget_chars=12000, expected_groups=None):
    """合并后按 (子问,字段,文献) 组轮流分配直接证据，再补断句邻接。

    expected_groups: [(task_id, field, doc_id)] 应覆盖组（无候选也记
    未覆盖原因）。返回 selected/uncovered/dropped/report。
    预算含标签分隔符，绝不超；放不下先试更短完整句组、再试组内下一
    候选；仍放不下记 budget_exhausted。半句不当完整证据。"""
    merged = merge_evidence(chunks)
    groups = {}
    for c in merged:
        for a in c["attributions"]:
            gkey = (a.get("task_id") or "", a.get("field") or "",
                    a.get("group_id") or a.get("doc_id")
                    or c.get("source") or "")
            groups.setdefault(gkey, []).append((c, a))
    for gkey in expected_groups or []:
        groups.setdefault(tuple(gkey), [])
    group_keys = sorted(groups)

    # 每组直接候选（确定性排序：名次、成本、位置）
    direct = {}
    group_reasons = {}
    for gkey in group_keys:
        cands, reasons = [], []
        seen_ids = set()
        for c, a in groups[gkey]:
            cid = id(c)
            if a.get("hit_type") != "main":
                continue
            ok, reason = _direct_status(c, a)
            if ok:
                if cid not in seen_ids:
                    cands.append((a.get("rank") or 999, c, a))
                    seen_ids.add(cid)
            else:
                reasons.append(reason)
        cands.sort(key=lambda x: (x[0], evidence_block_cost(x[1]),
                                  str(x[1].get("source") or ""),
                                  x[1].get("page") if isinstance(x[1].get("page"), int) else 9999,
                                  str(x[1].get("chunk_id") or "")))
        direct[gkey] = cands
        if not cands:
            if not groups[gkey]:
                group_reasons[gkey] = "no_candidate"
            elif reasons:
                # 优先级：对象错 > 版面非直接 > 字段不符
                for pref in ("object_mismatch", "only_non_direct_section",
                             "field_mismatch"):
                    if pref in reasons:
                        group_reasons[gkey] = pref
                        break
            else:
                group_reasons[gkey] = "no_direct_candidate"

    selected = []
    selected_ids = set()
    covered = set()
    used = 0
    dropped = {}

    def try_select(chunk, attribution):
        """装入（必要时缩为最小完整句组）。返回 True/False。"""
        nonlocal used
        if id(chunk) in selected_ids:
            return True
        cost = evidence_block_cost(chunk)
        text = chunk.get("text") or ""
        shrunk = None
        if used + cost > budget_chars:
            terms = field_terms(attribution.get("field") or "")
            shrunk = minimal_sentence_group(
                text, terms, attribution.get("objects") or [])
            if shrunk and len(shrunk) < len(text):
                cost = evidence_block_cost(chunk, shrunk)
            else:
                shrunk = None
            if used + cost > budget_chars:
                return False
        item = dict(chunk)
        if shrunk:
            item["full_text"] = text
            item["text"] = shrunk
            item["evidence_text_shrunk"] = True
        item["sent_cost"] = cost
        selected.append(item)
        selected_ids.add(id(chunk))
        used += cost
        return True

    # 轮流分配：每轮每组取一条直接证据，跨篇双侧先到
    max_rounds = max((len(v) for v in direct.values()), default=0)
    for rnd in range(max_rounds):
        # 轮内按候选名次优先：各组第 1 名先于任何组的第 2 名，
        # 分组粒度（子问/字段/文献）不影响双侧锚点先到
        round_groups = sorted(
            group_keys,
            key=lambda g: (direct[g][rnd][0] if rnd < len(direct[g]) else 999,
                           g))
        for gkey in round_groups:
            cands = direct[gkey]
            if rnd >= len(cands):
                continue
            # 本轮候选装不下时试组内后续更短候选（同轮内）
            placed = False
            for rank, c, a in cands[rnd:]:
                if id(c) in selected_ids:
                    placed = True
                    break
                if try_select(c, a):
                    placed = True
                    break
            if placed:
                covered.add(gkey)
            elif gkey not in covered:
                group_reasons.setdefault(gkey, "budget_exhausted")
    # 已选段同时覆盖其全部归属组
    for item in selected:
        for a in item["attributions"]:
            if a.get("hit_type") == "main":
                ok, _ = _direct_status(item, a)
                if ok:
                    covered.add((a.get("task_id") or "", a.get("field") or "",
                                 a.get("group_id") or a.get("doc_id")
                                 or item.get("source") or ""))

    # 邻接仅补断句/限定：已选主段结尾不完整时，找同篇下一段补齐
    by_id = {str(c.get("chunk_id") or c.get("id") or ""): c for c in merged}
    for item in list(selected):
        if not _ends_incomplete(item.get("full_text") or item.get("text") or ""):
            continue
        cands = []
        for c in merged:
            if id(c) in selected_ids or c.get("source") != item.get("source"):
                continue
            is_next = (c.get("page") or 0, c.get("chunk_start") or 0) > \
                (item.get("page") or 0, item.get("chunk_start") or 0)
            linked = any(a.get("adjacent_to") in (
                item.get("chunk_id"), item.get("id"))
                for a in c["attributions"])
            if is_next and (c.get("hit_type") == "adjacent" or linked
                            or _starts_incomplete(c.get("text") or "")):
                cands.append(c)
        cands.sort(key=lambda c: (c.get("page") or 9999,
                                  c.get("chunk_start") or 0,
                                  str(c.get("chunk_id") or "")))
        for c in cands[:1]:
            att = c["attributions"][0] if c["attributions"] else {}
            # 邻接补的是断句后半：优先取首个完整句组
            if not try_select(c, att):
                dropped[str(c.get("chunk_id") or "")] = "budget_exhausted"

    # 无直接证据的组：可送最佳候选供模型/P2 判断，但不标已支持，
    # 未覆盖原因保留。作者/单位/参考文献版面与对象错配不送。
    for gkey in group_keys:
        if gkey in covered:
            continue
        cands = []
        for c, a in groups[gkey]:
            if a.get("hit_type") != "main" or id(c) in selected_ids:
                continue
            ok, reason = _direct_status(c, a)
            if reason in ("only_non_direct_section", "object_mismatch"):
                continue
            cands.append((a.get("rank") or 999, c, a))
        cands.sort(key=lambda x: (x[0], evidence_block_cost(x[1])))
        # 每组最多送 3 条未确认候选：启发式直接判定失败不等于证据无用，
        # 但不标已支持、未覆盖原因保留，P2 核查再定
        sent_unconfirmed = 0
        for _rank, c, a in cands:
            if sent_unconfirmed >= 3:
                break
            before = len(selected)
            if try_select(c, a):
                if len(selected) > before:
                    selected[-1]["support_status"] = "unconfirmed"
                    sent_unconfirmed += 1

    for c in merged:
        if id(c) in selected_ids:
            continue
        cid = str(c.get("chunk_id") or c.get("id") or "")
        if cid in dropped:
            continue
        if c.get("hit_type") == "adjacent":
            dropped[cid] = "adjacent_not_needed"
        elif any(_direct_status(c, a)[0] for a in c["attributions"]
                 if a.get("hit_type") == "main"):
            dropped[cid] = "budget_exhausted"
        else:
            reasons = [_direct_status(c, a)[1] for a in c["attributions"]
                       if a.get("hit_type") == "main"]
            dropped[cid] = reasons[0] if reasons else "no_direct_candidate"

    uncovered = []
    for gkey in group_keys:
        if gkey not in covered:
            uncovered.append({
                "task_id": gkey[0], "field": gkey[1], "doc_id": gkey[2],
                "reason": group_reasons.get(gkey, "no_direct_candidate")})
    return {
        "selected": selected,
        "uncovered": uncovered,
        "dropped": [{"chunk_id": k, "reason": v}
                    for k, v in sorted(dropped.items())],
        "merged": merged,
        "report": {
            "budget_chars": budget_chars,
            "evidence_chars": used,
            "candidate_count": len(merged),
            "selected_count": len(selected),
            "covered_groups": [list(g) for g in sorted(covered)],
            "uncovered_groups": uncovered,
        },
    }


# ---- 解析所问 ---------------------------------------------------------------

_FIELD_ZH = {
    "sample_size": "样本量", "age": "年龄", "sex": "性别", "cohort": "队列/数据集",
    "followup": "随访", "outcome": "结局/变量", "method": "模型/方法",
    "result": "结果", "limitation": "局限", "figure": "图表",
    "authors": "作者", "affiliation": "单位", "references": "参考文献",
}
_SPECIFIC_FIELDS = {"sample_size", "age", "sex", "cohort", "followup",
                    "outcome", "result", "limitation"}
_REF_STOP = {"figure", "fig", "table", "model", "method", "results", "result",
             "age", "mean", "total", "compare", "comparison"}
_TOPIC_SYNONYMS = {
    "脑": "brain", "队列": "cohort", "精神": "psychiatry", "纵向": "longitudinal",
    "常模": "normative", "图谱": "charts", "生长": "growth", "衰老": "aging",
    "框架": "framework", "体积": "volume", "皮层": "cortical", "厚度": "thickness",
    "基线": "baseline", "研究": "study", "映射": "mapping", "成熟": "maturation",
}


def _norm_key(text):
    t = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", t.lower())


def parse_question(query):
    """解析论文指代/所问字段/对象/时间/单位/比较。只读问题本身。"""
    q = query or ""
    refs = []
    for m in re.finditer(
            r"([A-ZÀ-ÿ][a-zà-ÿ'’-]+(?:[ -][A-ZÀ-ÿ][a-zà-ÿ'’-]+){0,2})"
            r"\s*[(（]?\s*((?:19|20)\d{2})(?!\d)[)）]?", q):
        author_raw = m.group(1).strip()
        author = _norm_key(author_raw)
        if author in _REF_STOP or len(author) < 2:
            continue
        ref = {"author": author, "author_raw": author_raw,
               "year": m.group(2), "raw": m.group(0)}
        if ref not in refs:
            refs.append(ref)
    found = []
    for field, (pattern, _en, _terms) in FIELDS.items():
        m = re.search(pattern, q, re.I)
        if m:
            found.append((m.start(), field))
    fields = [f for _pos, f in sorted(found)]
    # 意图保护：问了具体字段时，泛化的“模型/方法”不算所问字段，
    # 除非明确问“什么模型/哪种方法/建模方法”
    if "method" in fields and _SPECIFIC_FIELDS & set(fields):
        if not re.search(r"什么模型|哪种方法|建模方法|统计模型|算法|"
                         r"which model|what method|algorithm", q, re.I):
            fields.remove("method")
    objects = []
    for m in re.finditer(r"[“\"《]([^”\"》]{2,30})[”\"》]", q):
        objects.append(m.group(1))
    for m in re.finditer(r"\b([A-Z]{2,}[A-Za-z0-9-]*)\b", q):
        if m.group(1).lower() not in _REF_STOP:
            objects.append(m.group(1))
    for m in re.finditer(r"([\u4e00-\u9fffA-Za-z]{2,12})队列", q):
        objects.append(m.group(1))
    cohort_objects = [m.group(1) for m in re.finditer(
        r"([A-Za-z][A-Za-z0-9-]*)\s*(?:队列|cohort)", q, re.I)]
    objects = list(dict.fromkeys(
        [o for o in objects
         if _norm_key(o) not in {r["author"] for r in refs}]
        + cohort_objects))
    timepoints = [m.group(0) for m in re.finditer(
        r"基线|随访|baseline|follow-?up|第[一二三四五六七八九十\d]+年|"
        r"\d+\s*年(?:随访|时|后)?|at age \d+", q, re.I)]
    units = [m.group(0) for m in re.finditer(
        r"岁|人|名|例|%|％|mm3|mm³|cm3|年均|每年|per year", q)]
    is_comparison = bool(re.search(
        r"比较|对比|差异|区别|分别|versus|\bvs\.?\b|compare|difference", q, re.I)) \
        and (len(refs) >= 2 or bool(re.search(r"比较|对比|compare", q, re.I)))
    return {
        "query": q,
        "paper_refs": refs,
        "fields": [{"field": f, "label": _FIELD_ZH.get(f, f)} for f in fields],
        "objects": objects,
        "timepoints": list(dict.fromkeys(timepoints)),
        "units": list(dict.fromkeys(units)),
        "comparison": {"is_comparison": is_comparison,
                       "dependencies": []},
        "figure_refs": [m.group(0) for m in re.finditer(
            r"(?:图|表|Figure|Fig\.|Table)\s*\d+", q, re.I)],
        # 用户没给个体输入却问个体结论：补检不能盲目走（P1 第 6 条）
        "missing_user_input": bool(re.search(r"我的|本人|我自己", q))
        and not re.search(r"\d", q),
    }


def _source_parts(source):
    base = (source or "").lower()
    if base.endswith(".pdf"):
        base = base[:-4]
    parts = [p for p in re.split(r"[-_]", base) if p]
    year = parts[0] if parts and re.fullmatch(r"\d{4}", parts[0]) else None
    return year, parts


def resolve_documents(parsed, sources):
    """作者+年份先过滤；同年多篇用标题/主题/队列词消歧；消不了标记
    ambiguous 保留备选（同一 ref_id），不拼凑、不触发多论文比较。"""
    q = parsed.get("query") or ""
    q_norm = _norm_key(q)
    topic_tokens = {_TOPIC_SYNONYMS[zh] for zh in _TOPIC_SYNONYMS if zh in q}
    topic_tokens |= {t.lower() for t in re.findall(r"[A-Za-z]{3,}", q)}
    out = []
    for idx, ref in enumerate(parsed.get("paper_refs") or []):
        ref_id = f"ref{idx + 1}:{ref['author']}{ref.get('year') or ''}"
        candidates = []
        for src in sources or []:
            year, parts = _source_parts(src)
            if ref.get("year") and year != ref["year"]:
                continue
            keys = {_norm_key(p) for p in parts}
            keys |= {_norm_key(parts[i] + parts[i + 1])
                     for i in range(len(parts) - 1)}
            if ref["author"] not in keys:
                continue
            title_tokens = {p.lower() for p in parts
                            if not re.fullmatch(r"\d{4}", p)
                            and _norm_key(p) != ref["author"]}
            score = len(title_tokens & topic_tokens)
            # 中文主题词已映射英文；文件名 token 出现在问题里也计分
            score += sum(1 for t in title_tokens if len(t) >= 4 and t in q_norm)
            candidates.append({"source": src, "ref_id": ref_id,
                               "author": ref["author"], "year": year,
                               "score": score})
        if not candidates:
            continue
        if len(candidates) == 1:
            candidates[0]["status"] = "resolved"
            out.extend(candidates)
            continue
        candidates.sort(key=lambda d: (-d["score"], d["source"]))
        top, second = candidates[0], candidates[1]
        # 分差至少 2 才消歧：单个泛化主题词（如“常模”）不足以排除备选
        if top["score"] - second["score"] >= 2:
            top["status"] = "resolved"
            out.append(top)
            for d in candidates[1:]:
                d["status"] = "excluded_by_topic"
                out.append(d)
        else:
            for d in candidates:
                d["status"] = "ambiguous"
            out.extend(candidates)
    return out


def build_field_queries(parsed):
    """每字段一条查询：中文原意保留 + 英文补充（面向英文正文）。
    英文查询不带作者/年份（文献内检索），保留对象与时间限定。"""
    q = parsed.get("query") or ""
    objects = parsed.get("objects") or []
    fields = [f["field"] for f in parsed.get("fields") or []]
    if not fields:
        return [{"field": "", "original_query": q,
                 "english_query": " ".join(objects),
                 "tokens": [o.lower() for o in objects]}]
    out = []
    for field in fields:
        en_terms = field_query_terms(field)
        english = " ".join(en_terms + objects)
        out.append({
            "field": field,
            "original_query": q,
            "english_query": english,
            "tokens": sorted({t.lower() for t in en_terms + objects
                              if len(t) >= 2}),
        })
    return out


# ---- 规划覆盖 ---------------------------------------------------------------

_LIMITER_RE = re.compile(
    r"(仅限|只看|只限|限定于|仅纳入|只纳入)([^，。；、的]{2,12})")


def plan_coverage(query, subtasks):
    """规划是否覆盖所问（论文/字段）、是否加了未给出的限定。"""
    parsed = parse_question(query)
    joined = " ".join(t.get("query") or "" for t in subtasks or [])
    joined_norm = _norm_key(joined)
    missing = []
    for ref in parsed["paper_refs"]:
        if ref["author"] not in joined_norm or \
                (ref.get("year") and ref["year"] not in joined):
            missing.append(f"paper:{ref['author_raw']} {ref.get('year') or ''}".strip())
    _zh_synonyms = {
        "sample_size": ["样本", "人数", "受试者"], "age": ["年龄", "岁"],
        "sex": ["性别", "男女"], "cohort": ["队列", "数据集", "人群", "样本"],
        "followup": ["随访", "纵向"], "outcome": ["结局", "变量", "协变量", "暴露"],
        "method": ["模型", "方法", "算法", "建模"],
        "result": ["结果", "发现", "性能"], "limitation": ["局限", "偏倚", "限制"],
        "figure": ["图", "表"], "authors": ["作者"], "affiliation": ["单位", "机构"],
        "references": ["参考文献"]}
    for f in parsed["fields"]:
        field = f["field"]
        terms = _zh_synonyms.get(field, []) + field_query_terms(field)
        if not any(t.lower() in joined.lower() for t in terms):
            missing.append(f"field:{field}")
    extra_limits = []
    for t in subtasks or []:
        for m in _LIMITER_RE.finditer(t.get("query") or ""):
            if m.group(0) not in (query or ""):
                extra_limits.append(m.group(0))
    return {"missing": missing, "extra_limits": extra_limits,
            "parsed": parsed}


def repair_plan(query, subtasks, max_subtasks=5):
    """修规划：去掉未给出的限定、补齐缺失的论文×字段子问、比较子问
    列明依赖并排在依赖之后。返回 (subtasks, notes)。"""
    tasks = [dict(t) for t in subtasks or []]
    notes = []
    for t in tasks:
        cleaned = _LIMITER_RE.sub("", t.get("query") or "")
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ，,")
        if cleaned != (t.get("query") or ""):
            notes.append(f"removed_extra_limit:{t.get('task_id')}")
            t["query"] = cleaned
    cov = plan_coverage(query, tasks)
    parsed = cov["parsed"]
    field_labels = "、".join(f["label"] for f in parsed["fields"]) or "所问内容"
    next_id = len(tasks) + 1
    for item in cov["missing"]:
        if len(tasks) >= max_subtasks:
            notes.append(f"plan_cap_reached:{item}")
            continue
        if item.startswith("paper:"):
            paper = item[len("paper:"):]
            q = f"{paper} 的{field_labels}"
        else:
            field = item[len("field:"):]
            papers = "、".join(
                f"{r['author_raw']} {r.get('year') or ''}".strip()
                for r in parsed["paper_refs"])
            q = (f"{papers} 的{_FIELD_ZH.get(field, field)}" if papers
                 else f"{query}（{_FIELD_ZH.get(field, field)}）")
        tasks.append({"task_id": f"S{next_id}", "query": q,
                      "status": "pending", "evidence_ids": [], "result": "",
                      "retry_count": 0, "depends_on": [], "tool": "",
                      "params": {}})
        notes.append(f"added_subtask:{q}")
        next_id += 1
    # 比较子问依赖全部取证子问，并排到最后
    compare = [t for t in tasks if re.search(
        r"比较|对比|差异|compare", t.get("query") or "", re.I)
        and len(parsed["paper_refs"]) >= 2]
    if compare:
        evidence_ids = [t["task_id"] for t in tasks if t not in compare]
        for t in compare:
            if set(t.get("depends_on") or []) != set(evidence_ids):
                t["depends_on"] = list(evidence_ids)
                notes.append(f"comparison_dependencies:{t.get('task_id')}")
        tasks = [t for t in tasks if t not in compare] + compare
    return tasks, notes


# ---- 缺项补检账本（P1/P2 共用） ---------------------------------------------

class GapLedger:
    """缺项重试账本：键 doc|field|task，同一缺项全程只补检一次。
    P1 检索补检与 P2 核查补检共用同一份（state.gap_ledger 序列化），
    不得叠加轮数或绕开原调用上限。"""

    def __init__(self, entries=None):
        self.entries = dict(entries or {})

    @staticmethod
    def key(doc_id, field, task_id=""):
        return f"{doc_id}|{field}|{task_id or ''}"

    def try_reserve(self, doc_id, field, task_id="", phase="P1"):
        key = self.key(doc_id, field, task_id)
        if key in self.entries:
            return False
        self.entries[key] = {"doc_id": doc_id, "field": field,
                             "task_id": task_id or "", "phase": phase,
                             "attempts": 1, "status": "reserved"}
        return True

    def record_outcome(self, doc_id, field, task_id="", status=""):
        entry = self.entries.get(self.key(doc_id, field, task_id))
        if entry is not None:
            entry["status"] = status

    def to_dict(self):
        return {"entries": {k: dict(v) for k, v in self.entries.items()}}

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        return cls((data or {}).get("entries") or {})


def _has_direct(chunks, doc_id, field, objects=None):
    for c in chunks or []:
        if c.get("source") != doc_id:
            continue
        atts = c.get("attributions") or [{
            "task_id": c.get("subtask_id") or "", "field": field,
            "doc_id": doc_id, "hit_type": "adjacent" if c.get("adjacent")
            else "main", "objects": objects or []}]
        for a in atts:
            if a.get("hit_type") != "main":
                continue
            if a.get("field") and a["field"] != field:
                continue
            probe = {**a, "field": field,
                     "objects": a.get("objects") or objects or []}
            ok, _reason = _direct_status(c, probe)
            if ok:
                return True
    return False


def refill_missing(query, chunks, documents, search_fn, ledger,
                   dependency_error=False, task_id=""):
    """只补检缺项一次：目标文献内、缺失字段、消歧先行。
    无文献线索/依赖异常/用户输入缺失/无可执行查询不盲目补检；
    已通过证据复用不重检。search_fn(doc, field, query)->chunks。"""
    ledger = GapLedger.from_dict(ledger)
    parsed = parse_question(query)
    result = {"chunks": merge_evidence(chunks or []), "refilled": [],
              "uncovered": [], "skipped": [], "ledger": ledger}
    if parsed["missing_user_input"]:
        result["skipped"].append({"reason": "missing_user_input"})
        return result
    if dependency_error:
        result["skipped"].append({"reason": "dependency_error"})
        return result
    fields = [f["field"] for f in parsed["fields"]]
    docs = list(documents or [])
    if not docs or not fields:
        result["skipped"].append({"reason": "no_document_clue"})
        return result
    ambiguous = [d for d in docs if d.get("status") == "ambiguous"]
    resolved = [d for d in docs if d.get("status") == "resolved"]
    if ambiguous and not resolved:
        # 文献尚未消歧：先查标题与主题（resolve 阶段已做），仍歧义不补检
        result["skipped"].append({
            "reason": "ambiguous_document",
            "documents": [d["source"] for d in ambiguous]})
        return result
    for doc in resolved:
        src = doc["source"]
        for field in fields:
            if _has_direct(result["chunks"], src, field,
                           parsed.get("objects")):
                continue  # 复用已通过证据
            if not ledger.try_reserve(src, field, task_id, phase="P1"):
                result["skipped"].append({
                    "doc_id": src, "field": field,
                    "reason": "already_refilled"})
                continue
            try:
                found = search_fn(src, field, query) or []
            except Exception as e:  # 补检故障记原因，不盲目重试
                ledger.record_outcome(src, field, task_id,
                                      status="refill_error")
                result["uncovered"].append({
                    "doc_id": src, "field": field,
                    "reason": "refill_error", "error": str(e)[:200]})
                continue
            tagged = []
            for rank, c in enumerate(found, start=1):
                item = dict(c)
                if not item.get("attributions"):
                    item["attributions"] = [{
                        "task_id": task_id, "field": field, "doc_id": src,
                        "rank": rank, "hit_type": "main",
                        "route": "gap_refill",
                        "objects": parsed.get("objects") or []}]
                tagged.append(item)
            result["chunks"] = merge_evidence(result["chunks"] + tagged)
            if _has_direct(result["chunks"], src, field,
                           parsed.get("objects")):
                ledger.record_outcome(src, field, task_id, status="refilled")
                result["refilled"].append({"doc_id": src, "field": field})
            else:
                ledger.record_outcome(src, field, task_id,
                                      status="no_direct_evidence")
                result["uncovered"].append({
                    "doc_id": src, "field": field,
                    "reason": "refill_no_direct_evidence"})
    return result
