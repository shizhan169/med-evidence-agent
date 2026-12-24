"""P2 逐项核查与终态：结构化回答、核查、局部纠错、引用渲染、统一状态。

固定 P1 检索配置，只改回答/核查/渲染。开关 MEDEV_P2=off 全关复现
P1 原流程；MEDEV_P2_STRUCTURED/VERIFY/REFILL 分项开关默认开。

原则（执行书 P2）：
- 每所问字段有结果或缺失原因；结论绑定 task/claim/doc/对象/指标/
  数值关系/单位/时间/限定/evidence_ids/原句或图像位置，只选送模 ID。
- 先验 ID 范围再核原文支持；查归属、受试者 vs 扫描、参考群体 vs
  对照组、质控前后、方向、分母、定性关系；标题/参考文献/同页无关
  数字不能替代；图表查面板/曲线/坐标/单位；冲突不补数字不硬换页。
- 引用错（合法 ID 但不支持）只重选送模池内直接支持片段复核；
  虚构 ID 不纠错放行。缺证据耗 P1 剩余补检机会（agent 侧共用账本）。
- 正文与 actual_citations 由核查映射生成并反向解析核对；纯拒答不
  附引用，背景另段另引且不计核心覆盖，候选不自动进正式引用。
- 工具执行/可用证据/子问答全/最终状态分开记录；四终态真值表见
  decide_status。禁止降拒答门槛或删必要结论换分。
运行侧只读问题、文献与通用配置，不读题库/金标准。
"""
import json
import os
import re
import unicodedata

REFUSAL = "根据现有文献无法回答。"
_OFF = ("off", "0", "false", "no")
_PART_ENV = {
    "structured": "MEDEV_P2_STRUCTURED",
    "verify": "MEDEV_P2_VERIFY",
    "refill": "MEDEV_P2_REFILL",
}


def p2_enabled(part=None):
    if os.getenv("MEDEV_P2", "").strip().lower() in _OFF:
        return False
    if part is None:
        return True
    return os.getenv(_PART_ENV[part], "").strip().lower() not in _OFF


def switch_status():
    return {part: p2_enabled(part) for part in _PART_ENV}


# ---- 送模证据 --------------------------------------------------------------

def build_sent_evidence(chunks, pubmed_results=None, figure=None):
    """实际送模证据清单：E 编号只在本次请求内有效，结论只能选这些 ID。"""
    from .p1_retrieval import classify_section
    out = []
    for i, c in enumerate(chunks or [], start=1):
        source = str(c.get("source") or "未知")
        page = c.get("page")
        fig_no = c.get("figure_no")
        if fig_no is None and figure and figure.get("paper") == source \
                and str(figure.get("page")) == str(page):
            fig_no = figure.get("figure_no")
        out.append({
            "evidence_id": f"E{i}",
            "doc_id": source,
            "page": page,
            "chunk_id": str(c.get("chunk_id") or c.get("id") or ""),
            "text": c.get("text") or "",
            "attributions": [dict(a) for a in (c.get("attributions") or [])],
            "support_status": c.get("support_status") or "",
            "section": classify_section(c),
            "hit_type": c.get("hit_type") or (
                "adjacent" if c.get("adjacent") else "main"),
            "figure_no": str(fig_no) if fig_no is not None else None,
            "panel": c.get("panel"),
            "source_type": "chart" if fig_no is not None else "local",
            "locations": [dict(x) for x in (c.get("locations") or [])],
        })
    base = len(out)
    for j, r in enumerate(pubmed_results or [], start=1):
        out.append({
            "evidence_id": f"E{base + j}",
            "doc_id": "PubMed",
            "page": None,
            "pmid": str(r.get("pmid") or ""),
            "chunk_id": str(r.get("pmid") or ""),
            "text": f"{r.get('title', '')}\n{r.get('abstract', '')}",
            "attributions": [], "support_status": "", "section": "abstract",
            "hit_type": "main", "figure_no": None, "panel": None,
            "source_type": "pubmed", "locations": [],
        })
    return out


# ---- 所问字段（核心单元） ---------------------------------------------------

_FIELD_SYNONYMS = {v: k for k, v in {
    "sample_size": "样本量", "age": "年龄", "sex": "性别",
    "cohort": "队列/数据集", "followup": "随访", "outcome": "结局/变量",
    "method": "模型/方法", "result": "结果", "limitation": "局限",
    "figure": "图表", "authors": "作者", "affiliation": "单位",
    "references": "参考文献"}.items()}
_FIELD_ZH = {
    "sample_size": "样本量", "age": "年龄", "sex": "性别",
    "cohort": "队列/数据集", "followup": "随访", "outcome": "结局/变量",
    "method": "模型/方法", "result": "结果", "limitation": "局限",
    "figure": "图表", "authors": "作者", "affiliation": "单位",
    "references": "参考文献", "": "核心问题",
}


def _norm_key(text):
    t = unicodedata.normalize("NFKD", text or "").encode(
        "ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", t.lower())


def _doc_matches_ref(doc_id, ref):
    key = _norm_key(doc_id)
    return ref["author"] in key and (
        not ref.get("year") or ref["year"] in key)


def _unit_doc_matches(doc_id, ref):
    """按作者词边界和年份匹配，短姓不能命中另一论文的长姓。"""
    if not _doc_matches_ref(doc_id, ref):
        return False
    parts = re.findall(r"[a-z0-9]+", unicodedata.normalize(
        "NFKD", doc_id).encode("ascii", "ignore").decode().lower())
    if ref.get("year") and ref["year"] not in parts:
        return False
    # 标准文件名 YYYY-作者-题名，作者可为连字符复姓。
    starts = ([1] if parts and re.fullmatch(r"\d{4}", parts[0])
              else range(len(parts)))
    return any("".join(parts[i:i + n]) == ref["author"]
               for i in starts for n in (1, 2, 3))


def _asked_fields(text):
    """只消除有明确修饰关系的词。并列、独立问句仍保留各自的字段。"""
    from .p1_retrieval import parse_question
    text = re.sub(r"作者(?=报告|指出|采用|提出|使用|描述|纳入)", "", text)
    text = re.sub(r"(?<!哪些)(?<!什么)(?:数据集|研究对象)(?=中|共|纳入|有多少|的样本量)",
                  "", text)
    qualifiers = []
    for modifier, pattern in (
        ("基线", r"基线(?:时)?(?=样本量|人数|年龄|平均年龄|受试者数)"),
        ("随访", r"随访(?:时|后|阶段)(?=的|有|共|男性|女性|受试者|样本|平均|纳入)"),
        ("女性", r"女性(?=受试者|参与者|患者|样本|有多少|人数)"),
        ("男性", r"男性(?=受试者|参与者|患者|样本|有多少|人数)"),
    ):
        if re.search(pattern, text):
            qualifiers.append(modifier)
            text = re.sub(pattern, "", text)
    fields = [f["field"] for f in parse_question(text)["fields"]]
    # 文献检索请求中的主题名词无需再单独回答方法。保留后接的明确追问。
    if fields == ["method"] and re.fullmatch(
            r"\s*(?:find\s+|list\s+|show\s+)?(?:the\s+)?(?:recent|new|latest)\s+"
            r"(?:papers|literature|studies|publications)\s+(?:on|about)\s+"
            r"[^:;？?。！\n]+\bmodels?\s*[?.]?\s*", text, re.I):
        fields = []
    if "method" not in fields and re.search(
            r"(?:什么|哪种|哪些|何种)(?:统计|建模)?(?:方法|模型)|"
            r"(?:方法|模型)(?:是|为|有)(?:什么|哪些|哪种)", text):
        fields.append("method")
    return fields, qualifiers


def _question_scopes(text, refs):
    """各篇独立提问用局部字段；共同提问的字段应用于每篇。"""
    common = _asked_fields(text)
    if len(refs) > 1:
        starts = [text.find(ref["raw"]) for ref in refs] + [len(text)]
        parts = [_asked_fields(text[i:j]) for i, j in zip(starts, starts[1:])]
        if all(fs for fs, _ in parts) and not _asked_fields(text[:starts[0]])[0]:
            return zip(refs, parts)
    return [(ref, common) for ref in refs or [None]]


def expected_units(query, subtasks, sent, degradations=None):
    """文献与字段来自问题本身。检索命中顺序不能决定子问的文献归属。"""
    from .p1_retrieval import parse_question
    docs = list(dict.fromkeys(e["doc_id"] for e in sent or []
                              if e["doc_id"] != "PubMed"))
    ambiguous_flag = any(d.get("kind") == "ambiguous_document"
                         for d in degradations or [])
    root = parse_question(query or "")
    units = []
    for st in subtasks or [{}]:
        task = st.get("task_id") or ""
        text = st.get("query") or query or ""
        parsed = parse_question(text)
        refs = parsed["paper_refs"]
        if not refs and len(root["paper_refs"]) == 1:
            refs = root["paper_refs"]
        for ref, (fields, qualifiers) in _question_scopes(text, refs):
            matched = [d for d in docs if ref and _unit_doc_matches(d, ref)]
            doc = matched[0] if len(matched) == 1 else ""
            name = ref["author"] + ref["year"] if ref else "field"
            prefix = f"{ref['author_raw']} {ref['year']} 的" if ref else ""
            for field in fields or [""]:
                uid = f"{name}:{field}"
                label = prefix + _FIELD_ZH.get(field, field)
                unit = {
                    "unit_id": f"{task}:{uid}" if task else uid,
                    "task_id": task, "field": field, "doc_id": doc,
                    "label": f"{text}（{label}）" if task else label,
                    "ambiguous": len(matched) > 1 or
                                 bool(ref and ambiguous_flag and not matched),
                    "comparison": bool(ref and parsed["comparison"]["is_comparison"]),
                    "qualifiers": qualifiers,
                }
                if ref:
                    unit["ref"] = ref
                if field == "figure":
                    figures = {m.group(1) for m in _FIGURE_LABEL.finditer(text)}
                    if len(figures) == 1:
                        unit["figure_no"] = next(iter(figures))
                if task and not ref:
                    unit["task_sources"] = list(dict.fromkeys(
                        str(eid) for eid in st.get("evidence_ids") or []))
                units.append(unit)
    if subtasks and root["paper_refs"]:
        # 规划器漏掉明确点名的论文或字段时，原问题的要求仍须检查。
        for requested in expected_units(query, [], sent, degradations):
            if not any(u.get("ref") and all(
                       u["ref"][k] == requested["ref"][k] for k in ("author", "year"))
                       and (not requested["field"]
                            or u["field"] == requested["field"])
                       for u in units):
                units.append(requested)
    return units


def structured_instruction(units, sent, feedback=None, preserved=None):
    """证据块已有编号。补答只列仍需处理的单元，文献和页码在核查后回填。"""
    pending = units
    if preserved:
        previous = [{**c, "preserved": True} for c in preserved]
        _, pending = coverage(units, previous, [], [], sent)
    lines = []
    for u in pending:
        task = f"task_id={u['task_id']} " if u.get("task_id") else ""
        lines.append(f"- {task}field={u.get('field') or 'other'} {u['label']}")
    text = (
        "\n\n只输出一个紧凑 JSON 对象。每个所问事实一条简体中文短句，"
        "不得漏答。只选本轮直接支持该句的证据编号，不写引用标记、文件名或空字段。\n"
        '{"claims":[{"field":"字段名","text":"结论句","object":"对象",'
        '"metric":"指标","evidence_ids":["E1"]}]}\n'
        "数值结论须含 value 和 unit，保留原数值、单位、分母和正负号。"
        "适用时填 time、qualifiers、relation、figure_no、panel 和清单中的 task_id。"
        "定性结论附 quote（原文最短支持短语）。跨篇按文献分条，分别注明归属，不混用证据。"
        "无依据的项写入顶层 missing 数组，每项含 field、适用的 task_id 和 reason。"
        "全部无据时只输出 " '{"refusal":true}。'
    )
    if preserved:
        text += "\n已通过的结论由系统保留，只补缺项，不重复已答内容。"
    if lines:
        title = "待答清单" if preserved else "待答清单（原问题的其他要求也须覆盖）"
        text += "\n" + title + "：\n" + "\n".join(lines)
    if feedback:
        text += "\n补答反馈：" + feedback
    return text


# ---- 结构化解析 / 自由文本抽取 ----------------------------------------------


def _evidence_ids(raw):
    ids = raw.get("evidence_ids", raw.get("evidence_id", []))
    if isinstance(ids, (str, int)):
        ids = [ids]
    if not isinstance(ids, list):
        raise ValueError("invalid evidence_ids")
    return list(dict.fromkeys(str(e).strip().upper() for e in ids
                              if str(e).strip()))


def _norm_claim(raw, idx, background=False, field="", doc_id="",
                task_id=""):
    if not isinstance(raw, dict):
        return None
    eids = _evidence_ids(raw)
    sides = []
    for s in _records(raw, "sides"):
        sides.append({
            "doc_id": str(s.get("doc_id") or ""),
            "value": s.get("value"), "unit": str(s.get("unit") or ""),
            "object": str(s.get("object") or ""),
            "evidence_ids": _evidence_ids(s),
        })
    return {
        "claim_id": str(raw.get("claim_id") or f"c{idx}"),
        "task_id": str(raw.get("task_id") or task_id or ""),
        "field": _FIELD_SYNONYMS.get(
            str(raw.get("field") or field or "").strip(),
            str(raw.get("field") or field or "").strip()),
        "doc_id": str(raw.get("doc_id") or doc_id or ""),
        "text": str(raw.get("text") or raw.get("conclusion") or "").lstrip(),
        "object": str(raw.get("object") or raw.get("subject") or ""),
        "metric": str(raw.get("metric") or ""),
        "value": raw.get("value"),
        "unit": str(raw.get("unit") or ""),
        "time": str(raw.get("time") or ""),
        "qualifiers": str(raw.get("qualifiers") or ""),
        "relation": str(raw.get("relation") or raw.get("direction") or ""),
        "evidence_ids": eids,
        "quote": str(raw.get("quote") or ""),
        "figure_no": str(raw.get("figure_no") or ""),
        "panel": str(raw.get("panel") or ""),
        "sides": sides,
        "terminal": raw.get("terminal", "。"),
        "prefix": raw.get("prefix", ""),
        "background": bool(background or raw.get("background")),
    }


def _records(data, key):
    rows = data.get(key, [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError(f"invalid {key}")
    return rows


def parse_structured(draft):
    """兼容旧 fields 和扁平 claims。区分普通文本与损坏的结构化响应。"""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (draft or "").strip(),
                  flags=re.I).strip()
    if not (text.startswith(("{", "[{")) or re.search(
            r'\{\s*"(?:claims|fields|background|refusal|missing)"\s*:', text)):
        return {"ok": False, "error": "no_json"}
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return {"ok": False, "error": "invalid_json"}
    if not isinstance(data, dict):
        return {"ok": False, "error": "not_object"}
    claims, background, declared_missing = [], [], []
    schema_error = False

    def rows(data, key):
        # 整个 JSON 必须完整；单个条目格式错误不应连带抹掉其他有效条目。
        nonlocal schema_error
        values = data.get(key, [])
        if not isinstance(values, list):
            schema_error = True
            return
        for row in values:
            if isinstance(row, dict):
                yield row
            else:
                schema_error = True

    def add_claim(raw, parent=None, is_background=False):
        nonlocal schema_error
        parent = parent or {}
        if not isinstance(raw.get("text", raw.get("conclusion")), str):
            schema_error = True
            return
        try:
            c = _norm_claim(raw, len(claims) + len(background) + 1,
                            background=is_background,
                            field=parent.get("field") or ("background" if is_background else ""),
                            doc_id=parent.get("doc_id"), task_id=parent.get("task_id"))
        except ValueError:
            schema_error = True
            return
        if not c["text"]:
            schema_error = True
            return
        # 标点和引用由系统生成，不能让结构化响应在句子外附带未核查文字。
        c.update(prefix="", terminal="。", structured=True)
        (background if c["background"] else claims).append(c)

    def add_missing(f):
        field = str(f.get("field") or "").strip()
        declared_missing.append({
            "task_id": str(f.get("task_id") or ""),
            "field": _FIELD_SYNONYMS.get(field, field) if field != "other" else "",
            "doc_id": str(f.get("doc_id") or ""),
            "reason": str(f.get("reason") or f.get("missing_reason") or "no_evidence"),
        })

    for f in rows(data, "fields"):
        if f.get("status") == "missing" or (not f.get("claims") and f.get("missing_reason")):
            add_missing(f)
        elif f.get("claims"):
            for raw in rows(f, "claims"):
                add_claim(raw, f)
        else:
            schema_error = True
    for raw in rows(data, "claims"):
        add_claim(raw)
    for raw in rows(data, "background"):
        add_claim(raw, is_background=True)
    for f in rows(data, "missing"):
        if "field" in f:
            add_missing(f)
        else:
            schema_error = True
    refusal = data.get("refusal", False)
    if not isinstance(refusal, bool):
        schema_error, refusal = True, False
    if not claims and (schema_error or not (declared_missing or background or refusal)):
        return {"ok": False, "error": "invalid_schema"}
    return {"ok": True, "claims": claims, "background": background,
            "error": "invalid_schema" if schema_error else "",
            "declared_missing": declared_missing, "refusal": refusal}


_CITE_RE = re.compile(r"(?:\[?来源：)?([^\s\[\]；,：]+\.pdf)\s+p\.(\d+)")
_PMID_RE = re.compile(r"PubMed\s*PMID[:：]?\s*(\d+)")
_REFUSAL_LACK_RE = re.compile(
    r"无法回答|未提供|未包含|未给出|没有提供|未提及|未报告|未说明|"
    r"仅提到|仅提及|仅说明|仅给出|仅报告|无相关|没有相关")
_CONNECTIVE_RE = re.compile(
    r"^(综上|总之|因此|所以|以下|具体如下|根据(上述|以上|文献片段)|"
    r"两篇(研究|论文)(的)?(比较|对比)?(如下)?|比较结果如下)")


def extract_free_text_claims(draft, sent):
    """结构化解析失败时的确定性抽取：带引用的句子成断言逐条核查，
    无引用事实句记未核实附加断言（不放行），拒答句单独记录。"""
    by_key = {}
    for e in sent or []:
        by_key.setdefault((e["doc_id"], str(e.get("page"))), []).append(e)
        if e.get("pmid"):
            by_key.setdefault(("PubMed", e["pmid"]), []).append(e)
    claims, refusal_segments, additional = [], [], []
    doi_re = re.compile(r"doi[:：]?\s*(10\.\d+/[^\s,;，。）\)\]]+)",
                        re.IGNORECASE)
    sentences = []
    pos = 0
    for m in re.finditer(r"[^。！？；\n]+[。！？；]?", draft or ""):
        gap = (draft or "")[pos:m.start()]
        sentences.append(("\n" if "\n" in gap and sentences else "",
                          m.group(0)))
        pos = m.end()
    sentences = [(pre, t) for pre, t in sentences if t.strip()]
    for i, (prefix, sent_text) in enumerate(sentences, start=1):
        cites = [(m.group(1), m.group(2)) for m in _CITE_RE.finditer(sent_text)]
        pmids = _PMID_RE.findall(sent_text)
        dois = [d.lower() for d in doi_re.findall(sent_text)]
        abstract_eids = []
        norm_sent = _norm_text(sent_text)
        for e in sent or []:
            if e.get("source_type") != "pubmed":
                continue
            abstract = _norm_text(e["text"])
            if len(abstract) >= 40 and any(
                    abstract[i:i + 40] in norm_sent
                    for i in range(0, len(abstract) - 39, 5)):
                abstract_eids.append(e["evidence_id"])
        terminal = sent_text[-1] if sent_text and \
            sent_text[-1] in "。！？；" else ""
        body = _CITE_RE.sub("", sent_text)
        body = _PMID_RE.sub("", body)
        body = re.sub(r"\[\s*\]", "", body)
        body = body.replace("[", "").replace("]", "")
        body = body.lstrip().rstrip("。！？；")
        if _REFUSAL_LACK_RE.search(body) and (
                "无法回答" in body or "未提供" in body or "未包含" in body
                or "仅说明" in body or "仅提到" in body
                or not cites and not pmids and not dois
                and not abstract_eids):
            refusal_segments.append(body)
            continue
        if not body:
            continue
        if cites or pmids or dois or abstract_eids:
            eids, doc = [], ""
            for src, page in cites:
                doc = doc or src
                matched = by_key.get((src, page)) or []
                if matched:
                    eids.extend(e["evidence_id"] for e in matched)
                else:
                    eids.append(f"ILLEGAL:{src} p.{page}")
            for pmid in pmids:
                doc = doc or "PubMed"
                matched = by_key.get(("PubMed", pmid)) or []
                if matched:
                    eids.extend(e["evidence_id"] for e in matched)
                else:
                    eids.append(f"ILLEGAL:PMID{pmid}")
            for doi in dois:
                doc = doc or "PubMed"
                matched = [e for e in sent or []
                           if doi in _norm_text(e["text"])]
                if matched:
                    eids.extend(e["evidence_id"] for e in matched)
                else:
                    eids.append(f"ILLEGAL:DOI{doi}")
            if abstract_eids:
                doc = doc or "PubMed"
                eids.extend(abstract_eids)
            eids = list(dict.fromkeys(eids))
            claims.append(_norm_claim(
                {"text": body, "doc_id": doc, "evidence_ids": eids,
                 "terminal": terminal, "prefix": prefix}, i))
        elif _CONNECTIVE_RE.search(body) and not re.search(r"\d", body):
            continue
        elif len(body) >= 6:
            additional.append(body)
    return {"claims": [c for c in claims if c],
            "refusal_segments": refusal_segments,
            "unverified_additional": additional}


# ---- 核查 -------------------------------------------------------------------

_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_UNIT_CATEGORIES = [
    ("participants", ("人", "名", "位", "受试者", "参与者", "志愿者",
                      "患者", "participants", "subjects", "volunteers",
                      "individuals", "patients")),
    ("scans", ("次扫描", "扫描次数", "scans", "scan sessions")),
    ("visits", ("次访视", "访视次数", "visits")),
    ("images", ("张影像", "幅影像", "images")),
]
_CATEGORY_KEYWORDS = {
    "participants": ("participant", "subject", "volunteer", "individual",
                     "patient", "control", "people", "adult", "children",
                     "受试者", "参与者", "志愿者", "患者", "纳入"),
    "scans": ("scan", "扫描"),
    "visits": ("visit", "访视"),
    "images": ("image", "影像"),
}
_MARKER_PAIRS = [
    (("参考群体", "参考组", "reference group", "reference population"),
     ("对照组", "control group", "controls")),
    (("质控前", "before quality control", "pre-qc", "before qc"),
     ("质控后", "after quality control", "post-qc", "after qc")),
    (("基线", "baseline"), ("随访", "follow-up", "follow up")),
    (("男性", "male", "men"), ("女性", "female", "women")),
    (("健康", "healthy", "对照", "controls"), ("患者", "patient", "patients")),
]
_DIRECTION_PAIRS = [
    (("增加", "上升", "升高", "扩大", "increase", "increased", "rise",
      "higher"), ("减少", "下降", "降低", "缩小", "decline", "declined",
                  "decrease", "decreased", "lower", "reduction")),
    (("正相关", "positively associated", "positive correlation"),
     ("负相关", "negatively associated", "negative correlation")),
]
_NEG_ASSOC = ("不相关", "无相关", "未见相关", "not associated",
              "no association", "not correlated", "no correlation")
_POS_ASSOC = ("相关", "associated", "correlation", "correlated")
_NON_DIRECT = {"references": "references", "author_list": "authors",
               "affiliation": "affiliation"}
_STOP_TOKENS = {"the", "and", "with", "from", "were", "was", "are", "for",
                "total", "group", "cohort", "study", "participants"}


def _norm_text(text):
    t = unicodedata.normalize("NFKC", text or "")
    t = t.replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", t).strip().lower()


def _numbers_with_spans(text):
    out = []
    text = _norm_text(str(text or ""))
    # 数字之间的短横线表示范围，保留负号以及源串偏移量。
    text = re.sub(r"(?<=\d)-(?=\d)", " ", text)
    for m in _NUMBER_RE.finditer(text):
        if re.search(r"(?:cm|mm|m)\^?$", text[:m.start()]) and m.group() in ("2", "3"):
            continue
        try:
            out.append((float(m.group(0).replace(",", "")), m.start(),
                        m.end(), m.group(0)))
        except ValueError:
            continue
    return out


def _rounding_tol(value):
    s = repr(value) if isinstance(value, float) else str(value)
    decimals = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * (10 ** -decimals) + 1e-9


def _value_matches(value, ev_number, claim_text="", context=""):
    # 计数和精确值不接受任意百倍缩放。带方向的幅度可用负号表示下降。
    tol = _rounding_tol(value) if re.search(r"约|大致|approx|about|~", claim_text) else 1e-9
    up, down = _DIRECTION_PAIRS[0]
    if _marker_present(up, claim_text) and (ev_number < 0 or value < 0):
        return False
    if abs(ev_number - value) <= tol:
        return True
    if abs(ev_number + value) > tol:
        return False
    return ((ev_number < 0 and _marker_present(down, claim_text)) or
            (value < 0 and _marker_present(down, context)))


def _unit_category(unit, text=""):
    u = (unit or "").strip().lower()
    for cat, words in _UNIT_CATEGORIES:
        if u in words or any(u == w for w in words):
            return cat
    if u in ("人", "名", "位", "例"):
        return "participants"
    if "扫描" in u or (u == "次" and "扫描" in text):
        return "scans"
    if "访视" in u or (u == "次" and "访视" in text):
        return "visits"
    if "影像" in u or u in ("张", "幅", "张图像"):
        return "images"
    return ""


_CONCEPTS = {
    "hippocampus": r"海马|hippocamp",
    "amygdala": r"杏仁核|amygdal",
    "white_matter": r"白质|white matter",
    "gray_matter": r"灰质|gr[ae]y matter",
    "thickness": r"厚度|thickness",
    "volume": r"体积|容积|volume",
    "blue": r"蓝[色线]|blue",
    "red": r"红[色线]|red",
    "age": r"年龄|\bages?\b|\baged\b|\b(?:years?|months?) old\b",
    "accuracy": r"准确率|准确度|accuracy",
    "peak": r"峰值|达峰|peak",
}


def _concepts(text):
    return {k for k, pattern in _CONCEPTS.items() if re.search(pattern, text)}


def _tokens(text):
    text = _norm_text(text)
    words = set(re.findall(r"[a-z][a-z-]{2,}", text))
    return ((words | {w[:-1] for w in words if w.endswith("s")}) -
            _STOP_TOKENS) | _concepts(text)


def _marker_present(markers, text_low):
    for m in markers:
        if m.isascii() and m.replace("-", "").replace(" ", "").isalpha():
            if re.search(rf"\b{re.escape(m)}\b", text_low):
                # female 含 male：\bmale\b 不会命中 female，安全
                return True
        elif m in text_low:
            return True
    return False


_FIGURE_LABEL = re.compile(r"(?:figure|fig\.?|图)\s*(\d+)([a-z])?(?![a-z0-9])", re.I)
_PANEL_LABEL = re.compile(
    r"(?:panel|面板)\s*([a-z])(?![a-z])|\(([a-z])\)|"
    r"(?:figure|fig\.?|图)\s*\d+([a-z])(?![a-z])", re.I)


def _chart_scope(claim, ev_list):
    """先约束图号和面板，再找指标和值，避免借用其他面板的数字。"""
    body = _norm_text(claim.get("text"))
    label = _FIGURE_LABEL.search(body)
    panel_label = _PANEL_LABEL.search(body)
    if not (claim.get("field") == "figure" or label or panel_label or
            any(e.get("source_type") == "chart" for e in ev_list)):
        return ev_list, None
    fig = str(claim.get("figure_no") or (label.group(1) if label else ""))
    named = next((v for v in panel_label.groups() if v), "") if panel_label else ""
    panel = _norm_text(str(claim.get("panel") or named))
    if label and label.group(1) != fig:
        return [], "figure_mismatch"
    if named and named != panel:
        return [], "panel_mismatch"
    selected = []
    for ev in ev_list:
        text = _norm_text(ev["text"])
        number = str(ev.get("figure_no") or "")
        if fig and number and fig != number:
            continue
        labels = list(_FIGURE_LABEL.finditer(text))
        if fig and labels:
            text = " ".join(text[m.start():n.start() if n else None]
                            for m, n in zip(labels, labels[1:] + [None])
                            if m.group(1) == fig)
        elif fig and not number:
            continue
        if panel:
            metadata = _norm_text(str(ev.get("panel") or ""))
            if metadata and panel != metadata:
                continue
            sections = list(_PANEL_LABEL.finditer(text))
            if sections:
                text = " ".join(text[m.start():n.start() if n else None]
                                for m, n in zip(sections, sections[1:] + [None])
                                if panel in m.groups())
            elif not metadata:
                continue
        if text:
            selected.append(dict(ev, text=text))
    return selected, None if selected else ("panel_mismatch" if panel else "figure_mismatch")


def _numeric_context(text, start, end):
    # 保持与数值索引同一坐标系。数字之间的逗号、小数点不是句界。
    left = re.split(r"[。;!?！？]|(?<!\d)\.|\.(?!\d)", text[:start])[-1]
    right = re.split(r"[。;!?！？]|(?<!\d)\.|\.(?!\d)", text[end:])[0]
    # 并列的两组计数也要单独检查人群归属。
    # between X and Y 是共用指标、单位的区间，不是两组独立观察。
    between = re.search(r"\bbetween\s+[+-]?[\d,.]+\s+and\s*$", left)
    if re.search(r"\d", left) and not between:
        left = re.split(r"\band\b|,\s+|，", left)[-1]
    if re.search(r"\d", right) and not re.search(r"\bbetween\s*$", left):
        right = re.split(r"\band\b|,\s+|，", right)[0]
    return left[-180:], right[:180]


def _unit_matches(unit, category, left, right, context, fraction=False):
    if category:
        if re.match(r"\s*(?:%|岁|年|个?月|years?\b|months?\b|weeks?\b|days?\b)", right):
            return False
        distances = []
        for cat, keywords in _CATEGORY_KEYWORDS.items():
            for kw in keywords:
                for m in re.finditer(re.escape(kw), left):
                    distances.append((len(left) - m.end(), cat))
                if kw in right:
                    distances.append((right.index(kw), cat))
        if distances and min(distances)[0] <= 60 and min(distances)[1] != category:
            return False
    if "%" in unit and not fraction and not re.match(r"\s*(?:%|percent)", right):
        return False
    if re.search(r"/(?:年|yr|year)|per year", unit) and not re.search(
            r"每年|/年|annual|yearly|(?:per|/)\s*(?:year|yr)|y(?:ear)?-1", context):
        return False
    if unit in ("年", "岁", "years", "year") and re.search(
            r"^\s*(?:months?|weeks?|days?|个月|月|天|周)", right):
        return False
    if unit in ("月", "个月", "months") and re.match(r"\s*(?:years?|年|岁)", right):
        return False
    metric_unit = re.match(r"(?:cm|mm|m)[23]?(?=$|/|\s)", unit)
    if metric_unit and not re.match(r"\s*" + metric_unit.group() + r"(?![a-z0-9])", right):
        return False
    return True


def _time_matches(time, context):
    """结构化时间点与断言值须在相同局部上下文内，量纲也要一致。"""
    for n, _, end, _ in _numbers_with_spans(time):
        unit = re.match(r"\s*(年|岁|个?月|years?|months?)", time[end:])
        suffix = unit.group(1).rstrip("s") if unit else ""
        suffix = {"year": "年", "month": "月"}.get(suffix, suffix)
        if not any(v == n and _unit_matches(suffix, "", "", context[e:], context)
                   for v, _, e, _ in _numbers_with_spans(context)):
            return False
    return True


def _supports(claim, ev_list):
    """(ok, reasons, contributing_ids)：ev_list 联合是否直接支持断言。"""
    reasons = []
    if not ev_list:
        return False, ["missing_citation"], []
    doc = claim.get("doc_id") or ""
    for e in ev_list:
        if doc and e["doc_id"] != doc:
            reasons.append("wrong_attribution")
        section = e.get("section") or "body"
        if section in _NON_DIRECT and \
                _NON_DIRECT[section] != (claim.get("field") or ""):
            reasons.append("non_direct_section")
    if reasons:
        return False, sorted(set(reasons)), []
    ev_list, error = _chart_scope(claim, ev_list)
    if error:
        return False, [error], []
    evidence = [(ev["evidence_id"], _norm_text(ev["text"])) for ev in ev_list]
    ev_low = " ".join(text for _, text in evidence)
    claim_scope = " ".join(str(claim.get(k) or "") for k in
                           ("object", "metric", "time", "qualifiers",
                            "relation", "text"))
    scope_low = _norm_text(claim_scope)
    # 作者-年份归属：结论点名的作者年份须与证据文献一致
    for m in re.finditer(r"([A-Za-zÀ-ÿ]{2,})\s*((?:19|20)\d{2})",
                         claim_scope):
        author, year = _norm_key(m.group(1)), m.group(2)
        if author in ("figure", "table", "panel"):
            continue
        if not any(author in _norm_key(e["doc_id"])
                   and year in _norm_key(e["doc_id"]) for e in ev_list):
            reasons.append("wrong_attribution")
    # 数值支持
    values = []
    raw_value = claim.get("value")
    if isinstance(raw_value, (int, float)):
        values.append(float(raw_value))
    elif isinstance(raw_value, str) and re.search(r"\d", raw_value):
        values.extend(v for v, _s, _e, _r in _numbers_with_spans(raw_value))
    text_numbers = []
    body = _norm_text(_CITE_RE.sub("", claim.get("text") or ""))
    for v, s, e_, raw in _numbers_with_spans(body):
        before = body[max(0, s - 8):s]
        if re.search(r"(图|表|figure|fig\.|table|panel|面板)\s*$",
                     before, re.I):
            continue
        if 1900 <= v <= 2099 and float(v).is_integer() and (
                str(int(v)) in ev_low
                or any(str(int(v)) in e["doc_id"] for e in ev_list)):
            continue
        text_numbers.append(v)
    check_values = list(dict.fromkeys(values + text_numbers))
    unit = _norm_text(claim.get("unit") or "")
    category = _unit_category(unit, claim_scope)
    metric = _norm_text((claim.get("metric") or "") + " " + (claim.get("object") or ""))
    required = _concepts(metric)
    # 正文给出的具体对象优先于笼统的指标名。背景词和时间不作为数值目标。
    if claim.get("structured"):
        required |= _concepts(body) & {"hippocampus", "amygdala", "white_matter",
                                        "gray_matter", "blue", "red"}
    matched_windows = []
    supporting_ids = set()
    time = _norm_text(claim.get("time"))
    time_numbers = {n for n, *_ in _numbers_with_spans(time)}
    named = re.search(r"([A-Z][a-zA-Z]{2,})\s*(?:cohort\b|队列)", claim.get("object") or "")
    samples = [(eid, text, _numbers_with_spans(text)) for eid, text in evidence]
    for value in dict.fromkeys(check_values + sorted(time_numbers)):
        errors = []
        hits = []
        is_time = value in time_numbers and value not in values
        for eid, text, numbers in samples:
            for n, start, end, raw in numbers:
                left, right = _numeric_context(text, start, end)
                window = left + raw + right
                fraction = (not is_time and "%" in unit and abs(n) <= 1 and
                            not re.match(r"\s*(?:%|percent)", right) and
                            bool(re.search(r"\b(?:proportion|fraction)\b|比例|占比", window)))
                if not _value_matches(value, n * 100 if fraction else n, scope_low, window):
                    continue
                if not is_time and time_numbers and not _time_matches(time, window):
                    errors.append("qualifier_mismatch")
                    continue
                if (not is_time and named and body
                        and named.group(1).lower() not in window
                        and (named.group(1).lower() not in doc.lower()
                             or re.search(r"\b[a-z]+\s+cohort\b", window))):
                    errors.append("wrong_attribution")
                    continue
                if not is_time and not _unit_matches(unit, category, left, right, window, fraction):
                    errors.append("unit_mismatch")
                    continue
                if not is_time and required and not required <= _concepts(window):
                    # 图注经常用分号分隔指标和峰值，限已选定的同一面板。
                    if not (claim.get("field") == "figure" and claim.get("panel")
                            and "peak" in _concepts(window) and required <= _concepts(text)):
                        errors.append("unrelated_number")
                        continue
                hits.append((window, eid))
        if not hits:
            reasons.append(errors[0] if errors else "number_not_in_evidence")
        for window, eid in hits:
            matched_windows.append(window)
            supporting_ids.add(eid)
    sentence_context = " ".join(matched_windows)
    if not check_values and not required <= _concepts(ev_low):
        reasons.append("unsupported_qualitative")
    # 对象/限定/时间标记：结论声明的标记在数值语境中缺失且对立标记在场
    context = sentence_context or ev_low
    marker_scope = _norm_text(" ".join(
        str(claim.get(k) or "") for k in ("object", "time", "qualifiers")))
    if claim.get("structured"):
        marker_scope += " " + " ".join(re.findall(
            r"男性|女性|\b(?:male|female|men|women)\b|基线|随访|质控前|质控后",
            body))
    for side_a, side_b in _MARKER_PAIRS:
        for mine, opposite in ((side_a, side_b), (side_b, side_a)):
            if _marker_present(mine, marker_scope) and \
                    not _marker_present(mine, context) and \
                    _marker_present(opposite, context):
                reasons.append("qualifier_mismatch")
    # 定性方向/否定
    relation_scope = scope_low
    rel_field = (claim.get("relation") or "").strip()
    assoc_claim = rel_field in ("相关", "不相关", "正相关", "负相关") or \
        bool(re.search(r"(与|和)[^。；]{0,24}(不相关|相关)(?!系数)",
                       claim.get("text") or ""))
    if assoc_claim and any(k in relation_scope for k in _NEG_ASSOC):
        if not any(k in context for k in _NEG_ASSOC) and \
                any(k in context for k in _POS_ASSOC):
            reasons.append("relation_mismatch")
    elif assoc_claim:
        if any(k in context for k in _NEG_ASSOC):
            reasons.append("relation_mismatch")
    for pos, neg in _DIRECTION_PAIRS:
        claim_pos = _marker_present(pos, relation_scope)
        claim_neg = _marker_present(neg, relation_scope)
        if claim_pos and not claim_neg and \
                _marker_present(neg, context) and \
                not _marker_present(pos, context):
            reasons.append("direction_mismatch")
        if claim_neg and not claim_pos and \
                _marker_present(pos, context) and \
                not _marker_present(neg, context):
            reasons.append("direction_mismatch")
    if assoc_claim and not any(k in context for k in _POS_ASSOC + _NEG_ASSOC):
        reasons.append("relation_mismatch")
    if claim.get("field") == "figure" and claim.get("panel"):
        # 仅单位相同不能证明两个指标相同。
        terms = _tokens(claim.get("metric")) - {"figure", "panel"}
        if terms and not terms & _tokens(ev_low):
            reasons.append("panel_mismatch")
    # 相关性：数值命中须与对象/指标/字段词同语境，拒同页无关数字
    if check_values and matched_windows and not reasons:
        from .p1_retrieval import field_terms
        relevance = (_tokens(claim.get("object") or "")
                     | _tokens(claim.get("metric") or "")
                     | {t.lower() for t in field_terms(
                         claim.get("field") or "")})
        relevance.update(_CATEGORY_KEYWORDS.get(category, ()))
        quote = _norm_text(claim.get("quote") or "")
        if relevance and not required and not any(
                (quote and quote in w) or relevance & _tokens(w)
                or any(t in w for t in relevance if not t.isascii())
                for w in matched_windows):
            reasons.append("unrelated_number")
    # 原句：定性结论（无数值）须有原句或关系标记在证据中
    quote = _norm_text(claim.get("quote") or "").strip('“”"‘’')
    quote_ok = bool(quote) and quote in ev_low
    if not check_values and not quote_ok:
        rel_tokens = _tokens(claim.get("metric") or "") | _tokens(
            claim.get("object") or "")
        if (claim.get("structured") and (quote or not rel_tokens)
                and body.rstrip("。") not in ev_low):
            reasons.append("unsupported_qualitative")
        elif rel_tokens and not (rel_tokens & _tokens(ev_low)):
            reasons.append("unsupported_qualitative")
    if reasons:
        return False, sorted(set(reasons)), []
    # 贡献片段：含数值/原句/对象指标词的引用保留（跨页组完整），
    # 无关引用页剔除（候选/多余页不进正式引用）
    contributing = []
    for e in ev_list:
        e_low = _norm_text(e["text"])
        contributes = False
        if quote_ok and quote in e_low:
            contributes = True
        if check_values and e["evidence_id"] in supporting_ids:
            contributes = True
        if not check_values and (
                _tokens(claim.get("object") or "") & _tokens(e_low)
                or _tokens(claim.get("metric") or "") & _tokens(e_low)):
            contributes = True
        if not contributes and len(ev_list) > 1:
            # 跨页联合：同篇且含对象/字段语境的上下文页保留
            from .p1_retrieval import field_terms
            context_tokens = (_tokens(claim.get("object") or "")
                              | {t.lower() for t in field_terms(
                                  claim.get("field") or "")})
            if context_tokens & _tokens(e_low):
                contributes = True
        if contributes:
            contributing.append(e["evidence_id"])
    if not contributing:
        contributing = [ev_list[0]["evidence_id"]]
    return True, [], contributing


def _verify_single(claim, sent, sent_by_id):
    """返回 (verified_claim|None, reasons, correction|None)。"""
    eids = claim.get("evidence_ids") or []
    illegal = [e for e in eids if e not in sent_by_id]
    legal = [sent_by_id[e] for e in eids if e in sent_by_id]
    if illegal:
        # 虚构引用不纠错放行
        return None, ["fabricated_citation"], None
    if not legal:
        return None, ["missing_citation"], None
    # 文件名不必由模型复写。单条结论只能绑定一篇，同篇跨页仍可联合核查。
    sources = {(e["doc_id"], e.get("pmid")) for e in legal}
    if len(sources) != 1:
        return None, ["wrong_attribution"], None
    source, pmid = next(iter(sources))
    if not claim.get("doc_id"):
        claim = {**claim, "doc_id": source}
    ok, reasons, contributing = _supports(claim, legal)
    if ok:
        verified = dict(claim)
        verified["verified_evidence_ids"] = contributing
        verified["verified_citations"] = [
            _citation_of(sent_by_id[eid]) for eid in contributing]
        verified["support_quote"] = claim.get("quote") or ""
        return verified, [], None
    # 局部纠错：只在送模池内重选直接支持片段（同篇优先，归属不跨篇借数）
    doc = claim["doc_id"]
    candidates = [e for e in sent if e["doc_id"] == doc and e.get("pmid") == pmid]
    scored = []
    for e in candidates:
        if e["evidence_id"] in eids:
            continue
        # 纠错门槛：候选须含原句，或数值+对象/指标同语境，
        # 定性结论须对象与指标词齐全——不许拿同篇无关段落凑支持
        e_low = _norm_text(e["text"])
        quote = _norm_text(claim.get("quote") or "")
        has_value = isinstance(claim.get("value"), (int, float))
        gate = bool(quote and quote in e_low) or has_value or (
            _tokens(claim.get("object") or "") <= _tokens(e_low)
            and _tokens(claim.get("metric") or "") <= _tokens(e_low))
        if not gate:
            continue
        ok2, _r2, contrib2 = _supports(claim, [e])
        if ok2:
            att_field = any(a.get("field") == claim.get("field")
                            for a in e.get("attributions") or [])
            scored.append((0 if att_field else 1,
                           0 if e.get("hit_type") == "main" else 1,
                           e["evidence_id"], contrib2))
    if scored:
        scored.sort()
        verified = dict(claim)
        verified["verified_evidence_ids"] = scored[0][3]
        verified["verified_citations"] = [
            _citation_of(sent_by_id[eid]) for eid in scored[0][3]]
        verified["support_quote"] = claim.get("quote") or ""
        correction = {"claim_id": claim.get("claim_id"),
                      "from": list(eids), "to": scored[0][3],
                      "reason": reasons}
        return verified, [], correction
    return None, reasons, None


def verify_claims(claims, sent, units):
    """逐条核查。返回 verified/dropped/corrections/decisions。"""
    sent_by_id = {e["evidence_id"]: e for e in sent or []}
    verified, dropped, corrections, decisions = [], [], [], []
    for claim in claims or []:
        if _CITE_RE.search(claim["text"]) or _PMID_RE.search(claim["text"]):
            reasons = ["embedded_citation"]
            dropped.append({**claim, "reasons": reasons})
            decisions.append({"claim_id": claim.get("claim_id"),
                              "decision": "dropped", "reasons": reasons})
            continue
        sides = claim.get("sides") or []
        if sides:
            side_results, side_reasons, side_corrections = [], [], []
            docs = set()
            for side in sides:
                sub = dict(claim)
                sub.update({"doc_id": side.get("doc_id") or "",
                            "value": side.get("value"),
                            "unit": side.get("unit") or claim.get("unit"),
                            "object": side.get("object")
                            or claim.get("object"),
                            "evidence_ids": side.get("evidence_ids") or [],
                            "sides": [], "text": ""})
                # 两侧文本数字在整句里，子核查只查该侧数值
                v, reasons, correction = _verify_single(
                    sub, sent, sent_by_id)
                if v:
                    side_results.append(v)
                    docs.add(v["doc_id"])
                    if correction:
                        side_corrections.append(correction)
                else:
                    side_reasons.extend(reasons)
            if len(side_results) == len(sides) and len(docs) >= 2:
                merged = dict(claim)
                merged["verified_evidence_ids"] = list(dict.fromkeys(
                    eid for v in side_results
                    for eid in v["verified_evidence_ids"]))
                merged["verified_citations"] = list({
                    (c.get("source"), str(c.get("page")),
                     str(c.get("pmid") or "")): c
                    for v in side_results
                    for c in v.get("verified_citations") or []}.values())
                merged["verified_sides"] = [
                    {"doc_id": v["doc_id"], "value": v.get("value"),
                     "unit": v.get("unit"),
                     "evidence_ids": v["verified_evidence_ids"]}
                    for v in side_results]
                verified.append(merged)
                corrections.extend(side_corrections)
                decisions.append({"claim_id": claim.get("claim_id"),
                                  "decision": "verified",
                                  "evidence_ids":
                                      merged["verified_evidence_ids"]})
            else:
                reasons = sorted(set(side_reasons)) or ["comparison_incomplete"]
                if len(docs) < 2 and not side_reasons:
                    reasons = ["comparison_incomplete"]
                dropped.append({**claim, "reasons": reasons})
                decisions.append({"claim_id": claim.get("claim_id"),
                                  "decision": "dropped", "reasons": reasons})
            continue
        v, reasons, correction = _verify_single(claim, sent, sent_by_id)
        if v:
            verified.append(v)
            if correction:
                corrections.append(correction)
            decisions.append({"claim_id": claim.get("claim_id"),
                              "decision": "verified",
                              "evidence_ids": v["verified_evidence_ids"],
                              "corrected": bool(correction)})
        else:
            dropped.append({**claim, "reasons": reasons})
            decisions.append({"claim_id": claim.get("claim_id"),
                              "decision": "dropped", "reasons": reasons})
    return {"verified": verified, "dropped": dropped,
            "corrections": corrections, "decisions": decisions}


# ---- 覆盖与终态 --------------------------------------------------------------

def _claim_field_matches(claim, field):
    """字段别名和陈述本身可补足标签，检索时附加的字段不证明已经作答。"""
    label = (claim.get("field") or "").strip()
    label = _FIELD_SYNONYMS.get(label, label)
    if not field or field == label:
        return True
    text = " ".join(str(claim.get(k) or "") for k in ("text", "metric"))
    unit = (claim.get("unit") or "").strip()
    if field == "sample_size":
        return bool(_unit_category(unit) or re.search(
            r"\d\s*(?:人|名|例|位|次扫描|张影像|participants?|subjects?|scans?)"
            r"|(?:样本量|人数|sample size|N)\s*[为=:：]?\s*\d", text, re.I))
    if field == "age":
        return unit == "岁" or bool(re.search(
            r"\d\s*岁|(?:年龄|aged?|years old).{0,10}\d|\d\s*years old", text, re.I))
    if field == "figure":
        return bool(_FIGURE_LABEL.search(text) or re.search(
            r"(?:表|table)\s*\d", text, re.I))
    from .p1_retrieval import FIELDS
    if field not in FIELDS:
        return False
    if label and label not in ("other", "figure") and label in FIELDS:
        return False
    return bool(re.search(FIELDS[field][0], text, re.I))


def _row_matches_task(claim, unit, evidence):
    """旧自由文本无 task_id 时，所答字段和核查后的来源必须同时对应。"""
    if unit.get("ref") or not unit.get("task_sources"):
        return False
    header = re.match(r"^\s*([^:：\n]{1,24})[:：]\s*\S", claim.get("text") or "")
    if header and _asked_fields(header[1])[0] != [unit.get("field")]:
        return False
    if not header and (not unit.get("field") or claim.get("structured")
                       or not _claim_field_matches(claim, unit["field"])):
        return False
    sources = {f"{e['doc_id']} p.{e.get('page')}" for e in evidence}
    if not sources:
        sources = {f"{c.get('source')} p.{c.get('page')}"
                   for c in claim.get("verified_citations") or []}
    return bool(sources.intersection(unit["task_sources"]))


def _claim_covers_unit(claim, unit, sent_by_id):
    # 补答轮的 E 编号可能重用，保留的结论只认原轮核查后的来源。
    evidence = [] if claim.get("preserved") else [
        sent_by_id[eid] for eid in claim.get("verified_evidence_ids") or []
        if eid in sent_by_id]
    task = unit.get("task_id")
    if task:
        assigned = claim.get("task_id")
        if assigned and assigned != task:
            return False
        if not assigned and not (unit.get("field") and unit.get("doc_id")):
            task_ids = (set(claim.get("verified_task_ids") or [])
                        if claim.get("preserved") else
                        {a.get("task_id") for e in evidence
                         for a in e.get("attributions") or [] if a.get("task_id")})
            # 同页可有多条检索归属。旧表格仍须同时对上标题、核查页与任务。
            if task not in task_ids and not _row_matches_task(claim, unit, evidence):
                return False
    if not _claim_field_matches(claim, unit.get("field")):
        return False
    if unit.get("figure_no"):
        label = _FIGURE_LABEL.search(claim.get("text") or "")
        number = claim.get("figure_no") or (label.group(1) if label else "")
        if str(number) != unit["figure_no"]:
            return False
    if unit.get("qualifiers"):
        scope = _norm_text(" ".join(str(claim.get(k) or "") for k in
                                    ("text", "object", "time", "qualifiers")))
        for qualifier in unit["qualifiers"]:
            markers = next(group for pair in _MARKER_PAIRS
                           for group in pair if qualifier in group)
            if not _marker_present(markers, scope):
                return False
    sources = {e["doc_id"] for e in evidence}
    if not sources:
        sources = {c.get("source") for c in claim.get("verified_citations") or []}
    sides = claim.get("verified_sides") or []
    if sides:
        docs = {s["doc_id"] for s in sides if s.get("doc_id")}
        if len(docs) < 2 or (sources and not docs <= sources):
            return False
    elif claim.get("doc_id"):
        docs = {claim["doc_id"]}
        if sources and not docs <= sources:
            return False
    else:
        docs = sources if len(sources) == 1 else set()
    if unit.get("doc_id"):
        return unit["doc_id"] in docs
    if unit.get("ref"):
        return any(_unit_doc_matches(d, unit["ref"]) for d in docs if d)
    return True


def coverage(units, verified, dropped, declared_missing, sent):
    sent_by_id = {e["evidence_id"]: e for e in sent or []}
    field_results, missing = [], []
    for unit in units:
        covering = [c for c in verified
                    if _claim_covers_unit(c, unit, sent_by_id)]
        if covering and not unit.get("ambiguous"):
            field_results.append({**unit, "status": "answered",
                                  "claim_ids": [c["claim_id"]
                                                for c in covering]})
            continue
        reason = "ambiguous_document" if unit.get("ambiguous") else ""
        if not reason:
            for d in declared_missing or []:
                if (d.get("field") == unit.get("field")
                        and (not d.get("doc_id")
                             or d.get("doc_id") == unit.get("doc_id"))
                        and (not d.get("task_id")
                             or d.get("task_id") == unit.get("task_id"))):
                    reason = d.get("reason") or "no_evidence"
                    break
        if not reason and any(
                _claim_covers_unit({**d, "verified_evidence_ids":
                                    d.get("evidence_ids") or []},
                                   unit, sent_by_id)
                for d in dropped or []):
            reason = "unverified_dropped"
        reason = reason or "not_addressed"
        entry = {**unit, "status": "missing", "reason": reason,
                 "claim_ids": [c["claim_id"] for c in covering]}
        field_results.append(entry)
        missing.append(entry)
    return field_results, missing


def decide_status(*, core_total, core_covered, dependency_error="",
                  missing_user_input=False):
    """四终态真值表（执行书 P2）。"""
    if dependency_error:
        return "error"
    if missing_user_input:
        return "refused"
    if core_total and core_covered >= core_total:
        return "verified"
    if core_covered:
        return "partial"
    return "refused"


# ---- 引用渲染 ----------------------------------------------------------------

_REASON_ZH = {
    "no_evidence": "证据不足", "not_addressed": "未作回答",
    "unverified_dropped": "结论未通过核查", "ambiguous_document": "文献无法消歧",
    "missing_user_input": "缺少必需的个体输入",
    "unverified_additional": "未核实附加断言已移除",
}


def _citation_of(ev):
    if ev.get("source_type") == "pubmed" or ev.get("doc_id") == "PubMed":
        return {"source": "PubMed", "pmid": ev.get("pmid") or ""}
    return {"source": ev["doc_id"], "page": ev.get("page")}


def _citation_marker(citation):
    if citation.get("source") == "PubMed":
        return f"PubMed PMID:{citation.get('pmid', '')}"
    return f"[来源：{citation['source']} p.{citation.get('page')}]"


def render_answer(verified, background, missing, status,
                  sent=None, refusal_reason=""):
    """由核查映射生成正文与 actual_citations，并反向解析核对。"""
    sent_by_id = {e["evidence_id"]: e for e in sent or []}
    if status == "refused":
        text = REFUSAL
        if refusal_reason == "missing_user_input":
            text += "请补充完成该请求所必需的个体信息后重试。"
        return text, [], [], {"ok": True, "citations_in_text": [],
                              "mapping_citations": []}
    if status == "error":
        return ("系统暂时不可用，请稍后重试。", [], [],
                {"ok": True, "citations_in_text": [],
                 "mapping_citations": []})
    lines, mapping, actual, seen = [], [], [], set()

    def render_claim(claim):
        # E 编号只在生成该条结论的请求内有效。优先使用核查当轮的快照。
        snapshot = claim.get("verified_citations") or []
        if not snapshot and not claim.get("preserved"):
            snapshot = [_citation_of(sent_by_id[eid])
                        for eid in claim.get("verified_evidence_ids") or []
                        if eid in sent_by_id]
        citations = []
        for cit in snapshot:
            if cit not in citations:
                citations.append(cit)
        body = (claim.get("text") or "").lstrip().rstrip("。；;")
        markers = "".join(_citation_marker(c) for c in citations)
        mapping.append({"claim_id": claim.get("claim_id"),
                        "evidence_round": claim.get("evidence_round", 1),
                        "evidence_ids": claim.get(
                            "verified_evidence_ids") or [],
                        "citations": citations})
        for cit in citations:
            key = (cit.get("source"), str(cit.get("page")),
                   str(cit.get("pmid") or ""))
            if key not in seen:
                seen.add(key)
                actual.append(cit)
        return (f"{claim.get('prefix') or ''}{body}{markers}"
                f"{claim.get('terminal', '。')}")

    for claim in verified or []:
        lines.append(render_claim(claim))
    text = "".join(lines)
    bg = [c for c in background or []]
    if bg:
        text += "\n\n背景：" + "".join(render_claim(c) for c in bg)
    if status == "partial" and missing:
        items = []
        for m in missing:
            label = m.get("label") or m.get("field") or "部分内容"
            reason = _REASON_ZH.get(m.get("reason") or "", "")
            items.append(f"{label}（{reason}）" if reason else label)
        text += ("\n\n【部分回答】以下内容因证据不足，本次未作回答："
                 + "；".join(items))
    # 反向解析：正文引用集合 == 映射引用集合 == actual_citations
    in_text = {(m.group(1), m.group(2), "") for m in _CITE_RE.finditer(text)}
    in_text |= {("PubMed", "None", pmid) for pmid in _PMID_RE.findall(text)}
    mapping_keys = {(c.get("source"), str(c.get("page")),
                     str(c.get("pmid") or ""))
                    for entry in mapping for c in entry["citations"]}
    actual_keys = {(c.get("source"), str(c.get("page")),
                    str(c.get("pmid") or "")) for c in actual}
    check = {"ok": in_text == mapping_keys == actual_keys,
             "citations_in_text": sorted(map(str, in_text)),
             "mapping_citations": sorted(map(str, mapping_keys))}
    return text, actual, mapping, check


# ---- 主流程 ------------------------------------------------------------------

def process_draft(draft, *, query, subtasks, sent, tool_status="",
                  dependency_error="", missing_user_input=False,
                  degradations=None, preserved_claims=None, evidence_round=None):
    """草稿 -> 核查 -> 覆盖 -> 终态 -> 渲染。agent verifier 与离线
    对照共用同一入口，保证提示词/核查/渲染/响应转换共用结构化结果。"""
    units = expected_units(query, subtasks, sent, degradations)
    base_detail = {
        "tool_status": tool_status or "",
        "evidence_status": "sufficient" if sent else "empty",
        "subtask_complete": None,
        "final_status": "", "reason": "",
    }
    if dependency_error:
        text, actual, mapping, check = render_answer(
            [], [], [], "error", sent)
        return {"status": "error", "final": text,
                "actual_citations": actual, "claims": [], "decisions": [],
                "corrections": [], "field_results": [], "missing_units": units,
                "format_ok": False, "render_check": check,
                "status_detail": {**base_detail, "final_status": "error",
                                  "reason": dependency_error},
                "verify_failures": [{"subtask_id": "",
                                     "reason": dependency_error}],
                "unverified_additional": [], "declared_missing": []}
    parsed = parse_structured(draft)
    refusal_segments, additional = [], []
    if parsed["ok"]:
        claims, background = parsed["claims"], parsed["background"]
        declared_missing = parsed["declared_missing"]
        refusal_flag = parsed["refusal"]
        format_ok = not parsed.get("error")
    elif parsed["error"] == "no_json":
        extracted = extract_free_text_claims(draft, sent)
        claims = extracted["claims"]
        background = []
        declared_missing = []
        refusal_segments = extracted["refusal_segments"]
        additional = extracted["unverified_additional"]
        refusal_flag = bool(refusal_segments) and not claims
        format_ok = bool(claims)
    else:
        # 截断的 JSON 不能从残片中抽取自由文本引用。
        claims, background, declared_missing = [], [], []
        refusal_flag = format_ok = False
    preserved = [{**c, "preserved": True} for c in preserved_claims or []]
    if evidence_round is None:
        evidence_round = 1 + max((c.get("evidence_round", 1) for c in preserved),
                                 default=0)
    ids = {c["claim_id"] for c in preserved}
    for idx, c in enumerate(claims + background, start=1):
        c["evidence_round"] = evidence_round
        if c["claim_id"] in ids:
            candidate = f"r{evidence_round}-c{idx}"
            while candidate in ids:
                candidate += "_"
            c["claim_id"] = candidate
        ids.add(c["claim_id"])
    if p2_enabled("verify"):
        core = verify_claims(claims, sent, units)
        bg = verify_claims(background, sent, units)
    else:
        core = {"verified": claims, "dropped": [], "corrections": [],
                "decisions": []}
        bg = {"verified": background, "dropped": [], "corrections": [],
              "decisions": []}
    sent_by_id = {e["evidence_id"]: e for e in sent}
    for claim in core["verified"]:
        claim["verified_task_ids"] = sorted({
            a["task_id"] for eid in claim.get("verified_evidence_ids") or []
            for a in sent_by_id[eid].get("attributions") or [] if a.get("task_id")})
    verified, seen_keys = [], set()
    for pc in preserved + core["verified"]:
        key = (pc.get("task_id"), pc.get("field"), pc.get("doc_id"), pc.get("text"))
        if key not in seen_keys:
            verified.append(pc)
            seen_keys.add(key)
    field_results, missing = coverage(
        units, verified, core["dropped"], declared_missing, sent)
    core_covered = len(units) - len(missing)
    status = decide_status(core_total=len(units), core_covered=core_covered,
                           missing_user_input=missing_user_input)
    format_error = parsed.get("error", "") if parsed.get("error") != "no_json" else ""
    if format_error and not verified and not missing_user_input:
        status = "error"
    dropped_core = [d for d in core["dropped"]
                    if (d.get("task_id"), d.get("field"), d.get("doc_id"),
                        d.get("text")) not in seen_keys]
    if status == "verified" and (dropped_core or format_error):
        # 有结论未通过核查被删：不得 verified，保留可核实部分标缺项
        status = "partial"
        missing = missing + [{"unit_id": "dropped", "task_id": "",
                              "field": "", "doc_id": "",
                              "label": "未通过核查的结论",
                              "reason": "unverified_dropped",
                              "status": "missing", "claim_ids": []}]
    if status == "verified" and additional:
        # 正文无未核实附加断言才 verified；附加断言已移除并标缺项
        status = "partial"
        missing = missing + [{"unit_id": "additional", "task_id": "",
                              "field": "", "doc_id": "",
                              "label": "未核实附加断言",
                              "reason": "unverified_additional",
                              "status": "missing", "claim_ids": []}]
    if status == "refused" and verified and not missing_user_input:
        # 有已核查结论（如歧义文献下单篇结论）不得整题拒答丢弃：
        # 保留可核实部分，缺项标歧义/未覆盖
        status = "partial"
    if status == "refused":
        verified_render, bg_render = [], []
    else:
        verified_render, bg_render = verified, bg["verified"]
    refusal_reason = "missing_user_input" if missing_user_input else ""
    text, actual, mapping, check = render_answer(
        verified_render, bg_render, missing, status, sent,
        refusal_reason=refusal_reason)
    evidence_status = ("sufficient" if core_covered == len(units) and units
                       else "insufficient" if sent else "empty")
    subtask_complete = None
    if subtasks:
        subtask_complete = core_covered == len(units)
    verify_failures = []
    if format_error:
        verify_failures.append({"subtask_id": "", "reason": format_error})
    for m in missing:
        if m.get("task_id"):
            verify_failures.append({"subtask_id": m["task_id"],
                                    "reason": "insufficient_evidence"})
    for d in core["dropped"]:
        verify_failures.append({
            "subtask_id": d.get("task_id") or "",
            "reason": (d.get("reasons") or ["unverified"])[0]})
    if not verified and not core["dropped"] and additional \
            and status in ("refused", "partial"):
        verify_failures.append({"subtask_id": "",
                                "reason": "missing_citation"})
    return {
        "status": status, "final": text, "actual_citations": actual,
        "claims": verified, "background_claims": bg["verified"],
        "dropped_claims": core["dropped"],
        "decisions": core["decisions"] + bg["decisions"],
        "corrections": core["corrections"] + bg["corrections"],
        "field_results": field_results, "missing_units": missing,
        "format_ok": format_ok, "refusal_flag": refusal_flag,
        "format_error": format_error,
        "draft_chars": len(draft or ""),
        "render_check": check, "citation_mapping": mapping,
        "status_detail": {**base_detail,
                          "evidence_status": evidence_status,
                          "subtask_complete": subtask_complete,
                          "final_status": status,
                          "reason": refusal_reason or format_error},
        "verify_failures": verify_failures,
        "unverified_additional": additional,
        "declared_missing": declared_missing,
        "units": units,
    }


def joint_acceptance(baseline, candidate):
    """联合改善判定：事实引证覆盖或完整正确至少一项严格提高、另一项
    不降；引用分母为零（删引）、拒答退化、误拒增加均不通过。
    全拒/少答/删引负对照靠此拦截。指标为 (分子, 分母)。"""
    reasons = []

    def cmp_frac(a, b):
        # a ? b，整数交叉相乘
        return a[0] * b[1] - b[0] * a[1]

    for key in ("fact_coverage", "fully_correct", "citation_hit",
                "refusal_correct"):
        if candidate[key][1] == 0:
            reasons.append(f"{key}_denominator_zero")
    if reasons:
        return False, reasons
    fact_delta = cmp_frac(candidate["fact_coverage"],
                          baseline["fact_coverage"])
    fully_delta = cmp_frac(candidate["fully_correct"],
                           baseline["fully_correct"])
    if not (fact_delta > 0 or fully_delta > 0):
        reasons.append("no_strict_improvement")
    if fact_delta < 0 or fully_delta < 0:
        reasons.append("joint_decline")
    if cmp_frac(candidate["citation_hit"], baseline["citation_hit"]) < 0:
        reasons.append("citation_decline")
    if cmp_frac(candidate["refusal_correct"],
                baseline["refusal_correct"]) < 0:
        reasons.append("refusal_decline")
    if cmp_frac(candidate["false_refusal"],
                baseline["false_refusal"]) > 0:
        reasons.append("false_refusal_increase")
    return not reasons, reasons
