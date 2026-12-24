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


def expected_units(query, subtasks, sent, degradations=None):
    """核心单元：有子任务按子任务，否则按（文献 × 所问字段）。

    文献指代消歧不了时标 ambiguous，不把两篇结果拼成一篇。
    """
    units = []
    if subtasks:
        for st in subtasks:
            doc = ""
            for eid in st.get("evidence_ids") or []:
                m = re.match(r"^(.*) p\.(\?|\d+)$", str(eid))
                if m:
                    doc = m.group(1)
                    break
            units.append({
                "unit_id": st.get("task_id") or "",
                "task_id": st.get("task_id") or "",
                "field": "", "doc_id": doc,
                "label": st.get("query") or st.get("task_id") or "",
                "ambiguous": False, "comparison": False,
            })
        return units
    from .p1_retrieval import parse_question
    parsed = parse_question(query or "")
    fields = [f["field"] for f in parsed["fields"]] or [""]
    refs = parsed["paper_refs"]
    sent_docs = list(dict.fromkeys(e["doc_id"] for e in sent or []
                                   if e["doc_id"] != "PubMed"))
    ambiguous_flag = any(d.get("kind") == "ambiguous_document"
                         for d in degradations or [])
    if not refs:
        for field in fields:
            units.append({
                "unit_id": f"field:{field}", "task_id": "",
                "field": field, "doc_id": "",
                "label": _FIELD_ZH.get(field, field),
                "ambiguous": False,
                "comparison": False,
            })
        return units
    for ref in refs:
        matched = [d for d in sent_docs if _doc_matches_ref(d, ref)]
        doc = matched[0] if len(matched) == 1 else ""
        ambiguous = len(matched) > 1 or (ambiguous_flag and not matched)
        for field in fields:
            units.append({
                "unit_id": f"{ref['author']}{ref.get('year') or ''}:{field}",
                "task_id": "", "field": field, "doc_id": doc,
                "ref": ref,
                "label": f"{ref.get('author_raw', ref['author'])}"
                         f" {ref.get('year') or ''} 的"
                         f"{_FIELD_ZH.get(field, field)}".strip(),
                "ambiguous": ambiguous,
                "comparison": bool(parsed["comparison"]["is_comparison"]),
            })
    return units


def structured_instruction(units, sent, feedback=None, preserved=None):
    """回答员结构化输出指令（追加在原 prompt 后，不改证据与问题）。"""
    unit_lines = "\n".join(
        f"- task_id={u['task_id'] or '-'} field={u['field'] or '-'} "
        f"doc_id={u['doc_id'] or '（按证据归属填写）'}：{u['label']}"
        for u in units) or "- 回答问题的每个部分"
    ev_lines = "\n".join(
        f"- {e['evidence_id']}：{e['doc_id']}"
        + (f" p.{e['page']}" if e.get("page") is not None else
           f" PMID:{e.get('pmid', '')}")
        for e in sent)
    text = (
        "\n\n【结构化回答要求】不要直接写自由文本答案，只输出一个 JSON 对象"
        "（不要代码块标记）。文献片段已按证据编号 E1、E2… 标注。\n"
        "所问字段（每个都必须给出结果或缺失原因，不得漏项、不得删必要结论）：\n"
        + unit_lines + "\n可用证据编号（只能选这些实际提供的编号）：\n"
        + ev_lines + "\n"
        "JSON 结构：{\"fields\":[{\"task_id\":\"\",\"field\":\"字段名\","
        "\"doc_id\":\"论文文件名.pdf\",\"status\":\"answered 或 missing\","
        "\"missing_reason\":\"缺失时写原因，如 no_evidence/ambiguous_document\","
        "\"claims\":[{\"text\":\"完整中文结论句（含数值与单位，不写引用标记）\","
        "\"object\":\"对象/群体\",\"metric\":\"指标\",\"value\":数值或 null,"
        "\"unit\":\"单位\",\"time\":\"时间点或空\",\"qualifiers\":\"限定条件或空\","
        "\"relation\":\"定性关系或空\",\"evidence_ids\":[\"E1\"],"
        "\"quote\":\"支持结论的最短原文句\",\"figure_no\":\"图号或空\","
        "\"panel\":\"面板或空\"}]}],\"background\":[同 claims 结构，仅直接相关"
        "且有据的背景],\"refusal\":false}\n"
        "规则：1) 每条结论的数值、单位、对象、时间、限定必须能在所选证据原文"
        "中找到直接支持；引用错页会被核查删除，宁可选对证据。2) 跨篇比较结论"
        "用 sides 分别给出两侧：\"sides\":[{\"doc_id\":…,\"value\":…,\"unit\":…,"
        "\"evidence_ids\":[…]}]，两侧缺一不可。3) 某字段证据不足就标 missing 并"
        "写原因，不要猜、不要用其他论文/群体的数字替代、不要降低拒答标准。"
        "4) 只有全部核心字段都无据时 refusal 才为 true。5) 问题若有字段清单"
        "之外的部分，另加 field 条目回答，不得遗漏。")
    if preserved:
        text += ("\n上一轮已核查通过的结论会由系统保留，你只需补答下面"
                 "缺失字段，不要改动已通过结论的数值与引用。")
    if feedback:
        text += "\n【补答反馈】" + feedback
    return text


# ---- 结构化解析 / 自由文本抽取 ----------------------------------------------

def _norm_claim(raw, idx, background=False, field="", doc_id="",
                task_id=""):
    if not isinstance(raw, dict):
        return None
    eids = raw.get("evidence_ids") or raw.get("evidence_id") or []
    if isinstance(eids, (str, int)):
        eids = [eids]
    eids = [str(e).strip().upper() if re.fullmatch(r"[Ee]\d+", str(e).strip())
            else str(e).strip() for e in eids if str(e).strip()]
    sides = []
    for s in raw.get("sides") or []:
        if isinstance(s, dict):
            se = s.get("evidence_ids") or []
            if isinstance(se, (str, int)):
                se = [se]
            sides.append({
                "doc_id": str(s.get("doc_id") or ""),
                "value": s.get("value"), "unit": str(s.get("unit") or ""),
                "object": str(s.get("object") or ""),
                "evidence_ids": [str(e).strip().upper() for e in se],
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


def parse_structured(draft):
    """解析模型结构化输出。失败返回 ok=False，调用方走自由文本抽取。"""
    text = (draft or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {"ok": False, "error": "no_json"}
    try:
        data = json.loads(text[start:end + 1])
    except Exception as e:
        return {"ok": False, "error": f"json_parse:{type(e).__name__}"}
    if not isinstance(data, dict):
        return {"ok": False, "error": "not_object"}
    claims, declared_missing, idx = [], [], 0
    for f in data.get("fields") or []:
        if not isinstance(f, dict):
            continue
        fclaims = []
        for raw in f.get("claims") or []:
            idx += 1
            c = _norm_claim(raw, idx, field=f.get("field") or "",
                            doc_id=f.get("doc_id") or "",
                            task_id=f.get("task_id") or "")
            if c and c["text"]:
                claims.append(c)
                fclaims.append(c)
        if f.get("status") == "missing" or not fclaims:
            declared_missing.append({
                "task_id": str(f.get("task_id") or ""),
                "field": str(f.get("field") or ""),
                "doc_id": str(f.get("doc_id") or ""),
                "reason": str(f.get("missing_reason") or "no_evidence"),
            })
    for raw in data.get("claims") or []:
        idx += 1
        c = _norm_claim(raw, idx)
        if c and c["text"]:
            claims.append(c)
    background = []
    for raw in data.get("background") or []:
        idx += 1
        c = _norm_claim(raw, idx, background=True,
                        field=(raw or {}).get("field") or "background")
        if c and c["text"]:
            background.append(c)
    return {"ok": True, "claims": claims, "background": background,
            "declared_missing": declared_missing,
            "refusal": bool(data.get("refusal"))}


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

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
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
                     "patient", "受试者", "参与者", "志愿者", "患者", "纳入"),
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
    (("健康", "healthy"), ("患者", "patient")),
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
    for m in _NUMBER_RE.finditer((text or "").replace("−", "-")):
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


def _value_matches(value, ev_number, claim_text=""):
    tol = _rounding_tol(value)
    if abs(ev_number - value) <= tol:
        return True
    # 百分数与小数等价：41% <-> 0.41
    if abs(ev_number - value / 100.0) <= tol / 100.0 + 1e-9:
        return True
    if abs(ev_number * 100.0 - value) <= tol:
        return True
    # 方向词 + 正值 <-> 负值
    if abs(ev_number + value) <= tol and re.search(
            r"下降|减少|降低|declin|decreas|reduc|lower|增加|上升|升高|"
            r"increas|rise|higher", claim_text or "", re.I):
        return True
    return False


def _unit_category(unit, text=""):
    u = (unit or "").strip().lower()
    for cat, words in _UNIT_CATEGORIES:
        if u in words or any(u == w for w in words):
            return cat
    if u in ("人", "名", "位", "例"):
        return "participants"
    if "扫描" in u:
        return "scans"
    if "访视" in u:
        return "visits"
    if "影像" in u:
        return "images"
    return ""


def _tokens(text):
    return {t for t in re.findall(r"[a-z][a-z-]{2,}", _norm_text(text))
            if t not in _STOP_TOKENS}


def _window(text, start, end, radius=180):
    return text[max(0, start - radius):end + radius]


def _marker_present(markers, text_low):
    for m in markers:
        if m.isascii() and m.replace("-", "").replace(" ", "").isalpha():
            if re.search(rf"\b{re.escape(m)}\b", text_low):
                # female 含 male：\bmale\b 不会命中 female，安全
                return True
        elif m in text_low:
            return True
    return False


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
    ev_text = "\n".join(e["text"] for e in ev_list)
    ev_low = _norm_text(ev_text)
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
    body = _CITE_RE.sub("", claim.get("text") or "")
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
    ev_numbers = _numbers_with_spans(ev_text.replace(",", ""))
    # 原文逗号数字：归一后位置近似即可，窗口取归一文本
    ev_norm_numbers = _numbers_with_spans(ev_low.replace(",", ""))
    matched_windows = []
    matched_hits = []
    for v in check_values:
        hits = [(s, e_) for n, s, e_, _r in ev_norm_numbers
                if _value_matches(v, n, claim_scope)]
        if not hits:
            reasons.append("number_not_in_evidence")
        else:
            matched_hits.extend(hits)
            matched_windows.extend(
                _window(ev_low, s, e_) for s, e_ in hits)
    # 句级语境：标记/单位/关系只看数值所在句，拒同段其他句子的词替代
    sentence_context = ""
    if matched_hits:
        # 小数点不是句界：先占位再切句，位置与原文一一对应
        protected = re.sub(r"(?<=\d)\.(?=\d)", "\x00", ev_low)
        spans = [(m.start(), m.end()) for m in re.finditer(
            r"[^.!?。！？]+[.!?。！？]?", protected)]
        picked = []
        for hs, he in matched_hits:
            for ss, se in spans:
                if ss <= hs < se and ev_low[ss:se] not in picked:
                    picked.append(ev_low[ss:se])
        sentence_context = " ".join(picked)
    # 单位类别（受试者 vs 扫描/访视/影像）与分母限定
    category = _unit_category(claim.get("unit") or "")
    if category and check_values and matched_windows:
        own = _CATEGORY_KEYWORDS[category]
        others = {c: kw for c, kw in _CATEGORY_KEYWORDS.items()
                  if c != category}
        # 数值最近的类别词决定其单位归属（如 1,240 scans 不能说成人）
        nearest = []
        for hs, he in matched_hits:
            best = None
            for cat, keywords in _CATEGORY_KEYWORDS.items():
                for kw in keywords:
                    for m in re.finditer(re.escape(kw), ev_low):
                        dist = min(abs(m.start() - he), abs(hs - m.end()))
                        if dist <= 60 and (best is None or dist < best[0]):
                            best = (dist, cat)
            if best:
                nearest.append(best[1])
        if nearest and category not in nearest:
            reasons.append("unit_mismatch")
    if (claim.get("unit") or "").strip() in ("%", "％") and check_values \
            and matched_windows:
        if not any("%" in w or "percent" in w for w in matched_windows):
            reasons.append("unit_mismatch")
    # 对象/限定/时间标记：结论声明的标记在数值语境中缺失且对立标记在场
    context = sentence_context or ev_low
    marker_scope = _norm_text(" ".join(
        str(claim.get(k) or "") for k in ("object", "time", "qualifiers")))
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
    # 图表：图号/面板/指标所在面板段
    fig_no = str(claim.get("figure_no") or "")
    panel = str(claim.get("panel") or "").strip().upper()
    is_chart_claim = (claim.get("field") == "figure"
                      or any(e.get("source_type") == "chart"
                             for e in ev_list)
                      or bool(re.search(r"图\s*\d|figure\s*\d|面板|panel",
                                        claim.get("text") or "", re.I)))
    if not is_chart_claim:
        fig_no, panel = "", ""
    if fig_no:
        if not re.search(rf"(?:figure|fig\.|图)\s*{re.escape(fig_no)}\b",
                         ev_low) and not any(
                e.get("figure_no") == fig_no for e in ev_list):
            reasons.append("figure_mismatch")
    if panel:
        segments = re.split(r"panel\s*([a-z])\b", ev_low)
        panel_text = ""
        for i in range(1, len(segments) - 1, 2):
            if segments[i].upper() == panel:
                panel_text = segments[i + 1]
        if not panel_text:
            reasons.append("panel_mismatch")
        else:
            metric_tokens = _tokens(claim.get("metric") or "")
            unit = (claim.get("unit") or "").lower()
            if metric_tokens and not (metric_tokens & _tokens(panel_text)) \
                    and (not unit or unit not in panel_text):
                reasons.append("panel_mismatch")
    # 相关性：数值命中须与对象/指标/字段词同语境，拒同页无关数字
    if check_values and matched_windows and not reasons:
        from .p1_retrieval import field_terms
        relevance = (_tokens(claim.get("object") or "")
                     | _tokens(claim.get("metric") or "")
                     | {t.lower() for t in field_terms(
                         claim.get("field") or "")})
        quote_tokens = _tokens(claim.get("quote") or "")
        if relevance and not any(
                (relevance | quote_tokens) & _tokens(w)
                or any(t in w for t in relevance if not t.isascii())
                for w in matched_windows):
            reasons.append("unrelated_number")
    # 原句：定性结论（无数值）须有原句或关系标记在证据中
    quote = _norm_text(claim.get("quote") or "")
    quote_ok = bool(quote) and quote in ev_low
    if not check_values and not quote_ok:
        rel_tokens = _tokens(claim.get("metric") or "") | _tokens(
            claim.get("object") or "")
        if rel_tokens and not (rel_tokens & _tokens(ev_low)):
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
        if check_values and any(
                _value_matches(v, n, claim_scope)
                for v in check_values
                for n, _s, _e, _r in _numbers_with_spans(
                    e_low.replace(",", ""))):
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
    ok, reasons, contributing = _supports(claim, legal)
    if ok:
        verified = dict(claim)
        verified["verified_evidence_ids"] = contributing
        verified["verified_citations"] = [
            _citation_of(sent_by_id[eid]) for eid in contributing]
        verified["support_quote"] = claim.get("quote") or ""
        return verified, [], None
    # 局部纠错：只在送模池内重选直接支持片段（同篇优先，归属不跨篇借数）
    doc = claim.get("doc_id") or ""
    candidates = [e for e in sent if not doc or e["doc_id"] == doc]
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

def _claim_covers_unit(claim, unit, sent_by_id):
    if unit.get("task_id"):
        if claim.get("task_id") == unit["task_id"]:
            return True
        for eid in claim.get("verified_evidence_ids") or []:
            ev = sent_by_id.get(eid) or {}
            if any(a.get("task_id") == unit["task_id"]
                   for a in ev.get("attributions") or []):
                return True
        return bool(unit.get("doc_id")
                    and claim.get("doc_id") == unit["doc_id"]
                    and not claim.get("task_id"))
    field_ok = (not unit.get("field") or not claim.get("field")
                or claim.get("field") == unit["field"]
                or claim.get("field") == "other")
    if not field_ok:
        unit_field_by_unit = {"岁": "age", "人": "sample_size",
                              "名": "sample_size", "例": "sample_size"}
        if unit_field_by_unit.get((claim.get("unit") or "").strip()) \
                == unit.get("field"):
            field_ok = True
        # 带数值/关系的结论本身就是结果（如图表峰值结论覆盖 result）
        if unit.get("field") == "result" and (
                claim.get("value") is not None or claim.get("relation")):
            field_ok = True
    if not field_ok:
        # 证据归属字段对上也算覆盖（模型 field 标签写错时不丢结论）
        field_ok = any(
            a.get("field") == unit.get("field")
            for eid in claim.get("verified_evidence_ids") or []
            for a in (sent_by_id.get(eid) or {}).get("attributions") or [])
    if not field_ok:
        return False
    sides = claim.get("verified_sides") or []
    if unit.get("comparison") and not unit.get("doc_id"):
        docs = {s["doc_id"] for s in sides} or {claim.get("doc_id")}
        return len([d for d in docs if d]) >= 2
    if unit.get("doc_id"):
        if claim.get("doc_id") == unit["doc_id"]:
            return True
        return any(s["doc_id"] == unit["doc_id"] for s in sides)
    if unit.get("ref"):
        return _doc_matches_ref(claim.get("doc_id") or "", unit["ref"]) \
            or any(_doc_matches_ref(s["doc_id"], unit["ref"]) for s in sides)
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
        citations = []
        for eid in claim.get("verified_evidence_ids") or []:
            ev = sent_by_id.get(eid)
            if ev is None:
                continue
            cit = _citation_of(ev)
            if cit not in citations:
                citations.append(cit)
        for cit in claim.get("verified_citations") or []:
            if cit not in citations:
                citations.append(cit)
        body = (claim.get("text") or "").lstrip().rstrip("。；;")
        markers = "".join(_citation_marker(c) for c in citations)
        mapping.append({"claim_id": claim.get("claim_id"),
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
                  degradations=None, preserved_claims=None):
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
        format_ok = True
    else:
        extracted = extract_free_text_claims(draft, sent)
        claims = extracted["claims"]
        background = []
        declared_missing = []
        refusal_segments = extracted["refusal_segments"]
        additional = extracted["unverified_additional"]
        refusal_flag = bool(refusal_segments) and not claims
        format_ok = bool(claims)
    if p2_enabled("verify"):
        core = verify_claims(claims, sent, units)
        bg = verify_claims(background, sent, units)
    else:
        core = {"verified": claims, "dropped": [], "corrections": [],
                "decisions": []}
        bg = {"verified": background, "dropped": [], "corrections": [],
              "decisions": []}
    verified = list(core["verified"])
    # 上一轮已支持结论沿用原证据 ID/引用合并（补检重答不丢已答部分）
    seen_keys = {(c.get("field"), c.get("doc_id"), c.get("text"))
                 for c in verified}
    for pc in preserved_claims or []:
        key = (pc.get("field"), pc.get("doc_id"), pc.get("text"))
        if key not in seen_keys:
            verified.append(pc)
            seen_keys.add(key)
    field_results, missing = coverage(
        units, verified, core["dropped"], declared_missing, sent)
    core_covered = len(units) - len(missing)
    status = decide_status(core_total=len(units), core_covered=core_covered,
                           missing_user_input=missing_user_input)
    dropped_core = [d for d in core["dropped"]
                    if (d.get("field"), d.get("doc_id"), d.get("text"))
                    not in {(c.get("field"), c.get("doc_id"),
                             c.get("text")) for c in verified}]
    if status == "verified" and dropped_core:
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
        "render_check": check, "citation_mapping": mapping,
        "status_detail": {**base_detail,
                          "evidence_status": evidence_status,
                          "subtask_complete": subtask_complete,
                          "final_status": status,
                          "reason": refusal_reason},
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
