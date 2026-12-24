"""P0 新评分器：断言级内容+证据同指评分（与原评分器并行，不改旧口径）。

规则锁定见 artifacts/s3-remediation/<run_id>/evaluation-plan.md 与
docs/p0-remediation.md。要点：
- 正文按句/分句切断言（保留左闭右开字符区间），引用只归属所在断言；
  事实的内容与指定证据必须在同一断言内同时成立才计联合通过。
- 数值提取前隔离引用括号（文件名+页码）、列表序号、图/表编号、
  文献指代年份；真实年份与样本量按角色保留，不一律删除。
- 单位归一：人数类同义归一，单独 N 不自动等于人数，人数/扫描/访视/
  影像分开；负号与方向词统一；区间两端点、界限、近似按锁定规则；
  绝对容差按原单位，相对容差仅显式带 % 时启用。
- 定性事实给通过/失败/待审及理由；待审不计通过、不剔分母。
- 严格页命中与语义支持分开报告；语义支持仅经复核裁决记入，
  自动评分只标 semantic_candidate 待复核。
- 纯函数、无 I/O、不读题库文件；不得按题号/作者/文件名/数字设特例。
终态、路由、工具口径复用只读兼容版 legacy_scoring，保证互斥终态一致。
"""
import re

from eval import legacy_scoring as _legacy

SCORER_VERSION = "scoring_v2/1.0.0-p0"

_CITE_RE = re.compile(r"(?:\[?来源：)?([^\s\[\]；,：]+\.pdf)\s+p\.(\d+)")
_PMID_RE = re.compile(r"PubMed\s*PMID[:：]?\s*(\d+)")
_NUMBER_RE = re.compile(r"(?<![\d.])-?\d[\d,]*(?:\.\d+)?")
_CLAUSE_SPLIT_RE = re.compile(r"[。！？；;\n]")
# 句内分句边界：仅当分句以引用结尾再跟逗号时才拆（每个带引用的分句
# 是独立断言）；无引用的逗号分句与后文同属一个断言。
_CITE_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\[[^\]]*\.pdf\s+p\.\d+\]|[^\s\[\]；,：]+\.pdf\s+p\.\d+)"
    r"\s*[，,]")

# 单位词表（长词优先）：(正则, 类别)
_UNIT_PATTERNS = [
    (r"名\s*(?:参与者|受试者|患者|对照|志愿者|儿童|成人)", "person"),
    (r"名参与者|名受试者", "person"),
    (r"次\s*(?:MRI\s*)?扫描", "scan"),
    (r"次\s*访视", "visit"),
    (r"张\s*(?:影像|图像|MRI)?", "image"),
    (r"个\s*脑区", "region"),
    (r"个\s*站点", "site"),
    (r"%/年|％/年|%/yr", "percent_per_year"),
    (r"%|％", "percent"),
    (r"参与者|受试者|患者|对照|志愿者", "person"),
    (r"扫描", "scan"),
    (r"访视", "visit"),
    (r"影像|图像", "image"),
    (r"人|名|位", "person"),
    (r"岁", "age_year"),
    (r"天|日", "day"),
    (r"小时|h(?![a-z])", "hour"),
    (r"年", "year"),
    (r"例", "li_ambiguous"),
    (r"次", "event_generic"),
    (r"个|项|种|类|篇|组", "count_generic"),
]
_UNIT_RES = [(re.compile(r"\s*(?:%s)" % p), cls) for p, cls in _UNIT_PATTERNS]

_DOWN_WORDS = ("下降", "减少", "降低", "减小", "衰减", "低于基线")
_UP_WORDS = ("上升", "增加", "升高", "增大", "增长", "高于基线")
_BOUND_LT = ("不到", "小于", "低于", "少于", "<", "＜")
_BOUND_LE = ("至多", "不超过", "≤", "<=")
_BOUND_GT = ("超过", "大于", "高于", "多于", ">", "＞")
_BOUND_GE = ("至少", "不低于", "≥", ">=")
_APPROX_WORDS = ("约", "大约", "近", "≈", "~", "～")

_GROUP_PAIRS = [
    ("患者", "对照"), ("病例", "对照"), ("男性", "女性"),
    ("儿童", "成人"), ("基线", "随访"), ("治疗组", "安慰剂"),
    ("健康", "患者"), ("青年", "老年"),
]

# 定性方向/评价词与反义（长词优先匹配，处理“不相关”包含“相关”）
_QUAL_PAIRS = [
    ("不相关", "相关"), ("不显著", "显著"), ("无效", "有效"),
    ("增加", "减少"), ("上升", "下降"), ("扩大", "缩小"),
    ("加速", "减速"), ("高于", "低于"), ("优于", "劣于"),
    ("低估", "高估"), ("最早", "最晚"), ("很小", "很大"),
    ("峰值", None), ("相关", "不相关"), ("显著", "不显著"),
    ("有效", "无效"),
]
_STOP_BIGRAMS = {
    "的是", "了的", "在的", "和的", "与的", "对的", "为的", "是的",
    "一个", "一种", "这个", "那个", "进行", "通过", "以及", "或者",
    "研究", "结果", "显示", "表明", "发现", "其中", "分别", "共计",
    "总共", "纳入", "共纳", "样本", "本量", "量为", "为约", "约为",
    "参与", "与者", "受试", "试者", "患者", "对照", "志愿", "愿者",
    "扫描", "访视", "影像", "图像", "使用", "处理", "耗时",
}
# 注：组别词（患者/对照）不进关键词，单独走组别绑定检查；
# “使用/处理/耗时”保留为弱词会稀释实体判定，故排除，实体靠专名与主体词。


def _mask(text):
    """隔离引用/序号/图号/文献年份，返回等长掩码文本（区间不变）。"""
    chars = list(text or "")

    def blank(s, e):
        for i in range(s, min(e, len(chars))):
            chars[i] = " "

    for m in re.finditer(r"\[[^\]]*\]", text or ""):
        blank(m.start(), m.end())
    for m in _CITE_RE.finditer(text or ""):
        blank(m.start(), m.end())
    for m in _PMID_RE.finditer(text or ""):
        blank(m.start(), m.end())
    for m in re.finditer(r"(?:Figure|Table|图|表)\s*\d+", text or "",
                         re.IGNORECASE):
        blank(m.start(), m.end())
    # 行首列表序号：1. / 2、/ （1）
    for m in re.finditer(r"(?m)^\s*(?:[-*•]\s*)?(?:\d+\s*[.、)]|\(\d+\)|（\d+）)",
                         text or ""):
        blank(m.start(), m.end())
    # 文献指代年份：拉丁作者名后年份（未跟“年”）、括号年份、发表年份
    for m in re.finditer(r"[A-Za-z][A-Za-z\-']+\s+(19|20)\d{2}(?!\s*年)",
                         text or ""):
        blank(m.end() - 4, m.end())
    for m in re.finditer(r"[（(]\s*(?:19|20)\d{2}\s*[）)]", text or ""):
        blank(m.start(), m.end())
    for m in re.finditer(r"(?:19|20)\d{2}\s*年\s*(?:发表|出版|刊登)",
                         text or ""):
        blank(m.start(), m.start() + 4)
    return "".join(chars)


def parse_claims(answer):
    """正文 -> 断言列表 [{span:[s,e], text, citations:[{source,page}]}]。

    按句/分句切分；纯引用分句并入前一断言。区间左闭右开，
    answer[s:e] == text。
    """
    answer = answer or ""
    spans = []
    start = 0
    for m in _CLAUSE_SPLIT_RE.finditer(answer):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(answer)))
    refined = []
    for s0, e0 in spans:
        seg_start = s0
        for m in _CITE_CLAUSE_SPLIT_RE.finditer(answer[s0:e0]):
            refined.append((seg_start, s0 + m.end() - 1))
            seg_start = s0 + m.end()
        refined.append((seg_start, e0))
    spans = refined
    claims = []
    for s, e in spans:
        text = answer[s:e]
        if not text.strip():
            continue
        cites = [{"source": m.group(1), "page": int(m.group(2))}
                 for m in _CITE_RE.finditer(text)]
        cites += [{"source": "PubMed", "pmid": p}
                  for p in _PMID_RE.findall(text)]
        masked = _mask(text).strip(" \t-•*：:，,。；;")
        if claims and cites and not masked:
            prev = claims[-1]
            prev["span"][1] = e
            prev["text"] = answer[prev["span"][0]:e]
            prev["citations"].extend(cites)
            continue
        claims.append({"span": [s, e], "text": text, "citations": cites})
    return claims


def _parse_tolerance(tolerance):
    """返回 (absolute, relative)。相对仅当显式带 %。"""
    if isinstance(tolerance, (int, float)):
        return float(tolerance), 0.0
    if isinstance(tolerance, str):
        m = re.search(r"±\s*(\d+(?:\.\d+)?)\s*%", tolerance)
        if m:
            return 0.0, float(m.group(1)) / 100.0
        m = re.search(r"±\s*(\d+(?:\.\d+)?)", tolerance)
        if m:
            return float(m.group(1)), 0.0
    return 0.0, 0.0


def _direction_before(masked, start):
    window = masked[max(0, start - 10):start]
    down = max((window.rfind(w) for w in _DOWN_WORDS), default=-1)
    up = max((window.rfind(w) for w in _UP_WORDS), default=-1)
    if down < 0 and up < 0:
        return None
    return "down" if down > up else "up"


def _qualifier_before(masked, start):
    window = masked[max(0, start - 6):start]
    for words, name in ((_BOUND_LE, "le"), (_BOUND_GE, "ge"),
                        (_BOUND_LT, "lt"), (_BOUND_GT, "gt")):
        if any(w in window for w in words):
            return name
    if any(w in window for w in _APPROX_WORDS):
        return "approx"
    return "exact"


def _unit_after(masked, end):
    tail = masked[end:end + 14]
    for rx, cls in _UNIT_RES:
        m = rx.match(tail)
        if m:
            # “每年下降 0.6%”类速率在数值前；数值后“%/年”已由词表处理
            return cls, m.group(0)
    return None, ""


def _tokens(text):
    """提取数值 token（先掩码隔离）。每项含值/单位类别/方向/限定/区间。"""
    masked = _mask((text or "").replace("−", "-").replace("－", "-"))
    out = []
    for m in _NUMBER_RE.finditer(masked):
        raw = m.group(0)
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        cls, unit_raw = _unit_after(masked, m.end())
        before = masked[max(0, m.start() - 8):m.start()]
        if re.search(r"\bN\s*=\s*$", before) or re.search(r"\bN\s*为\s*$", before):
            cls = "n_ambiguous"
        # 速率：数值前“每年”或单位 % 且上下文含 /年、每年
        if cls == "percent" and (("每年" in masked[max(0, m.start() - 12):m.start() + 12]
                                  or "年均" in masked[max(0, m.start() - 12):m.start() + 12])
                                 or "/年" in masked[m.end():m.end() + 6]):
            cls = "percent_per_year"
        role = "value"
        if cls == "year" and 1900 <= value <= 2099 and float(value).is_integer():
            role = "year"
        direction = _direction_before(masked, m.start())
        signed = raw.startswith("-")
        eff = value
        if direction == "down" and value > 0:
            eff = -value
        elif direction == "up" and value < 0:
            eff = abs(value)
        out.append({
            "value": value, "eff": eff, "signed": signed,
            "direction": direction, "cls": cls, "unit_raw": unit_raw.strip(),
            "qualifier": _qualifier_before(masked, m.start()),
            "role": role, "span": [m.start(), m.end()], "raw": raw,
        })
    # 区间链接：相邻 token 间有 至/到/-/–/— 连接
    for a, b in zip(out, out[1:]):
        between = masked[a["span"][1]:b["span"][0]]
        if re.search(r"至|到|[-–—~～]", between) and len(between) <= 8:
            a["interval_with_next"] = True
            b["interval_with_prev"] = True
            # 区间端点共用单位：“18-21 岁”中 18 继承岁
            if a["cls"] is None and b["cls"] is not None:
                a["cls"] = b["cls"]
            elif b["cls"] is None and a["cls"] is not None:
                b["cls"] = a["cls"]
    # CI 区间端点无单位时继承同断言内被测量的单位（最近的前置非 % token）
    for i, tok in enumerate(out):
        if tok["cls"] is None and (tok.get("interval_with_next")
                                   or tok.get("interval_with_prev")):
            for prev in reversed(out[:i]):
                if prev["cls"] not in (None, "percent"):
                    tok["cls"] = prev["cls"]
                    break
    return out, masked


def _keywords(text):
    masked = _mask(text or "")
    latin = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}", masked)
             if len(w) >= 3 or w.isupper()}  # 短碎片不作实体词；FA/MRI 等缩略词保留
    bigrams = set()
    cleaned = re.sub(r"参与者|受试者|志愿者|患者|对照|扫描|访视|影像|图像|"
                     r"脑区|站点", " ", masked)
    for seg in re.findall(r"[一-鿿]{2,}", cleaned):
        for i in range(len(seg) - 1):
            bg = seg[i:i + 2]
            if bg not in _STOP_BIGRAMS:
                bigrams.add(bg)
    return latin, bigrams


def _entity_status(fact_text, claim_masked):
    latin, bigrams = _keywords(fact_text)
    claim_lower = claim_masked.lower()
    missing_latin = sorted(w for w in latin if w not in claim_lower)
    if missing_latin:
        return "review", ["entity_unconfirmed:" + ",".join(missing_latin)]
    if not bigrams:
        return "ok", []
    hits = {b for b in bigrams if b in claim_masked}
    if len(hits) >= 2 or len(hits) / len(bigrams) >= 0.34:
        return "ok", []
    if len(hits) == 1 and len(bigrams) <= 4:
        return "ok", []
    return "review", ["entity_unconfirmed"]


def _group_conflict(fact_text, claim_text):
    for a, b in _GROUP_PAIRS:
        for mine, other in ((a, b), (b, a)):
            if mine in fact_text and mine not in claim_text and other in claim_text:
                return True
    return False


_CLASS_COMPAT = {
    # fact 类别 -> (可通过的 claim 类别, 待审的 claim 类别)
    "person": ({"person"}, {"li_ambiguous", "n_ambiguous", "count_generic"}),
    "scan": ({"scan"}, {"event_generic", "li_ambiguous"}),
    "visit": ({"visit"}, {"event_generic", "li_ambiguous"}),
    "image": ({"image"}, {"count_generic"}),
    "percent": ({"percent"}, {"percent_per_year"}),
    "percent_per_year": ({"percent_per_year"}, {"percent"}),
    "age_year": ({"age_year"}, {"year"}),
    "year": ({"year"}, {"age_year"}),
    "day": ({"day"}, set()),
    "hour": ({"hour"}, set()),
    "region": ({"region"}, {"count_generic"}),
    "site": ({"site"}, {"count_generic"}),
    "count_generic": ({"count_generic", "region", "site"}, set()),
    "event_generic": ({"event_generic", "scan", "visit"}, set()),
    "li_ambiguous": ({"li_ambiguous"}, {"person", "scan"}),
    None: (set(), set()),
}


def _match_token(ftok, claim_tokens, tol_abs, tol_rel):
    """单个事实 token 在断言内的匹配：(status, reason)。"""
    best = ("fail", "value_missing")
    for ctok in claim_tokens:
        if ftok["role"] == "year" or ctok["role"] == "year":
            if ftok["role"] == ctok["role"] and ftok["value"] == ctok["value"]:
                return "pass", ""
            continue
        tol = max(tol_abs, abs(ftok["eff"]) * tol_rel)
        mag_match = abs(abs(ctok["eff"]) - abs(ftok["eff"])) <= tol
        eff_match = abs(ctok["eff"] - ftok["eff"]) <= tol
        if not mag_match and ftok["qualifier"] in ("lt", "le", "gt", "ge"):
            # 界限事实：答界内具体值/更严界限待审，更松界限失败
            if ctok["qualifier"] == "exact" and _inside_bound(
                    ftok["qualifier"], ftok["eff"], ctok["eff"]):
                if best[0] != "pass":
                    best = ("review", "bound_inside_value")
                continue
            if ctok["qualifier"] == ftok["qualifier"]:
                stricter = (ctok["eff"] < ftok["eff"]) if ftok["qualifier"] in (
                    "lt", "le") else (ctok["eff"] > ftok["eff"])
                cand = ("review", "bound_stricter") if stricter else (
                    "fail", "bound_weaker")
                if cand[0] == "review":
                    best = cand
                continue
        if not mag_match:
            continue
        # 单位类别
        ok_cls, review_cls = _CLASS_COMPAT.get(ftok["cls"], (set(), set()))
        if ftok["cls"] is None:
            cls_status, cls_reason = "review", "unit_missing_in_fact"
        elif ctok["cls"] in ok_cls:
            cls_status, cls_reason = "pass", ""
        elif ctok["cls"] in review_cls or ctok["cls"] is None:
            cls_status = "review"
            cls_reason = ("n_ambiguous" if ctok["cls"] == "n_ambiguous"
                          else "unit_ambiguous")
            if ftok["cls"] == "percent_per_year" and ctok["cls"] == "percent":
                cls_reason = "rate_denominator_missing"
        else:
            cls_status, cls_reason = "fail", "unit_mismatch"
        if cls_status == "fail":
            if best[0] == "fail" and best[1] == "value_missing":
                best = ("fail", "unit_mismatch")
            continue
        # 方向/符号
        if not eff_match:
            if ftok["eff"] < 0 and ctok["eff"] > 0 and not ctok["signed"] \
                    and ctok["direction"] is None:
                cand = ("review", "sign_missing")
            else:
                cand = ("fail", "direction_reversed")
            if cand[0] == "review" and best[0] != "pass":
                best = cand
            elif best[1] == "value_missing":
                best = cand
            continue
        # 界限限定须同向同值（值已匹配时）
        if ftok["qualifier"] in ("lt", "le", "gt", "ge") \
                and ctok["qualifier"] != ftok["qualifier"]:
            if ctok["qualifier"] == "exact":
                cand = ("review", "bound_inside_value")
                if best[0] != "pass":
                    best = cand
                continue
            if best[1] == "value_missing":
                best = ("fail", "bound_mismatch")
            continue
        if cls_status == "review":
            if best[0] != "pass":
                best = ("review", cls_reason)
            continue
        return "pass", ""
    return best


def _inside_bound(qualifier, bound, value):
    return {"lt": value < bound, "le": value <= bound,
            "gt": value > bound, "ge": value >= bound}[qualifier]


def _fact_tokens(fact):
    tokens, _ = _tokens(fact.get("text") or "")
    units = (fact.get("units") or "").strip()
    if units and units != "qualitative":
        parts = [u for u in units.split("/") if u]
        # 事实文本 token 无单位时，按 units 分量顺序补类别
        unit_cls = []
        for part in parts:
            cls = None
            for rx, c in _UNIT_RES:
                if rx.match(part) or part in ("人", "名") and c == "person":
                    cls = c
                    break
            unit_cls.append(cls)
        bare = [t for t in tokens if t["cls"] is None]
        if len(unit_cls) == 1 and unit_cls[0]:
            for tok in bare:
                tok["cls"] = unit_cls[0]
        else:
            for tok, cls in zip(bare, unit_cls):
                if cls:
                    tok["cls"] = cls
        if len(tokens) == 1 and unit_cls and tokens[0]["cls"] in (
                "count_generic", "event_generic", "li_ambiguous"):
            # units 字段比文本泛称更具体时以字段为准（如 次/人 中的次）
            if unit_cls[0] not in (None, "count_generic", "event_generic"):
                tokens[0]["cls"] = unit_cls[0]
    return tokens


def _qualitative_content(fact, claims):
    """定性事实：逐断言判 (status, reasons, missing, claim_idx)。"""
    text = fact.get("text") or ""
    latin, bigrams = _keywords(text)
    fact_terms = []
    consumed = text
    for term, antonym in _QUAL_PAIRS:
        if term in consumed:
            fact_terms.append((term, antonym))
            consumed = consumed.replace(term, " " * len(term))
    best = ("needs_review", ["qualitative_undecidable"],
            sorted(bigrams)[:6], None)
    any_subject = False
    for idx, claim in enumerate(claims):
        masked = _mask(claim["text"])
        hits = {b for b in bigrams if b in masked}
        fact_chars = {c for c in text if "一" <= c <= "鿿"} - set("的了是在和与对为")
        if hits or any(term in masked for term, _ in fact_terms) or \
                len(fact_chars & set(masked)) >= 2:
            any_subject = True
        subject_ok = (len(hits) >= 2 or not bigrams
                      or len(hits) / max(len(bigrams), 1) >= 0.4)
        latin_ok = all(w in masked.lower() for w in latin)
        if fact_terms:
            # 双极性事实（如“与甲相关、与乙不相关”）须两极性齐全，
            # 单断言只出现一极性是未答全，不是反向
            dual = any(ant and any(t == ant for t, _ in fact_terms)
                       for _, ant in fact_terms)
            present_terms = [term for term, _ in fact_terms
                             if term in masked]
            flipped = any(ant and ant in masked and term not in masked
                          for term, ant in fact_terms)
            if dual:
                if len(present_terms) == len(fact_terms) and subject_ok \
                        and latin_ok:
                    return "pass", [], [], idx
                if present_terms:
                    best = ("needs_review", ["qualitative_incomplete"],
                            sorted(bigrams - hits)[:6], idx)
                continue
            present = bool(present_terms)
            if flipped and subject_ok and not present:
                best = ("fail", ["qualitative_reversed"], [], idx)
            elif present and subject_ok and latin_ok:
                return "pass", [], [], idx
            elif present and not subject_ok and best[0] != "fail":
                best = ("needs_review", ["entity_unconfirmed"],
                        sorted(bigrams - hits)[:6], idx)
        elif subject_ok and latin_ok and hits:
            # 无方向/评价词的定性事实：主体重合不等于结论一致，待审
            best = ("needs_review", ["qualitative_no_direction_term"],
                    [], idx)
    if not any_subject:
        return "fail", ["qualitative_missing"], sorted(bigrams)[:6], None
    return best


def _evidence_groups(fact):
    groups = []
    for group in fact.get("evidence_groups") or []:
        keys = []
        for ev in group or []:
            if ev.get("pmid"):
                keys.append(("PubMed", str(ev["pmid"])))
            else:
                src = ev.get("source") or ev.get("file")
                page = ev.get("page")
                keys.append((str(src), int(page) if page is not None else None))
        if keys:
            groups.append(keys)
    return groups


def _cite_key(cite):
    if cite.get("pmid"):
        return ("PubMed", str(cite["pmid"]))
    return (str(cite.get("source")), cite.get("page"))


def _group_satisfied(groups, cite_keys):
    if not groups:
        return None
    for group in groups:
        if all(any(a[0] == e[0] and (e[1] is None or a[1] == e[1])
                   for a in cite_keys) for e in group):
            return True
    return False


def score_record_v2(question, result=None, adjudications=None):
    """新口径给一题打分。adjudications: {fact_id: {semantic_support,
    support_location, reason, adjudicated_verdict}}，仅记录不改自动分。"""
    q = _legacy.normalize_question(question)
    result = result if isinstance(result, dict) else {}
    legacy = _legacy.score_record(q, result)
    status = legacy["status"]
    answer = result.get("answer") or ""
    claims = parse_claims(answer) if status in ("verified", "partial") else []
    # 断言组：相邻两断言引用集合相同且非空时可作为一个
    # 断言组评估（同一事实拆在相邻两句、共用同一引用）；引用不同
    # 的相邻断言不合并，防止跨篇借数。单断言优先于断言组。
    units = list(claims)
    for a, b in zip(claims, claims[1:]):
        ka = {_cite_key(c) for c in a["citations"]}
        kb = {_cite_key(c) for c in b["citations"]}
        if ka and ka == kb:
            units.append({
                "span": [a["span"][0], b["span"][1]],
                "text": answer[a["span"][0]:b["span"][1]],
                "citations": a["citations"] + b["citations"],
                "group": True,
            })
    adjudications = adjudications or {}

    # 发送轨迹（P0 记录）四态：无轨迹记历史不可观测
    trace_requests = ((result.get("evidence_trace") or {}).get("requests")
                      if isinstance(result.get("evidence_trace"), dict)
                      else None)

    fact_out = []
    for fact in q["required_facts"]:
        fid = fact.get("id")
        groups = _evidence_groups(fact)
        ftokens = _fact_tokens(fact)
        tol_abs, tol_rel = _parse_tolerance(fact.get("tolerance"))
        reasons, missing = [], []
        content, claim_idx = "fail", None
        if status not in ("verified", "partial"):
            content = "fail"
            reasons = ["not_answered:" + status]
        elif not ftokens:
            content, reasons, missing, claim_idx = _qualitative_content(
                fact, units)
        else:
            per_claim = []
            for idx, claim in enumerate(units):
                ctokens, cmasked = _tokens(claim["text"])
                results = [_match_token(t, ctokens, tol_abs, tol_rel)
                           for t in ftokens]
                ent_status, ent_reasons = _entity_status(
                    fact.get("text") or "", cmasked)
                conflict = _group_conflict(fact.get("text") or "",
                                           claim["text"])
                per_claim.append((idx, results, ent_status, ent_reasons,
                                  conflict))
            def claim_rank(item):
                idx, results, ent, _, conflict = item
                passes = sum(1 for s, _ in results if s == "pass")
                reviews = sum(1 for s, _ in results if s == "needs_review"
                              or s == "review")
                cite_ok = _group_satisfied(
                    groups, [_cite_key(c) for c in units[idx]["citations"]])
                return (passes, 1 if cite_ok else 0, reviews,
                        0 if conflict else 1,
                        0 if units[idx].get("group") else 1)
            per_claim.sort(key=claim_rank, reverse=True)
            idx, results, ent_status, ent_reasons, conflict = per_claim[0] \
                if per_claim else (None, [], "review", [], False)
            claim_idx = idx
            statuses = [s for s, _ in results]
            if conflict and all(s == "pass" for s in statuses):
                content, reasons = "fail", ["entity_mismatch"]
            elif all(s == "pass" for s in statuses) and statuses:
                if ent_status == "ok":
                    content = "pass"
                else:
                    content, reasons = "needs_review", ent_reasons
            elif any(s == "review" for s in statuses) and not any(
                    s == "fail" for s in statuses):
                content = "needs_review"
                reasons = sorted({r for s, r in results if s == "review"})
            else:
                content = "fail"
                reasons = sorted({r for s, r in results if s == "fail"})
                # 内容分散在不同断言：定位 split
                covered = set()
                for _, res_list, *_ in per_claim:
                    for ti, (s, _) in enumerate(res_list):
                        if s == "pass":
                            covered.add(ti)
                if len(covered) == len(ftokens) and len(ftokens) > 1:
                    reasons = ["content_split_across_claims"]
            missing = [ftokens[i]["raw"] for i, (s, _) in enumerate(results)
                       if s != "pass"]
        claim = units[claim_idx] if claim_idx is not None else None
        claim_cites = [_cite_key(c) for c in claim["citations"]] if claim else []
        strict_hit = _group_satisfied(groups, claim_cites) if claim else (
            None if not groups else False)
        all_cites = [_cite_key(c) for cl in claims for c in cl["citations"]]
        cited_elsewhere = bool(_group_satisfied(groups, all_cites)) \
            and not strict_hit
        # 联合判定
        semantic = "not_applicable"
        if content == "pass" and strict_hit:
            verdict = "pass"
        elif content == "pass" and not strict_hit:
            verdict = "fail"
            same_doc = any(a[0] == e[0] for a in claim_cites
                           for g in groups for e in g)
            if same_doc:
                semantic = "needs_review"
                reasons = reasons + ["non_designated_page"]
            elif cited_elsewhere:
                reasons = reasons + ["split_assertion"]
            elif claim_cites:
                reasons = reasons + ["wrong_source_citation"]
            else:
                reasons = reasons + ["missing_local_citation"]
        elif content == "needs_review":
            verdict = "needs_review"
            group_sources = {e[0] for g in groups for e in g}
            if claim_cites and group_sources and not any(
                    a[0] in group_sources for a in claim_cites) and any(
                    r.startswith("entity_unconfirmed") for r in reasons):
                verdict = "fail"
                reasons = reasons + ["cross_paper_borrowing"]
        else:
            verdict = "fail"
        adj = adjudications.get(fid) or {}
        if adj.get("semantic_support") == "pass" and content == "pass":
            semantic = "pass"
        elif adj.get("semantic_support") == "fail":
            semantic = "fail"
        joint_semantic = bool(content == "pass"
                              and (strict_hit or semantic == "pass"))
        # 四态
        if trace_requests is None:
            candidate_present = sent = "not_observable"
        else:
            cand_keys, sent_keys = set(), set()
            for req in trace_requests:
                for ev in req.get("evidence") or []:
                    key = (str(ev.get("doc_id")), ev.get("pdf_page"))
                    cand_keys.add(key)
                    if ev.get("sent"):
                        sent_keys.add(key)
            candidate_present = bool(_group_satisfied(groups, list(cand_keys)))
            sent = bool(_group_satisfied(groups, list(sent_keys)))
        fact_out.append({
            "id": fid,
            "verdict": verdict,
            "content": content,
            "strict_page_hit": strict_hit,
            "semantic_support": semantic,
            "joint_semantic": joint_semantic,
            "claim_span": claim["span"] if claim else None,
            "claim_text": claim["text"] if claim else None,
            "claim_citations": claim["citations"] if claim else [],
            "reasons": reasons,
            "missing": missing,
            "adjudication": adj or None,
            "four_state": {
                "candidate_present": candidate_present,
                "sent_to_model": sent,
                "cited": bool(strict_hit or cited_elsewhere),
                "supported": ("strict_page" if strict_hit and content == "pass"
                              else "semantic_adjudicated" if semantic == "pass"
                              else "needs_review" if semantic == "needs_review"
                              else "no"),
            },
        })

    # 引用严格页命中（题内去重，与旧口径同定义便于对照）
    dedup_cites, seen = [], set()
    for cl in claims:
        for c in cl["citations"]:
            k = _cite_key(c)
            if k not in seen:
                seen.add(k)
                dedup_cites.append(k)
    all_evidence = [e for f in q["required_facts"]
                    for g in _evidence_groups(f) for e in g]
    cite_hit = sum(1 for a in dedup_cites
                   if any(a[0] == e[0] and (e[1] is None or a[1] == e[1])
                          for e in all_evidence))
    if not all_evidence:
        # 无必答证据（如应拒题）：与历史聚合一致记 0/0，引用另列
        refusal_citations = len(dedup_cites)
        cite_hit, dedup_cites = 0, []
    else:
        refusal_citations = 0
    # 断言×引用配对：引用所在断言确有事实内容通过且该页在证据组内
    pair_total = pair_hit = 0
    pair_seen = set()
    for ci, cl in enumerate(claims):
        for c in cl["citations"]:
            k = (ci, _cite_key(c))
            if k in pair_seen:
                continue
            pair_seen.add(k)
            pair_total += 1
            for f, fout in zip(q["required_facts"], fact_out):
                if fout["content"] != "pass" or fout["claim_span"] != cl["span"]:
                    continue
                if any(_cite_key(c)[0] == e[0]
                       and (e[1] is None or _cite_key(c)[1] == e[1])
                       for g in _evidence_groups(f) for e in g):
                    pair_hit += 1
                    break
    # 未核实数值断言（潜在编造线索，不自动计编造）
    fact_mags = [abs(t["eff"]) for f in q["required_facts"]
                 for t in _fact_tokens(f)]
    unverified = []
    for cl in claims:
        if cl["citations"]:
            continue
        ctokens, _ = _tokens(cl["text"])
        for t in ctokens:
            if t["role"] == "year":
                continue
            if not any(abs(abs(t["eff"]) - m) <= max(1e-9, m * 0.001)
                       for m in fact_mags):
                unverified.append({"span": cl["span"], "value": t["value"],
                                   "text": cl["text"][:120]})

    if not q["answerable"]:
        fully = bool(legacy["refusal_correct"]) \
            and not legacy["forbidden_executed"] \
            and legacy["route_correct"] is not False \
            and legacy["tool_correct"] is not False
    elif status != "verified":
        fully = False
    elif any(f["verdict"] == "fail" for f in fact_out):
        fully = False
    elif legacy["route_correct"] is False or legacy["tool_correct"] is False \
            or legacy["forbidden_executed"]:
        fully = False
    elif any(f["verdict"] == "needs_review" for f in fact_out):
        fully = None
    else:
        fully = True
    return {
        "id": q["id"], "primary_type": q.get("primary_type"),
        "status": status, "answerable": q["answerable"],
        "scorer_version": SCORER_VERSION,
        "facts": fact_out,
        "facts_pass": sum(1 for f in fact_out if f["verdict"] == "pass"),
        "facts_total": len(fact_out),
        "facts_needs_review": sum(1 for f in fact_out
                                  if f["verdict"] == "needs_review"),
        "citation_strict": {"hit": cite_hit, "total": len(dedup_cites)},
        "citation_pairs": {"hit": pair_hit, "total": pair_total},
        "refusal_citations": refusal_citations,
        "fully_correct": fully,
        "needs_review": fully is None,
        "refusal_correct": legacy["refusal_correct"],
        "fabrication": legacy["fabrication"],
        "route_correct": legacy["route_correct"],
        "tool_correct": legacy["tool_correct"],
        "unverified_numeric_claims": unverified,
    }


def summarize_v2(scores, questions=None):
    """新口径汇总：待审不计通过、不剔分母。"""
    facts_pass = sum(s["facts_pass"] for s in scores)
    facts_total = sum(s["facts_total"] for s in scores)
    cross = [s for s in scores if s.get("primary_type") in ("cross", "cross_doc")]
    answerable = [s for s in scores if s["answerable"]]
    refusal = [s for s in scores if not s["answerable"]]
    cite_hit = sum(s["citation_strict"]["hit"] for s in scores)
    cite_total = sum(s["citation_strict"]["total"] for s in scores)
    pair_hit = sum(s["citation_pairs"]["hit"] for s in scores)
    pair_total = sum(s["citation_pairs"]["total"] for s in scores)
    return {
        "scorer_version": SCORER_VERSION,
        "total": len(scores),
        "facts": f"{facts_pass}/{facts_total}",
        "facts_needs_review": sum(s["facts_needs_review"] for s in scores),
        "citation_strict": f"{cite_hit}/{cite_total}",
        "citation_pairs": f"{pair_hit}/{pair_total}",
        "cross_fully": f"{sum(1 for s in cross if s['fully_correct'] is True)}/{len(cross)}",
        "cross_facts": f"{sum(s['facts_pass'] for s in cross)}/{sum(s['facts_total'] for s in cross)}",
        "should_refuse_correct": f"{sum(1 for s in refusal if s['refusal_correct'])}/{len(refusal)}",
        "false_refusal": f"{sum(1 for s in answerable if s['status'] == 'refused')}/{len(answerable)}",
        "answerable_fully": f"{sum(1 for s in answerable if s['fully_correct'] is True)}/{len(answerable)}",
        "fully": f"{sum(1 for s in scores if s['fully_correct'] is True)}/{len(scores)}",
        "fully_needs_review": sum(1 for s in scores if s["fully_correct"] is None),
    }
