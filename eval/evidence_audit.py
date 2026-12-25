"""本地文献的离线证据诊断。仅定位原文和待复核项，不改变任何评分。"""
import re
import unicodedata

from eval import scoring


def prompt_indices(result):
    chunks = result.get("candidate_chunks")
    indices = (result.get("trace") or {}).get("prompt_chunk_indices")
    if not isinstance(chunks, list) or not isinstance(indices, list):
        return None
    if any(type(i) is not int or not 0 <= i < len(chunks) for i in indices):
        return None
    return indices if len(set(indices)) == len(indices) else None


def _text(text):
    # 允许 PDF 换行、连字和软连字符，保留负号、小数点、百分号和非拉丁文字。
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"[\s\u00ad]+", "", text).replace("−", "-")


def _quote_pattern(quote):
    # 数字不能从更长的数、负数或小数中间起止。
    left = r"(?<![\d.+−–-])(?<!\d,)" if quote[0].isdigit() else ""
    right = r"(?!\d|[.,]\d)" if quote[-1].isdigit() else ""
    return re.compile(left + re.escape(quote) + right)


def _values(text):
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text)
    return set(scoring._numbers(text))


def _numeric_review(fact, answer):
    """只对同一来源的带引文分句检查数字分布。出现相同数字不能证明语义一致。"""
    wanted = _values(fact.get("text") or "")
    if not wanted:
        return []
    sources = {ev.get("source") or ev.get("file")
               for group in fact.get("evidence_groups") or [] for ev in group}
    review = set()
    by_source = {}
    for part in re.split(r"[。！？\n]", answer):
        cited = {m.group(1) for m in scoring.CITE_RE.finditer(part)}
        if not cited.intersection(sources):
            continue
        if len(cited) > 1:
            review.add("mixed_sources")
            continue
        by_source.setdefault(cited.pop(), []).append(scoring.CITE_RE.sub("", part))
    for clauses in by_source.values():
        values = [_values(s) for s in clauses]
        if not wanted.issubset(set().union(*values)):
            continue
        if not any(wanted <= v for v in values):
            review.add("numbers_across_sentences")
        related = " ".join(s for s, v in zip(clauses, values) if wanted & v)
        for unit in (fact.get("units") or "").split("/"):
            if unit and unit != "qualitative" and not any(
                    re.search(r"\d\s*(?:%/)?" + re.escape(u), related)
                    for u in scoring._UNIT_SYNONYMS.get(unit, {unit})):
                review.add("check_unit")
    return sorted(review)


def local_quote_hits(question, result, score):
    """逐事实检查每条标注原句是否在指定页的某一片段中。组内全中，组间任选。

    False 仅表示未匹配原句。没有轨迹、可靠原句或只有图像时为 None。
    各下标是所有匹配片段的并集，布尔量才表示是否匹配到完整的一组。
    """
    chunks = result.get("candidate_chunks")
    if not isinstance(chunks, list) or not all(
            isinstance(c, dict) and isinstance(c.get("text"), str) for c in chunks):
        chunks = None
    indices = prompt_indices(result)
    sent = set(indices or [])
    cited = {scoring._citation_key(c) for c in score["actual_citations"]}
    pages = [scoring._citation_key(c) for c in chunks or []]
    texts = [_text(c.get("text")) for c in chunks or []]
    answer = result.get("answer") or ""
    rows = []
    for fact in question["required_facts"]:
        groups = fact.get("evidence_groups") or []
        known = (isinstance(chunks, list) and score["status"] != "error"
                 and question.get("primary_type") not in ("chart", "figure", "vision")
                 and bool(groups) and all(groups) and all(
                     _text(e.get("quote")) and not e.get("figure") and not e.get("pmid")
                     for group in groups for e in group))
        matched, alternate = set(), set()
        retrieved = in_prompt = False
        for group in groups if known else []:
            hits = []
            for ev in group:
                key = scoring._evidence_key(ev)
                quote = _quote_pattern(_text(ev["quote"]))
                found = set()
                for i, page in enumerate(pages):
                    if not page or not key or page[0] != key[0] or not quote.search(texts[i]):
                        continue
                    if scoring._key_matches(page, key):
                        found.add(i)
                    elif i in sent and page in cited:
                        alternate.add(i)
                matched.update(found)
                hits.append(found)
            retrieved |= all(hits)
            in_prompt |= all(h & sent for h in hits)
        rows.append({
            "id": fact.get("id"), "retrieved": retrieved if known else None,
            "in_prompt": in_prompt if known and indices is not None else None,
            "candidate_indices": sorted(matched), "prompt_indices": sorted(matched & sent),
            "alternate_cited_indices": sorted(alternate - matched),
            "review": _numeric_review(fact, answer) if score["status"] in ("verified", "partial") else [],
        })
    return rows


def evidence_summary(records):
    """与评分分开汇总。轨迹缺失、图表和无原句等未知项单列。"""
    rows = [h for r in records for h in r["local_quote_hits"]]
    pages = [h for r in records for h in (r["local_page_hits"] or [])]
    return {
        "facts": len(rows),
        "page_in_prompt": sum(h["in_prompt"] is True for h in pages),
        "page_unknown": len(rows) - sum(h["in_prompt"] is not None for h in pages),
        "quote_retrieved": sum(h["retrieved"] is True for h in rows),
        "quote_in_prompt": sum(h["in_prompt"] is True for h in rows),
        "quote_unknown": sum(h["in_prompt"] is None for h in rows),
        "quote_trimmed": sum(h["retrieved"] is True and h["in_prompt"] is False for h in rows),
    }
