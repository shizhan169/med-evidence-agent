"""P1 A-D 隔离对照：虚拟文献 + 隔离测试索引，离线检查器持金标准位置。

A 整改前逻辑（泛化检索+顺序合并去重+顺序预算截断）
B 复用 A 原始返回，仅换合并与预算分配
C B + 文献消歧与字段检索
D C + 一次缺项补检（共用账本）
锁定问题/文献/预算 12000（含标签）/顺序；逐字段记录候选/送模/
归属丢失/主命中降级/未覆盖原因/调用/耗时/失败原因。
运行侧只读问题与文献；gold 只在本检查器。开发集不参与。
"""
import argparse
import json
import re
import time
from pathlib import Path

from app.p1_retrieval import (GapLedger, allocate_evidence, build_field_queries,
                              classify_section, evidence_block_cost,
                              field_terms, merge_evidence, parse_question,
                              refill_missing, resolve_documents,
                              searchable_text)

BUDGET = 12000


def _c(cid, source, page, text, start=0, type="text"):
    return {"chunk_id": cid, "source": source, "page": page, "text": text,
            "chunk_start": start, "type": type}


def build_scenarios(variant="dev"):
    """虚拟样例。acceptance 用新名字/数值/页序/问法（种子 90210 固定构造）。"""
    if variant == "dev":
        A, B, y1, y2, n1, n2, age = "Alpha", "Beta", 2020, 2021, 412, 287, "11.2"
    else:
        A, B, y1, y2, n1, n2, age = "Kappa", "Lambda", 2019, 2022, 638, 154, "9.7"
    a_src = f"{y1}-{A.lower()}-brain-cohort.pdf"
    b_src = f"{y2}-{B.lower()}-longitudinal-study.pdf"
    scenarios = []

    # 1 跨篇重复段挤占：第一篇大量重复，两篇核心合计可装下
    chunks = [_c(f"a{i}", a_src, 2,
                 f"The {A} cohort included {n1} participants in wave {i}. "
                 + f"Detail {i} about recruitment sites and scanners. " * 30,
                 start=i) for i in range(9)]
    chunks.append(_c("b1", b_src, 2, f"The {B} cohort included {n2} participants."))
    scenarios.append({
        "name": "cross_doc_duplicates",
        "query": f"比较 {A} {y1} 和 {B} {y2} 的样本量",
        "chunks": chunks, "budget": 2500,
        "gold": {(a_src, "sample_size"): "a0", (b_src, "sample_size"): "b1"}})

    # 2 主命中/邻接互换：同段一字段主命中、另一字段邻接
    chunks = [
        _c("x1", a_src, 4, f"The cohort included {n1} participants and mean age was {age} years."),
        _c("x2", a_src, 5, "Scanner details were reported elsewhere in the supplement."),
    ]
    scenarios.append({
        "name": "main_adjacent_swap",
        "query": f"{A} {y1} 脑队列的样本量和年龄是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "sample_size"): "x1", (a_src, "age"): "x1"}})

    # 3 预算不可满足
    chunks = [
        _c("a1", a_src, 2, f"The {A} cohort included {n1} participants in the study sample."),
        _c("b1", b_src, 2, f"The {B} cohort included {n2} participants in the study sample."),
    ]
    scenarios.append({
        "name": "budget_unsatisfiable",
        "query": f"比较 {A} {y1} 和 {B} {y2} 的样本量",
        "chunks": chunks, "budget": 130,
        "gold": {(a_src, "sample_size"): "a1", (b_src, "sample_size"): "b1"}})

    # 4 正确页只有作者信息：不得标支持
    chunks = [_c("a1", a_src, 1,
                 f"Jane {A}, John {B}. Department of Neurology, Example "
                 f"University. Corresponding author: jane@example.org. "
                 f"{n1} participants mentioned in a footnote.")]
    scenarios.append({
        "name": "author_only_page",
        "query": f"{A} {y1} 脑队列的样本量是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "sample_size"): None}})

    # 5 其他队列数值 + 错页同数/同页错段：不得标支持
    chunks = [
        _c("g1", a_src, 4, f"The Gamma cohort included {n1} participants."),
        _c("g2", a_src, 4, "The scanner field strength was 3 tesla for all sites."),
    ]
    scenarios.append({
        "name": "other_cohort_number",
        "query": f"{A} {y1} 脑队列中 {A} 队列的样本量是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "sample_size"): None}})

    # 6 同名同年消歧（主题词）与歧义标记
    psych = f"{y1}-{A.lower()}-psychiatry-framework.pdf"
    chunks = [
        _c("a1", a_src, 2, f"The {A} brain cohort included {n1} participants."),
        _c("p1", psych, 2, f"The {A} psychiatry framework included 99 participants."),
    ]
    scenarios.append({
        "name": "same_year_disambiguate",
        "query": f"{A} {y1} 脑队列研究的样本量是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "sample_size"): "a1"}})
    scenarios.append({
        "name": "same_year_ambiguous",
        "query": f"{A} {y1} 的样本量是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "sample_size"): None, (psych, "sample_size"): None},
        "expect_ambiguous": True})

    # 7 断词粘连
    chunks = [_c("a1", a_src, 3,
                 f"The norma-\ntive cohort inclu ded {n1} partici pants at baseline.")]
    scenarios.append({
        "name": "broken_words",
        "query": f"{A} {y1} 脑队列的样本量是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "sample_size"): "a1"}})

    # 8 补检深位金标准：字段检索首轮 top5 被干扰段占满，补检深扫找回
    chunks = [_c(f"d{i}", a_src, 2 + i,
                 f"Age, years, aged participants and mean age categories "
                 f"were defined in section {i} of the cohort report.", start=i)
              for i in range(7)]
    chunks.append(_c("gold-age", a_src, 12,
                     f"Mean age of participants was {age} years at baseline."))
    scenarios.append({
        "name": "refill_deep_gold",
        "query": f"{A} {y1} 脑队列的年龄是多少？",
        "chunks": chunks, "budget": BUDGET,
        "gold": {(a_src, "age"): "gold-age"}})
    return scenarios


# ---- 隔离索引检索（词法，确定性；各组同一索引） ------------------------------

def _tokens(text):
    return set(re.findall(r"[a-z][a-z0-9-]*|\d+(?:\.\d+)?", (text or "").lower()))


def _lexical_search(chunks, query_text, source=None, top_k=5, repaired=False,
                    downweight_sections=False, field=""):
    qtokens = _tokens(query_text)
    scored = []
    for c in chunks:
        if source and c["source"] != source:
            continue
        hay = searchable_text(c["text"]) if repaired else c["text"].lower()
        hay += " " + c["source"].replace("-", " ").lower()  # BM25 索引含文件名
        raw_score = sum(1 for t in qtokens if t in hay)
        score = raw_score
        if downweight_sections and classify_section(c) in (
                "author_list", "affiliation", "references") and field not in (
                "authors", "affiliation", "references"):
            score -= 100
        scored.append((-score, c["page"], c["chunk_start"], c["chunk_id"], c,
                       raw_score))
    scored.sort(key=lambda x: x[:4])
    return [dict(x[4]) for x in scored[:top_k] if x[5] > 0]


def _tag(chunks, task, field, doc, hit="main", route=""):
    out = []
    for rank, c in enumerate(chunks, start=1):
        item = dict(c)
        item["attributions"] = [{"task_id": task, "field": field,
                                 "doc_id": doc or c["source"], "rank": rank,
                                 "hit_type": hit, "route": route}]
        out.append(item)
    return out


def _old_raw(scenario):
    """A 原始返回：点名按篇泛化检索（作者 token），顺序合并。"""
    query = scenario["query"]
    sources = sorted({c["source"] for c in scenario["chunks"]})
    named = [s for s in sources
             if any(tok in query.lower() for tok in s.split("-")[1:2])]
    raw, calls = [], 0
    if len(named) >= 2:
        for src in named:
            raw += _tag(_lexical_search(scenario["chunks"], query,
                                        source=src, top_k=5),
                        task=src, field="", doc=src, route="old_per_paper")
            calls += 1
    else:
        raw = _tag(_lexical_search(scenario["chunks"], query, top_k=10),
                   task="", field="", doc="", route="old_global")
        calls = 1
    return raw, calls


def _run_a(scenario):
    raw, calls = _old_raw(scenario)
    seen, selected, used = set(), [], 0
    for c in raw:  # 顺序去重丢归属 + 顺序预算截断
        key = (c["source"], c["page"], c["text"])
        if key in seen:
            continue
        seen.add(key)
        cost = evidence_block_cost(c)
        if selected and used + cost > scenario["budget"]:
            break
        selected.append(c)
        used += cost
    return raw, selected, {"calls": calls, "evidence_chars": used,
                           "uncovered": [], "covered_claims": []}


def _run_b(scenario, raw):
    allocation = allocate_evidence(raw, budget_chars=scenario["budget"])
    return allocation["selected"], {
        "calls": 0, "evidence_chars": allocation["report"]["evidence_chars"],
        "uncovered": allocation["uncovered"],
        "covered_claims": allocation["report"]["covered_groups"],
        "merged": allocation["merged"]}


def _field_candidates(scenario, top_k=5):
    parsed = parse_question(scenario["query"])
    sources = sorted({c["source"] for c in scenario["chunks"]})
    docs = resolve_documents(parsed, sources)
    candidates, expected, calls = [], [], 0
    for doc in docs:
        if doc["status"] not in ("resolved", "ambiguous"):
            continue
        for fq in build_field_queries(parsed):
            group_id = (f"ambiguous:{doc['ref_id']}"
                        if doc["status"] == "ambiguous" else doc["source"])
            expected.append(("", fq["field"], group_id))
            found = _lexical_search(
                scenario["chunks"], fq["english_query"], source=doc["source"],
                top_k=top_k, repaired=True, downweight_sections=True,
                field=fq["field"])
            calls += 1
            for rank, c in enumerate(found, start=1):
                item = dict(c)
                item["attributions"] = [{
                    "task_id": "", "field": fq["field"], "doc_id": doc["source"],
                    "group_id": group_id, "rank": rank, "hit_type": "main",
                    "route": "field_retrieval",
                    "objects": parsed.get("objects") or []}]
                candidates.append(item)
    return parsed, docs, candidates, sorted(set(expected)), calls


def _run_c(scenario):
    parsed, docs, candidates, expected, calls = _field_candidates(scenario)
    allocation = allocate_evidence(candidates, budget_chars=scenario["budget"],
                                   expected_groups=expected)
    return allocation["selected"], {
        "calls": calls, "evidence_chars": allocation["report"]["evidence_chars"],
        "uncovered": allocation["uncovered"],
        "covered_claims": allocation["report"]["covered_groups"],
        "merged": allocation["merged"], "documents": docs,
        "candidates": candidates}


def _run_d(scenario, c_selected, c_info):
    parsed = parse_question(scenario["query"])
    ledger = GapLedger()
    calls = {"n": 0}

    def search_fn(doc, field, query):
        calls["n"] += 1
        fq = next(x for x in build_field_queries(parsed) if x["field"] == field)
        found = _lexical_search(
            scenario["chunks"], fq["english_query"] + " " +
            " ".join(field_terms(field)), source=doc, top_k=10,
            repaired=True, downweight_sections=True, field=field)
        tagged = _tag(found, task="", field=field, doc=doc, route="gap_refill")
        for item in tagged:
            item["attributions"][0]["objects"] = parsed.get("objects") or []
        return tagged

    # 真实流程补检在回答员分配前，输入是候选全集而非已选子集
    out = refill_missing(query=scenario["query"],
                         chunks=c_info["candidates"],
                         documents=c_info["documents"], search_fn=search_fn,
                         ledger=ledger)
    expected = sorted({("", f["field"], d["source"])
                       for d in c_info["documents"] if d["status"] == "resolved"
                       for f in parsed["fields"]})
    allocation = allocate_evidence(out["chunks"], budget_chars=scenario["budget"],
                                   expected_groups=expected)
    return allocation["selected"], {
        "calls": calls["n"],
        "evidence_chars": allocation["report"]["evidence_chars"],
        "uncovered": allocation["uncovered"],
        "covered_claims": allocation["report"]["covered_groups"],
        "merged": allocation["merged"], "refilled": out["refilled"],
        "skipped": out["skipped"], "ledger": ledger.to_dict()}


def _metrics(scenario, raw_candidates, selected, info):
    gold = scenario["gold"]
    cand_ids = {c["chunk_id"] for c in raw_candidates}
    sent_ids = [c["chunk_id"] for c in selected]
    fields = {}
    for (doc, field), gold_id in sorted(gold.items()):
        fields[f"{doc}|{field}"] = {
            "gold": gold_id,
            "candidate_present": bool(gold_id and gold_id in cand_ids),
            "sent": bool(gold_id and gold_id in sent_ids),
            "supported_claimed": any(
                claim[1] == field and claim[2] == doc
                for claim in info.get("covered_claims") or []),
        }
    # 归属丢失/主命中降级：原始归属 vs 合并后
    merged = info.get("merged") or merge_evidence(raw_candidates)
    raw_atts = {(c["chunk_id"], a.get("task_id"), a.get("field"),
                 a.get("rank"), a.get("hit_type"))
                for c in raw_candidates for a in c.get("attributions") or []}
    merged_atts = {(c["chunk_id"], a.get("task_id"), a.get("field"),
                    a.get("rank"), a.get("hit_type"))
                   for c in merged for a in c.get("attributions") or []}
    # 相同内容合并时 chunk_id 以代表段为准，归属按内容比对
    raw_sig = {(a.get("task_id"), a.get("field"), a.get("rank"), a.get("hit_type"))
               for c in raw_candidates for a in c.get("attributions") or []}
    merged_sig = {(a.get("task_id"), a.get("field"), a.get("rank"), a.get("hit_type"))
                  for c in merged for a in c.get("attributions") or []}
    main_ids = {c["chunk_id"] for c in raw_candidates
                for a in c.get("attributions") or [] if a.get("hit_type") == "main"}
    demoted = sum(1 for c in merged if c["chunk_id"] in main_ids
                  and c.get("hit_type") == "adjacent")
    return {
        "fields": fields,
        "gold_sent": sum(1 for v in fields.values() if v["sent"]),
        "gold_total": sum(1 for v in fields.values() if v["gold"]),
        "attribution_loss": len(raw_sig - merged_sig),
        "main_demotions": demoted,
        "evidence_chars": info["evidence_chars"],
        "over_budget": info["evidence_chars"] > scenario["budget"],
        "calls": info["calls"],
        "uncovered": info.get("uncovered") or [],
        "selected_ids": sent_ids,
        "duplicate_selected": len(sent_ids) - len(set(sent_ids)),
    }


def run_abcd(variant="dev"):
    results = {}
    for scenario in build_scenarios(variant):
        groups = {}
        t0 = time.perf_counter()
        raw, a_sel, a_info = _run_a(scenario)
        groups["A"] = _metrics(scenario, raw, a_sel, a_info)
        groups["A"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        b_sel, b_info = _run_b(scenario, raw)
        groups["B"] = _metrics(scenario, raw, b_sel, b_info)
        groups["B"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        c_sel, c_info = _run_c(scenario)
        groups["C"] = _metrics(scenario, c_info["candidates"], c_sel, c_info)
        groups["C"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        groups["C"]["documents"] = c_info["documents"]

        t0 = time.perf_counter()
        d_sel, d_info = _run_d(scenario, c_sel, c_info)
        d_candidates = c_info["candidates"] + d_sel
        groups["D"] = _metrics(scenario, d_candidates, d_sel, d_info)
        groups["D"]["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        groups["D"]["refilled"] = d_info["refilled"]
        groups["D"]["skipped"] = d_info["skipped"]
        results[scenario["name"]] = groups
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {variant: run_abcd(variant) for variant in ("dev", "acceptance")}
    (out_dir / "abcd-results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# P1 A-D 隔离对照", "",
             "预算 12000 字符含标签（budget_unsatisfiable 场景 130）。"
             "gold 只在离线检查器。", ""]
    for variant, results in payload.items():
        lines += [f"## {variant}", "",
                  "| 场景 | 组 | gold送模 | 归属丢失 | 主命中降级 | 证据字符 | 调用 | 未覆盖 |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for name, groups in results.items():
            for group in "ABCD":
                m = groups[group]
                unc = "; ".join(f"{u.get('doc_id')}|{u.get('field')}:{u.get('reason')}"
                                for u in m["uncovered"]) or "-"
                lines.append(
                    f"| {name} | {group} | {m['gold_sent']}/{m['gold_total']} "
                    f"| {m['attribution_loss']} | {m['main_demotions']} "
                    f"| {m['evidence_chars']} | {m['calls']} | {unc} |")
        lines.append("")
    (out_dir / "abcd-report.md").write_text("\n".join(lines), encoding="utf-8")
    print(out_dir / "abcd-report.md")


if __name__ == "__main__":
    main()
