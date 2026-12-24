"""P0 独立评分入口：按题号对齐，旧口径兼容重算 + 新口径断言级评分。

- 旧口径调用只读兼容版 legacy_scoring.score_record(question,
  record["result"])；禁止按文件行号配对，禁止评分时重跑路由/模型/检索。
- 对齐检查：缺失、重复、未知题号、题干不一致、无终态，逐项报告；
  缺记录题按原口径记 error 进分母。
- 输出双表：同一答案因评分规则变化（旧 vs 新）、同一口径下两系统
  输出变化（基线 vs 候选），逐题逐事实定位。
CLI 示例：
  python -m eval.rescore --questions dev.jsonl --base base.jsonl \
      --cand cand.jsonl --out-dir out/
"""
import argparse
import hashlib
import json
from pathlib import Path

from eval import legacy_scoring as legacy
from eval import scoring_v2

LEGACY_SHA256 = "daa05547d47a59141e3f8d725b09927d6cb6f4db57daa35128b010348addd21c"


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _legacy_case(question, score):
    facts = score["required_facts"]
    cov = sum(1 for f in facts
              if f["content_covered"] is True and f["evidence_covered"] is True)
    nr = sum(1 for f in facts if f["needs_review"])
    # 题内去重引用页命中（与历史聚合口径一致）
    dedup, seen = [], set()
    for c in score["actual_citations"]:
        key = legacy._citation_key(c)
        if key not in seen:
            seen.add(key)
            dedup.append(key)
    evidence_keys = [legacy._evidence_key(ev)
                     for f in question["required_facts"]
                     for g in (f.get("evidence_groups") or [])
                     for ev in (g or [])]
    pair_hit = sum(1 for a in dedup
                   if any(legacy._key_matches(a, e) for e in evidence_keys))
    if not evidence_keys:
        # 历史聚合口径：无必答证据（应拒题）引用记 0/0
        pair_hit, dedup = 0, []
    return {
        "id": score["id"], "type": question.get("primary_type"),
        "answerable": score["answerable"], "status": score["status"],
        "fully_correct": score["fully_correct"],
        "route_correct": score["route_correct"],
        "fabrication": score["fabrication"],
        "refusal_correct": score["refusal_correct"],
        "facts": f"{cov}/{len(facts)}", "facts_cov": cov,
        "facts_tot": len(facts), "facts_nr": nr,
        "pair": f"{pair_hit}/{len(dedup)}",
        "pair_hit": pair_hit, "pair_total": len(dedup),
        "needs_review": score["needs_review"],
        "error_reason": score["error_reason"],
    }


def _summarize_legacy(cases):
    def frac(items, num):
        return f"{num}/{len(items)}"
    answerable = [c for c in cases if c["answerable"]]
    refusal = [c for c in cases if not c["answerable"]]
    cross = [c for c in cases if c["type"] in ("cross", "cross_doc")]
    return {
        "total": len(cases),
        "facts": f"{sum(c['facts_cov'] for c in cases)}/{sum(c['facts_tot'] for c in cases)}",
        "facts_nr": sum(c["facts_nr"] for c in cases),
        "citation_pair": f"{sum(c['pair_hit'] for c in cases)}/{sum(c['pair_total'] for c in cases)}",
        "cross_fully": frac(cross, sum(1 for c in cross if c["fully_correct"] is True)),
        "cross_facts": f"{sum(c['facts_cov'] for c in cross)}/{sum(c['facts_tot'] for c in cross)}",
        "should_refuse_correct": frac(
            refusal, sum(1 for c in refusal if c["refusal_correct"])),
        "false_refusal": frac(
            answerable, sum(1 for c in answerable if c["status"] == "refused")),
        "answerable_fully": frac(
            answerable, sum(1 for c in answerable if c["fully_correct"] is True)),
        "fully": frac(cases, sum(1 for c in cases if c["fully_correct"] is True)),
        "fully_needs_review": sum(1 for c in cases if c["fully_correct"] is None),
        "route_correct": f"{sum(1 for c in cases if c['route_correct'])}/{sum(1 for c in cases if c['route_correct'] is not None)}",
        "fabrication": frac(cases, sum(1 for c in cases if c["fabrication"])),
        "status_counts": {s: sum(1 for c in cases if c["status"] == s)
                          for s in legacy.STATUSES},
    }


def rescore(questions, records, adjudications=None):
    """按题号对齐重算一版记录。返回 {alignment, cases, legacy_summary,
    v2_summary}；cases 逐题含 legacy 摘要与 v2 明细。"""
    questions = [legacy.normalize_question(q) for q in questions]
    errors = []
    by_id = {}
    for rec in records:
        rid = str(rec.get("id") or "")
        if rid in by_id:
            errors.append({"kind": "duplicate_record", "id": rid})
            continue
        by_id[rid] = rec
    qids = {q["id"] for q in questions}
    for rid in by_id:
        if rid not in qids:
            errors.append({"kind": "unknown_record", "id": rid})
    cases = []
    for q in questions:
        rec = by_id.get(q["id"])
        if rec is None:
            errors.append({"kind": "missing_record", "id": q["id"]})
            result = None
        else:
            if (rec.get("question") or "") != (q.get("question") or ""):
                errors.append({"kind": "question_mismatch", "id": q["id"]})
            result = rec.get("result")
        score = legacy.score_record(q, result)
        if score["error_reason"] == "missing_terminal_status":
            errors.append({"kind": "missing_terminal_status", "id": q["id"]})
        v2 = scoring_v2.score_record_v2(q, result,
                                        adjudications=adjudications)
        cases.append({"id": q["id"], "type": q.get("primary_type"),
                      "legacy": _legacy_case(q, score),
                      "legacy_facts": score["required_facts"],
                      "v2": v2})
    return {
        "alignment": {"errors": errors, "questions": len(questions),
                      "records": len(records)},
        "cases": cases,
        "legacy_summary": _summarize_legacy([c["legacy"] for c in cases]),
        "v2_summary": scoring_v2.summarize_v2([c["v2"] for c in cases]),
    }


def rule_change_table(version_out):
    """同一答案因评分规则变化：逐事实旧判定 vs 新判定。"""
    rows = []
    for case in version_out["cases"]:
        legacy_facts = {f["id"]: f for f in case["legacy_facts"]}
        for f in case["v2"]["facts"]:
            lf = legacy_facts.get(f["id"], {})
            old_joint = (lf.get("content_covered") is True
                         and lf.get("evidence_covered") is True)
            old_label = ("pass" if old_joint else
                         "needs_review" if lf.get("needs_review") else "fail")
            if old_label != f["verdict"]:
                rows.append({
                    "question": case["id"], "fact": f["id"],
                    "legacy": old_label, "v2": f["verdict"],
                    "legacy_content": lf.get("content_covered"),
                    "legacy_evidence": lf.get("evidence_covered"),
                    "v2_content": f["content"],
                    "v2_strict_page_hit": f["strict_page_hit"],
                    "v2_semantic": f["semantic_support"],
                    "reasons": f["reasons"], "missing": f["missing"],
                })
    return rows


def system_change_table(base_out, cand_out):
    """同一口径下两系统输出变化：逐题旧/新口径并列。"""
    cand = {c["id"]: c for c in cand_out["cases"]}
    rows = []
    for bc in base_out["cases"]:
        cc = cand.get(bc["id"])
        if cc is None:
            continue
        row = {
            "question": bc["id"], "type": bc["type"],
            "legacy_base": {k: bc["legacy"][k] for k in
                            ("status", "fully_correct", "facts", "pair")},
            "legacy_cand": {k: cc["legacy"][k] for k in
                            ("status", "fully_correct", "facts", "pair")},
            "v2_base_facts": f"{bc['v2']['facts_pass']}/{bc['v2']['facts_total']}",
            "v2_cand_facts": f"{cc['v2']['facts_pass']}/{cc['v2']['facts_total']}",
            "v2_base_fully": bc["v2"]["fully_correct"],
            "v2_cand_fully": cc["v2"]["fully_correct"],
        }
        if row["legacy_base"] != row["legacy_cand"] or \
                row["v2_base_facts"] != row["v2_cand_facts"] or \
                row["v2_base_fully"] != row["v2_cand_fully"]:
            rows.append(row)
    return rows


def compare_agg_cases(version_out, agg_cases):
    """与历史聚合逐题核对（旧口径差异须为零）。"""
    agg = {c["id"]: c for c in agg_cases}
    diffs = []
    fields = ("status", "fully_correct", "route_correct", "fabrication",
              "refusal_correct", "facts", "facts_cov", "facts_tot",
              "facts_nr", "pair", "needs_review")
    for case in version_out["cases"]:
        ref = agg.get(case["id"])
        if ref is None:
            diffs.append({"id": case["id"], "field": "presence",
                          "ours": "present", "agg": "missing"})
            continue
        for field in fields:
            if case["legacy"].get(field) != ref.get(field):
                diffs.append({"id": case["id"], "field": field,
                              "ours": case["legacy"].get(field),
                              "agg": ref.get(field)})
    return diffs


def _write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="P0 双口径重算")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--cand", required=True)
    parser.add_argument("--agg-base")
    parser.add_argument("--agg-cand")
    parser.add_argument("--adjudications",
                        help="JSON: {BASE:{fact_id:{...}}, CAND:{...}}")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    legacy_path = Path(__file__).with_name("legacy_scoring.py")
    assert _sha256_file(legacy_path) == LEGACY_SHA256, "原评分器摘要不符"
    questions = load_jsonl(args.questions)
    adjudications = (json.loads(Path(args.adjudications).read_text(
        encoding="utf-8")) if args.adjudications else {})
    outs = {}
    for name, path in (("BASE", args.base), ("CAND", args.cand)):
        outs[name] = rescore(questions, load_jsonl(path),
                             adjudications=adjudications.get(name))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"legacy_scorer_sha256": LEGACY_SHA256,
               "v2_scorer_version": scoring_v2.SCORER_VERSION}
    for name, out in outs.items():
        _write_jsonl(out_dir / f"{name}.cases.jsonl", out["cases"])
        summary[name] = {"alignment": out["alignment"],
                         "legacy": out["legacy_summary"],
                         "v2": out["v2_summary"],
                         "rule_changes": rule_change_table(out)}
    if args.agg_base:
        summary["BASE"]["agg_diffs"] = compare_agg_cases(
            outs["BASE"], load_jsonl(args.agg_base))
    if args.agg_cand:
        summary["CAND"]["agg_diffs"] = compare_agg_cases(
            outs["CAND"], load_jsonl(args.agg_cand))
    summary["system_changes"] = system_change_table(outs["BASE"], outs["CAND"])
    (out_dir / "dual-scoring-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {"legacy": v["legacy"], "v2": v["v2"],
                           "agg_diffs": len(v.get("agg_diffs", []))}
                      for k, v in summary.items()
                      if k in ("BASE", "CAND")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
