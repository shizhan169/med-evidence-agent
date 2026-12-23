"""S3 跨篇上下文预算离线对照（零云端 token）。

复现 Planner 路径的证据合并：跨篇题按「每篇点名论文一个子任务 +
原问题对比子任务」确定性构造子任务查询（真实 Planner 的子任务措辞
由 LLM 生成、每轮不同，这里是机制复现不是逐字复现；S3 子集实测
Q33/Q35 合并 44 片段/约 2.9 万字符，本脚本的合并量是下限量级）。
单篇题走单次 retrieve。向量查询不翻译（无 LLM），与生产不同，
报告中如实标注。

对照：无预算（修复前）vs 预算 10000/12000/14000/16000 字符，
指标 = Prompt 字符数、事实 quote 覆盖、页级锚点覆盖（口径同
eval/s3_offline_retrieval.py），带救/伤分母。

用法：
  python -m eval.s3_context_budget_offline --store <chroma> \
      --embed <bge-m3> --out <dir>
store count != 5085 时 loud 退出（退出码 2）。
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

CAPS = [10000, 12000, 14000, 16000]
EXPECTED_STORE_COUNT = 5085


def merge_groups(groups):
    """同 executor._merge_chunks 的去重口径，并打子任务标。"""
    seen, out = set(), []
    for gi, group in enumerate(groups):
        for c in group:
            key = (str(c.get("source")), str(c.get("page")), str(c.get("text")))
            if key not in seen:
                seen.add(key)
                out.append({**c, "subtask_id": f"S{gi + 1}"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--embed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="eval/datasets/dev_v3.jsonl")
    args = ap.parse_args(argv)

    os.environ["CHROMA_DIR"] = args.store
    os.environ["EMBED_MODEL"] = args.embed
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import rag
    from app.harness import estimate_tokens
    from eval.s3_offline_retrieval import fact_covered, page_anchor_covered

    coll = rag.get_collection()
    count = coll.count()
    if count != EXPECTED_STORE_COUNT:
        print(f"LOUD STOP: store count={count} != {EXPECTED_STORE_COUNT}",
              file=sys.stderr)
        return 2
    sources = rag._distinct_sources(coll)
    questions = [json.loads(l) for l in open(args.dev, encoding="utf-8")]

    rows = []
    for q in questions:
        if q["primary_type"] not in ("single", "cross"):
            continue
        if q["primary_type"] == "single":
            chunks = rag.retrieve(q["question"], top_k=10)
            subtask_queries = [q["question"]]
        else:
            named = rag._named_papers(q["question"], sources)
            content = (rag._comparison_content_query(q["question"], named)
                       or q["question"])
            subtask_queries = []
            for src in named:
                year, author = rag._source_author_year(src)
                subtask_queries.append(f"{author} {year} {content}")
            subtask_queries.append(q["question"])
            chunks = merge_groups(
                [rag.retrieve(s, top_k=10) for s in subtask_queries])
        variants = {"no_budget": chunks}
        for cap in CAPS:
            variants[f"budget_{cap}"] = rag.apply_context_budget(
                chunks, max_chars=cap, query=q["question"])
        row = {"id": q["id"], "type": q["primary_type"],
               "subtask_queries": subtask_queries,
               "facts": [f["id"] for f in q["required_facts"]],
               "variants": {}}
        for name, kept in variants.items():
            prompt = rag.build_prompt(q["question"], kept)
            row["variants"][name] = {
                "chunks": len(kept),
                "adjacent_kept": sum(1 for c in kept if c.get("adjacent")),
                "context_chars": sum(len(c["text"]) for c in kept),
                "prompt_chars": len(prompt),
                "est_tokens": estimate_tokens(prompt),
                "fact_hits": [fact_covered(f, kept)
                              for f in q["required_facts"]],
                "page_hits": [page_anchor_covered(f, kept)
                              for f in q["required_facts"]],
            }
        rows.append(row)
        print(q["id"], q["primary_type"],
              {k: (v["prompt_chars"], sum(v["fact_hits"]))
               for k, v in row["variants"].items()}, flush=True)

    summary = {}
    for qtype in ("single", "cross"):
        sub = [r for r in rows if r["type"] == qtype]
        summary[qtype] = {"questions": len(sub),
                          "facts_total": sum(len(r["facts"]) for r in sub)}
        for name in ["no_budget"] + [f"budget_{c}" for c in CAPS]:
            prompts = [r["variants"][name]["prompt_chars"] for r in sub]
            base = [r["variants"]["no_budget"]["fact_hits"] for r in sub]
            hits = [r["variants"][name]["fact_hits"] for r in sub]
            rescued = hurt = 0
            for b, h in zip(base, hits):
                for bh, hh in zip(b, h):
                    rescued += bool(hh and not bh)
                    hurt += bool(bh and not hh)
            summary[qtype][name] = {
                "prompt_chars_median": statistics.median(prompts),
                "prompt_chars_max": max(prompts),
                "facts_hit": sum(sum(h) for h in hits),
                "page_anchor_hit": sum(
                    sum(r["variants"][name]["page_hits"]) for r in sub),
                "rescued_vs_no_budget": rescued,
                "hurt_vs_no_budget": hurt,
            }
    out = {"schema": "s3-context-budget-offline/1", "store_count": count,
           "conditions": {
               "planner_simulation": "每篇点名论文一个子任务 + 原问题对比子任务"
                                     "（确定性构造，非真实 Planner 措辞）",
               "vector_query": "中文原题/内容查询，无 LLM 翻译",
               "cloud_tokens": 0},
           "summary": summary, "per_question": rows}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "context-budget.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
