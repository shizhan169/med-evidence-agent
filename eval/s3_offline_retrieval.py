"""S3 离线检索对照（零云端 token）。

36 道可答文本开发题（Q01-Q36，71 个必要事实），真实本地向量（bge-m3）
+ BM25 + 本地 bge-reranker-base（max_length=512）。不调用 LLM：
向量查询用中文原题（多篇点名时用生产 _comparison_content_query），
与生产“LLM 翻译后查询”不同，报告中如实标注。

事实覆盖判定：保留片段中，同 (source,page) 片段按 chunk_start 拼接后
归一化文本包含该事实任一 evidence_group 的全部 quote（归一化=小写、
只留字母数字）。跨 chunk 边界的 quote 只有相邻片段都在场才算覆盖。
另报页级锚点（source+page 在场）作次要口径。

用法：
  python -m eval.s3_offline_retrieval --store <chroma> --embed <bge-m3> \
      --reranker <bge-reranker-base> --out <dir>
store count != 5085 时 loud 退出（退出码 2），不产出指标。
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import rag  # noqa: E402

EXPECTED_STORE_COUNT = 5085
MAX_CONTEXT_CHARS = 12000


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _p95(values):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)]


def fact_covered(fact, chunks):
    by_page = {}
    for c in chunks:
        by_page.setdefault((c["source"], int(c["page"])), []).append(c)
    joined = {}
    for key, lst in by_page.items():
        lst = sorted(lst, key=lambda c: c.get("chunk_start", 0))
        joined[key] = _norm(" ".join(c["text"] for c in lst))
    for group in fact.get("evidence_groups") or []:
        if group and all(
            _norm(ev["quote"]) in joined.get((ev["source"], int(ev["page"])), "")
            for ev in group
        ):
            return True
    return False


def page_anchor_covered(fact, chunks):
    pages = {(c["source"], int(c["page"])) for c in chunks}
    for group in fact.get("evidence_groups") or []:
        if group and all((ev["source"], int(ev["page"])) in pages for ev in group):
            return True
    return False


def assemble(chunks, max_chars=MAX_CONTEXT_CHARS):
    return rag._assemble_context(list(chunks), max_chars=max_chars)


def rrf_order(lists, top_k, downweight=None):
    scores, best, first, by_id = {}, {}, {}, {}
    order = 0
    for lst in lists:
        for rank, c in enumerate(lst, start=1):
            cid = c["id"]
            if cid not in by_id:
                by_id[cid] = c
                first[cid] = order
                order += 1
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rag.RRF_K + rank)
            best[cid] = min(best.get(cid, rank), rank)
    if downweight:
        for cid, c in by_id.items():
            scores[cid] *= downweight(c)
    ranked = sorted(scores, key=lambda cid: (-scores[cid], best[cid], first[cid]))
    return [by_id[cid] for cid in ranked[:top_k]]


def is_reference_chunk(c):
    sec = (c.get("section") or "").lower()
    if "reference" in sec or "参考文献" in sec or "bibliograph" in sec:
        return True
    head = (c["text"] or "")[:200].lower()
    return bool(re.search(r"\breferences\b", head)) and c.get("type") != "caption"


def variants_for(q, ctx):
    vec15, bm15 = ctx["vec"][:15], ctx["bm"][:15]
    vec30, bm30 = ctx["vec"][:30], ctx["bm"][:30]
    scores = ctx["rerank_scores"]
    named = ctx["named"]

    def by_rerank(pool, keep):
        return sorted(pool, key=lambda c: -scores.get(c["id"], -1e9))[:keep]

    pool15 = rrf_order([vec15, bm15], 15)
    pool30 = rrf_order([vec30, bm30], 30)
    out = {}
    prod_pool = ctx["per_paper_pool"] if len(named) >= 2 else pool15
    out["prod_rerank5"] = assemble(by_rerank(prod_pool, 5))
    out["rrf5_pool15"] = assemble(pool15[:5])
    out["rrf10_pool15"] = assemble(pool15[:10])
    out["rerank5_pool15"] = assemble(by_rerank(pool15, 5))
    out["rerank10_pool15"] = assemble(by_rerank(pool15, 10))
    out["rrf10_pool30"] = assemble(pool30[:10])
    out["rerank10_pool30"] = assemble(by_rerank(pool30, 10))
    rrf_rank = {c["id"]: i + 1 for i, c in enumerate(pool15)}
    rerank_rank = {c["id"]: i + 1 for i, c in enumerate(by_rerank(pool15, len(pool15)))}
    fused_rank = sorted(
        pool15,
        key=lambda c: -(1.0 / (60 + rrf_rank[c["id"]]) + 1.0 / (60 + rerank_rank[c["id"]])),
    )
    out["rank_fusion10_pool15"] = assemble(fused_rank[:10])
    keep = by_rerank(pool15, 10)
    keep_ids = {c["id"] for c in keep}
    for c in pool15[:3]:
        if c["id"] not in keep_ids:
            keep = keep[:-1] + [c]
            keep_ids.add(c["id"])
    out["rerank10_keep_rrf_top3"] = assemble(keep)
    if len(named) >= 2:
        chosen, chosen_ids = [], set()
        for src in named:
            for c in pool30:
                if c["source"] == src and c["id"] not in chosen_ids:
                    chosen.append(c)
                    chosen_ids.add(c["id"])
                    if sum(1 for x in chosen if x["source"] == src) >= 2:
                        break
        for c in pool30:
            if len(chosen) >= 10:
                break
            if c["id"] not in chosen_ids:
                chosen.append(c)
                chosen_ids.add(c["id"])
        out["per_paper_quota2_rrf10_pool30"] = assemble(chosen[:10])
        out["per_paper_prod_rrf"] = assemble(ctx["per_paper_pool"])
    pool_dw = rrf_order([vec15, bm15], 15,
                        downweight=lambda c: 0.5 if is_reference_chunk(c) else 1.0)
    out["rrf10_ref_downweight"] = assemble(pool_dw[:10])
    base = pool15[:10]
    adj, seen = [], {c["id"] for c in base}
    for c in base[:5]:
        nxt = ctx["next_chunk"].get(c["id"])
        if nxt and nxt["id"] not in seen:
            adj.append(nxt)
            seen.add(nxt["id"])
    out["rrf10_plus_adjacent"] = assemble(base + adj)
    adj10, seen10 = [], {c["id"] for c in base}
    for c in base[:10]:
        nxt = ctx["next_chunk"].get(c["id"])
        if nxt and nxt["id"] not in seen10:
            adj10.append(nxt)
            seen10.add(nxt["id"])
    out["rrf10_plus_adjacent10"] = assemble(base + adj10)
    pool_cap = rrf_order([vec15, bm15], 15,
                         downweight=lambda c: 0.5 if c.get("type") == "caption" else 1.0)
    out["rrf10_caption_downweight"] = assemble(pool_cap[:10])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--embed", required=True)
    ap.add_argument("--reranker", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="eval/datasets/dev_v3.jsonl")
    args = ap.parse_args(argv)

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=args.store, settings=Settings(anonymized_telemetry=False))
    coll = client.get_collection("medevidence")
    count = coll.count()
    if count != EXPECTED_STORE_COUNT:
        print(f"LOUD STOP: store count={count} != {EXPECTED_STORE_COUNT}",
              file=sys.stderr)
        return 2
    data = coll.get(include=["documents", "metadatas"])
    all_chunks = []
    for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        section = ""
        text = doc or ""
        if text.startswith("【文献："):
            head, _, rest = text.partition("\n")
            parts = head.strip("【】").split("｜")
            section = parts[-1] if parts else ""
            text = rest
        all_chunks.append({
            "id": cid, "text": text, "source": meta.get("source", "未知"),
            "page": int(meta.get("page", 0)),
            "chunk_start": int(meta.get("chunk_start", 0)),
            "type": meta.get("type", "text"), "section": section,
        })
    by_id = {c["id"]: c for c in all_chunks}
    next_chunk = {}
    by_source = {}
    for c in all_chunks:
        by_source.setdefault(c["source"], []).append(c)
    for lst in by_source.values():
        lst.sort(key=lambda c: (c["page"], c["chunk_start"], c["id"]))
        for a, b in zip(lst, lst[1:]):
            next_chunk[a["id"]] = b

    from rank_bm25 import BM25Okapi
    corpus = [
        rag._tokenize(c["source"].replace("-", " ").replace("_", " "))
        + rag._tokenize(c["text"])
        for c in all_chunks
    ]
    bm25 = BM25Okapi(corpus)

    questions = [json.loads(l) for l in open(args.dev, encoding="utf-8")]
    text_qs = [q for q in questions if q["primary_type"] in ("single", "cross")]
    sources = sorted({c["source"] for c in all_chunks})

    from sentence_transformers import CrossEncoder, SentenceTransformer
    embedder = SentenceTransformer(args.embed, local_files_only=True)
    reranker = CrossEncoder(args.reranker, max_length=512, local_files_only=True)

    # 预计算每题命名论文/内容查询并批量编码
    prepared = []
    for q in text_qs:
        named0 = rag._named_papers(q["question"], sources)
        content0 = rag._comparison_content_query(q["question"], named0) if len(named0) >= 2 else ""
        prepared.append((named0, content0, content0 or q["question"]))
    t_enc = time.perf_counter()
    all_emb = embedder.encode([x[2] for x in prepared], batch_size=8,
                              normalize_embeddings=True).tolist()
    encode_total_ms = (time.perf_counter() - t_enc) * 1000
    per_q = []
    timings = {"vector_bm25_ms": [], "rerank15_ms_est": [], "rerank30_ms_est": []}
    trunc = {"pairs": 0, "over_512_tokens": 0}
    for qi, q in enumerate(text_qs):
        t0 = time.perf_counter()
        named, content_q, vector_q = prepared[qi]
        tokens = rag._query_tokens(content_q or q["question"])
        qemb = [all_emb[qi]]
        res = coll.query(query_embeddings=qemb, n_results=30)
        vec = [by_id[i] for i in res["ids"][0]]
        scores_bm = bm25.get_scores(tokens)
        ranked = sorted(range(len(scores_bm)), key=lambda i: -scores_bm[i])
        bm = [all_chunks[i] for i in ranked if scores_bm[i] > 0][:30]
        per_paper_pool = []
        if len(named) >= 2:
            per_k = max(2, 10 // len(named))
            for src in named:
                res_s = coll.query(query_embeddings=qemb, n_results=15,
                                   where={"source": src})
                v_s = [by_id[i] for i in res_s["ids"][0]]
                k_s = [all_chunks[i] for i in ranked
                       if scores_bm[i] > 0 and all_chunks[i]["source"] == src][:15]
                per_paper_pool.extend(rrf_order([v_s, k_s], per_k))
        timings["vector_bm25_ms"].append((time.perf_counter() - t0) * 1000)

        pool30 = rrf_order([vec, bm], 30)
        union = {c["id"]: c for c in pool30}
        for c in per_paper_pool:
            union.setdefault(c["id"], c)
        pairs = [(q["question"], c["text"]) for c in union.values()]
        t1 = time.perf_counter()
        rscores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
        rerank_union_ms = (time.perf_counter() - t1) * 1000
        timings["rerank15_ms_est"].append(
            rerank_union_ms * min(15, len(pairs)) / max(1, len(pairs)))
        timings["rerank30_ms_est"].append(
            rerank_union_ms * min(30, len(pairs)) / max(1, len(pairs)))
        tok = getattr(reranker, "tokenizer", None)
        if tok is not None:
            enc = tok([a for a, _ in pairs], [b for _, b in pairs])["input_ids"]
            trunc["pairs"] += len(enc)
            trunc["over_512_tokens"] += sum(1 for ids in enc if len(ids) > 512)
        ctx = {
            "vec": vec, "bm": bm, "named": named,
            "per_paper_pool": per_paper_pool, "next_chunk": next_chunk,
            "rerank_scores": {c["id"]: float(s)
                              for c, s in zip(union.values(), rscores)},
        }
        variants = variants_for(q, ctx)
        rec = {
            "id": q["id"], "type": q["primary_type"], "named": named,
            "vector_query_mode": "content_query" if content_q else "zh_original_no_llm",
            "bm25_tokens": tokens,
            "facts": [f["id"] for f in q["required_facts"]],
            "variants": {},
        }
        for name, chunks in variants.items():
            fact_hits = [fact_covered(f, chunks) for f in q["required_facts"]]
            rr = 0.0
            for i, c in enumerate(chunks, start=1):
                if any(fact_covered(f, [c]) for f in q["required_facts"]):
                    rr = 1.0 / i
                    break
            rec["variants"][name] = {
                "chunk_ids": [c["id"] for c in chunks],
                "fact_hits": fact_hits,
                "page_hits": [page_anchor_covered(f, chunks)
                              for f in q["required_facts"]],
                "fact_hits_at5": [fact_covered(f, chunks[:5])
                                  for f in q["required_facts"]],
                "fact_hits_at10": [fact_covered(f, chunks[:10])
                                   for f in q["required_facts"]],
                "all_facts": all(fact_hits), "rr": rr,
                "chars": sum(len(c["text"]) for c in chunks),
            }
        per_q.append(rec)
        print(q["id"], "named", len(named),
              {k: sum(v["fact_hits"]) for k, v in rec["variants"].items()
               if k in ("prod_rerank5", "rrf10_pool15", "rrf10_pool30")},
              "/", len(q["required_facts"]), flush=True)

    all_names = sorted({n for r in per_q for n in r["variants"]})
    summary = {}
    base_name = "rrf10_pool15"
    for name in all_names:
        recs = [r for r in per_q if name in r["variants"]]
        cross = [r for r in recs if r["type"] == "cross"]
        summary[name] = {
            "questions": len(recs),
            "facts_hit": sum(sum(r["variants"][name]["fact_hits"]) for r in recs),
            "facts_total": sum(len(r["facts"]) for r in recs),
            "page_anchor_hit": sum(sum(r["variants"][name]["page_hits"]) for r in recs),
            "recall_at5_facts": sum(sum(r["variants"][name]["fact_hits_at5"]) for r in recs),
            "recall_at10_facts": sum(sum(r["variants"][name]["fact_hits_at10"]) for r in recs),
            "full_questions": sum(1 for r in recs if r["variants"][name]["all_facts"]),
            "mrr": round(sum(r["variants"][name]["rr"] for r in recs) / max(1, len(recs)), 4),
            "cross_facts_hit": sum(sum(r["variants"][name]["fact_hits"]) for r in cross),
            "cross_facts_total": sum(len(r["facts"]) for r in cross),
            "cross_full": sum(1 for r in cross if r["variants"][name]["all_facts"]),
            "cross_questions": len(cross),
            "avg_chars": round(sum(r["variants"][name]["chars"] for r in recs) / max(1, len(recs))),
        }
        if name != base_name:
            rescued, hurt = [], []
            for r in recs:
                b = r["variants"][base_name]["fact_hits"]
                v = r["variants"][name]["fact_hits"]
                for fid, bh, vh in zip(r["facts"], b, v):
                    if vh and not bh:
                        rescued.append(fid)
                    if bh and not vh:
                        hurt.append(fid)
            summary[name]["vs_rrf10_pool15"] = {
                "rescued": rescued, "hurt": hurt,
                "net": len(rescued) - len(hurt),
            }
    out = {
        "schema": "s3-offline-retrieval/1",
        "store_count": count,
        "conditions": {
            "questions": "dev 36 answerable text (Q01-Q36), 71 required facts",
            "vector_query": "zh original (no LLM translation); content_query for >=2 named papers",
            "rerank_query": "zh original", "reranker_max_length": 512,
            "max_context_chars": MAX_CONTEXT_CHARS,
            "bm25_corpus": "filename tokens + stripped body (production also indexes context line)",
            "cloud_tokens": 0, "query_encode_total_ms": round(encode_total_ms,1), "query_encode_note": "36 queries batched; per-question vector_bm25 timing excludes encode",
        },
        "rerank_truncation": trunc,
        "timings_ms": {k: {"p50": round(sorted(v)[len(v) // 2], 1) if v else None,
                           "p95": round(_p95(v), 1) if v else None, "n": len(v),
                           "note": "rerank15/30 est. from union scoring time pro-rata by pairs"}
                       for k, v in timings.items()},
        "summary": summary,
        "per_question": per_q,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
