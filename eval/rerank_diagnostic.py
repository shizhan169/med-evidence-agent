"""S1 重排诊断（E01–E04）：等条件比较 RRF 与 bge-reranker-base、保留 5 与 10。

只做诊断，不改 app 核心行为：复用 app.rag 的分词 / RRF / 组装函数与
app.ingest 的切分，但候选生成、排序、归因都在本文件里显式完成，
每一步都落盘保存，避免“只看最终片段、不知道证据在哪一步丢的”。

实验定义（计划书第 8 页，固定不变的量）：
- 题目：eval/test_questions.md 的非图表可回答开发题 Q01–Q23（23 道）。
  应拒答题（R）没有原文锚点、图表题（F/FR）不走文本路径，都不进本诊断；
  结论覆盖这 23 道完整适用子集，Q01/Q05/Q11/Q18/Q19 只是重点看。
- 查询文本固定：中文原题为 query_zh；向量查询默认用中文原题
  （= 生产 retrieve 不传 llm_call 时的行为，离线可复现）；
  英文缓存查询 ENGLISH_QUERY_CACHE 目前为空（仓库里没有缓存译文），
  传 --vector-query-mode cache 时缺译文的题直接报错，不现编译文。
  BM25 token 用原题（多篇题用生产同款 _comparison_content_query），
  重排查询用中文原题（与生产 _rerank(query, ...) 一致）。
- 两路各取前 15（向量 15 + BM25 15），按 chunk ID 去重，RRF 融合取前 15
  作为候选池；上下文预算固定为生产 MAX_CONTEXT_CHARS=12000。
- 只变两个因素：排序（RRF 顺序 vs bge-reranker-base 分数顺序）×
  保留数量（5 vs 10）。E01=RRF/5，E02=RRF/10，E03=重排/5，E04=重排/10。
- 单篇/未点名题：候选池 = 全库两路融合前 15（真实候选，原样保存）。
- 多篇点名题（>=2 篇）：每篇各取向量 15 + BM25 15、篇内 RRF 融合前 15，
  四组实验共用同一份按篇候选。RRF 排序 = 按篇内名次轮转交错
  （保留“每篇都有份”的配额精神）；重排排序 = cross-encoder 对
  全部按篇候选全局打分。注意这与生产 _retrieve_per_paper 的
  per_paper_k 截断（top_k=5 时每篇 2 条、10 时每篇 5 条）不同：
  生产截断把“保留数量”和“候选池大小”绑在一起，没法等条件比较，
  所以诊断里把候选池固定、只变排序与保留数，生产 per_paper_k 另行记录。
- 原文锚点：预期来源（文件 + 页码），跨篇题 Q18/Q19 含次来源
  （与 eval/run_eval.py 的 SECONDARY_SOURCES 同口径）。锚点是页级：
  任一片段命中（文件对 + 页码对）即算该来源证据在场。
- 归因（每个锚点来源、每组实验）：未召回（两路前 15 都没有）/
  融合截掉（进了某一路前 15、没进融合前 15 池，或 RRF 顺序下
  排在保留数之外）/ 重排挤掉（在池里、重排后排在保留数之外）/
  预算截掉（进了保留名单、被 12000 字组装预算截掉）/
  回答漏用（进了最终片段但正文引用没用——无真实 LLM 时标未验，不生成）。
- 人工加入正确证据只作诊断（inject_anchor_candidates），
  结果单独标记 manual_diagnostic_not_measured，绝不计入实测汇总。
- 模型加载失败直接抛错（loud），绝不退回 RRF 冒充重排；
  store count 与预期不符直接抛错，不在空库/残库上跑出“结论”。

三种模式：
- audit：只读审计 store（副本路径）与模型文件，不跑题。
- bm25-only：真实 PDF 切分 + 真实 BM25 候选（+ 真实重排模型打分），
  向量一路缺失并明确标记。不是完整 E01–E04，只能看 BM25 候选池内
  重排的救回/误伤，不能归因向量召回。
- full：真实 store（须为隔离副本）+ 真实 embedding + BM25 + 重排，
  完整 E01–E04。embedding 模型缺失时 loud 失败，不下载模型。

用法（仓库根目录）：
    python eval/rerank_diagnostic.py --mode audit \
        --store /tmp/s1-audit/chroma-copy \
        --embed-model ~/workspace/med-evidence-agent/models/bge-m3 \
        --reranker-model ~/workspace/med-evidence-agent/models/bge-reranker-base
    python eval/rerank_diagnostic.py --mode bm25-only \
        --reranker-model ~/workspace/med-evidence-agent/models/bge-reranker-base \
        --out /tmp/s1-audit/bm25-only.json
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# 离线铁律：任何模型加载都不许联网下载。必须在 import
# sentence_transformers / transformers 之前设置，所以放在文件头。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "eval") in sys.path:
    sys.path.remove(str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

from app import rag  # noqa: E402

SCHEMA_VERSION = "s1-rerank-diagnostic/1"
EXPECTED_STORE_COUNT = 5085
POOL_PER_SIDE = 15          # 向量 / BM25 各取前 15（与生产 RRF_POOL_PER_SIDE 一致）
FUSED_POOL_SIZE = 15        # 融合后候选池（与生产重排池 RERANK_POOL_PER_SIDE 一致）
KEEP_OPTIONS = (5, 10)
MAX_CONTEXT_CHARS = rag.MAX_CONTEXT_CHARS  # 12000，固定输入上限
EXPERIMENTS = {
    "E01": {"ordering": "rrf", "keep": 5},
    "E02": {"ordering": "rrf", "keep": 10},
    "E03": {"ordering": "rerank", "keep": 5},
    "E04": {"ordering": "rerank", "keep": 10},
}
# 关键比较：固定保留数比排序（E03-E01、E04-E02），固定排序比保留数（E02-E01、E04-E03）
COMPARISONS = [("E03", "E01"), ("E04", "E02"), ("E02", "E01"), ("E04", "E03")]

# 英文缓存查询：仓库里没有现成缓存译文，保持为空。
# 要做“中文 vs 缓存英文”对照时，把逐题译文填进来并注明来源，
# 缺译文的题在 cache 模式下 loud 报错，不许现编。
ENGLISH_QUERY_CACHE = {}

# 跨篇题次来源（与 eval/run_eval.py SECONDARY_SOURCES 同口径，题库文件头有说明）
SECONDARY_SOURCES = {
    "Q18": [{"file": "2020-pomponio-harmonization-mri-datasets.pdf", "pages": [2, 3]}],
    "Q19": [{"file": "2026-ho-unified-multi-cohort-harmonisation.pdf", "pages": [2]}],
}

_BLOCK_RE = re.compile(r"^###\s+(Q\d+|R\d+|FR\d+|F\d+)\s*$", re.M)
_FIELD_RE = re.compile(r"^(问题|类型|预期答案|预期来源|拒答原因)：(.*)$")
_SOURCE_RE = re.compile(r"^(.+\.pdf)\s+p\.(.+)$")


class DiagnosticBlocked(RuntimeError):
    """诊断前置条件不满足（空库 / 模型缺失 / 译文缺失）。

    必须 loud 停下并报告阻塞证据，不许在残缺条件下跑出数字冒充实测。
    """


# ---------------------------------------------------------------- 题目与锚点

def parse_sources(source_text):
    sources = []
    for part in re.split(r"[;；]", source_text or ""):
        part = part.strip()
        if not part:
            continue
        m = _SOURCE_RE.match(part)
        if m:
            sources.append({
                "file": m.group(1),
                "pages": [int(n) for n in re.findall(r"\d+", m.group(2))],
            })
    return sources


def load_dev_text_questions(path=None):
    """读开发题库，只取非图表可回答题 Q01–Q23（完整适用子集）。"""
    path = Path(path) if path else ROOT / "eval" / "test_questions.md"
    text = path.read_text(encoding="utf-8")
    blocks = [(m.group(1), m.start()) for m in _BLOCK_RE.finditer(text)]
    questions = []
    for i, (qid, start) in enumerate(blocks):
        if not re.fullmatch(r"Q\d+", qid):
            continue  # R 应拒答、F/FR 图表题不进文本重排诊断
        end = blocks[i + 1][1] if i + 1 < len(blocks) else len(text)
        fields = {}
        for line in text[start:end].splitlines():
            m = _FIELD_RE.match(line.strip())
            if m:
                fields[m.group(1)] = m.group(2).strip()
        if fields.get("类型") != "可回答":
            continue
        anchors = parse_sources(fields.get("预期来源", ""))
        for extra in SECONDARY_SOURCES.get(qid, []):
            if extra["file"] not in [a["file"] for a in anchors]:
                anchors.append(dict(extra))
        if not anchors:
            raise DiagnosticBlocked(f"{qid} 没有预期来源锚点，不能做归因")
        questions.append({
            "id": qid,
            "question_zh": fields.get("问题", ""),
            "expected_answer": fields.get("预期答案", ""),
            "anchors": anchors,
        })
    return questions


def vector_query_for(question, mode="zh"):
    if mode == "zh":
        return question["question_zh"]
    if mode == "cache":
        q = ENGLISH_QUERY_CACHE.get(question["id"])
        if not q:
            raise DiagnosticBlocked(
                f"{question['id']} 没有缓存英文查询，cache 模式不能现编译文；"
                "请先把译文填入 ENGLISH_QUERY_CACHE 并注明来源")
        return q
    raise ValueError(f"未知 vector-query-mode: {mode}")


def anchor_hit(chunk, anchor):
    return (chunk.get("source") == anchor["file"]
            and int(chunk.get("page", -1)) in anchor["pages"])


# ---------------------------------------------------------------- 审计

def audit_store(store_path, expected=EXPECTED_STORE_COUNT):
    """只读审计 Chroma store。store_path 必须是副本/隔离路径，
    本函数只 list/count/get，不写。返回审计 dict；count 不符不抛错，
    由调用方决定 loud 停下（audit 模式要把证据完整报出来）。"""
    store_path = Path(store_path).expanduser()
    result = {"path": str(store_path), "exists": store_path.exists(),
              "expected_count": expected, "collections": [],
              "store_count": None, "ok": False}
    if not store_path.exists():
        result["error"] = "store 路径不存在"
        return result
    result["files"] = sorted(
        str(p.relative_to(store_path)) for p in store_path.rglob("*") if p.is_file())
    try:
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(
            path=str(store_path),
            settings=Settings(anonymized_telemetry=False))
        for col in client.list_collections():
            result["collections"].append(
                {"name": col.name, "count": col.count()})
    except Exception as e:  # 审计要报证据，不吞
        result["error"] = f"{type(e).__name__}: {e}"
        return result
    counts = {c["name"]: c["count"] for c in result["collections"]}
    result["store_count"] = counts.get(rag.COLLECTION)
    result["ok"] = result["store_count"] == expected
    return result


def audit_model_dir(model_path, required_files):
    model_path = Path(model_path).expanduser()
    result = {"path": str(model_path), "exists": model_path.exists(),
              "files": {}, "ok": False}
    if not model_path.exists():
        result["error"] = "模型目录不存在"
        return result
    for name in required_files:
        p = model_path / name
        result["files"][name] = p.stat().st_size if p.exists() else None
    result["ok"] = all(v for v in result["files"].values())
    return result


RERANKER_REQUIRED = ["config.json", "model.safetensors", "tokenizer.json",
                     "tokenizer_config.json", "special_tokens_map.json"]
EMBED_REQUIRED = ["config.json", "modules.json", "tokenizer.json"]


def require_store_ok(audit):
    if not audit["ok"]:
        raise DiagnosticBlocked(
            f"store count 不符，停止诊断：path={audit['path']} "
            f"expected={audit['expected_count']} actual={audit['store_count']} "
            f"collections={audit['collections']} error={audit.get('error')}")


def load_reranker(model_path):
    """加载真实 cross-encoder。失败 loud 抛错，绝不退回 RRF 冒充重排。"""
    model_path = Path(model_path).expanduser()
    audit = audit_model_dir(model_path, RERANKER_REQUIRED)
    if not audit["ok"]:
        raise DiagnosticBlocked(f"重排模型文件不完整，不能冒充重排：{audit}")
    try:
        from sentence_transformers import CrossEncoder
        # 必须显式 max_length=512（模型上限）：不设时 sentence-transformers
        # 不截断，长片段 token 数超 512 会在位置编码处 IndexError
        # （2026-12-22 实测复现；生产 _rerank 没设，靠 except 退回原顺序）。
        return CrossEncoder(str(model_path), max_length=512)
    except Exception as e:
        raise DiagnosticBlocked(
            f"重排模型加载失败（{type(e).__name__}: {e}），不能冒充重排") from e


def rerank_scores(reranker, query, chunks):
    """对候选池逐条打分，保存重排输入与分数。打分失败 loud 抛错。"""
    if not chunks:
        return []  # 空候选池不喂模型（predict([]) 行为各版本不一）
    pairs = [(query, c["text"]) for c in chunks]
    try:
        scores = reranker.predict(pairs)
    except Exception as e:
        raise DiagnosticBlocked(
            f"重排打分失败（{type(e).__name__}: {e}），不能冒充重排") from e
    out = []
    for c, s in zip(chunks, scores):
        rec = {"chunk_id": c["id"], "score": float(s),
               "input_query_chars": len(query),
               "input_text_chars": len(c["text"])}
        # 模型 max_length=512 token（xlm-roberta），超长会被 tokenizer 截断；
        # 能数 token 就如实记录截断，不能数就标未验，不猜。
        tok = getattr(reranker, "tokenizer", None)
        max_len = getattr(reranker, "max_length", None) or 512
        if tok is not None:
            try:
                n = len(tok(query, c["text"])["input_ids"])
                rec["input_tokens"] = n
                rec["truncated_by_model"] = n > max_len
            except Exception:
                rec["truncated_by_model"] = "未验（tokenizer 计数失败）"
        else:
            rec["truncated_by_model"] = "未验（无 tokenizer）"
        out.append(rec)
    return out


# ---------------------------------------------------------------- 候选池

def _rank_map(chunks):
    return {c["id"]: i + 1 for i, c in enumerate(chunks)}


def build_pool(vector_chunks, bm25_chunks, fused_size=FUSED_POOL_SIZE):
    """两路各前 15 -> RRF 融合前 fused_size。保存每条候选的两路名次与 RRF 名次/分。"""
    fused = rag._rrf_fuse([vector_chunks, bm25_chunks], top_k=fused_size)
    v_rank, b_rank = _rank_map(vector_chunks), _rank_map(bm25_chunks)
    pool = []
    for i, c in enumerate(fused):
        cid = c["id"]
        score = 0.0
        if cid in v_rank:
            score += 1.0 / (rag.RRF_K + v_rank[cid])
        if cid in b_rank:
            score += 1.0 / (rag.RRF_K + b_rank[cid])
        pool.append({**c, "vector_rank": v_rank.get(cid),
                     "bm25_rank": b_rank.get(cid),
                     "rrf_rank": i + 1, "rrf_score": score})
    return pool


def interleave_per_paper(per_paper_pools):
    """多篇 RRF 排序：按篇内 RRF 名次轮转交错，同一 chunk 只留第一次。"""
    out, seen = [], set()
    depth = max((len(p) for p in per_paper_pools), default=0)
    for r in range(depth):
        for pool in per_paper_pools:
            if r < len(pool) and pool[r]["id"] not in seen:
                seen.add(pool[r]["id"])
                out.append(pool[r])
    return out


def run_experiments(pool_rrf_order, rerank_score_by_id, keep_options=KEEP_OPTIONS):
    """同一候选池，只变排序与保留数，跑 E01–E04（或子集）。

    pool_rrf_order: 候选池（RRF 顺序，每条带 id/text/source/page）。
    rerank_score_by_id: {chunk_id: score}；为 None 表示重排不可用，
    此时 E03/E04 标 blocked，绝不用 RRF 顺序冒充。
    组装固定走生产 _assemble_context（去重 + 12000 字预算）。
    """
    results = {}
    for exp, cfg in EXPERIMENTS.items():
        if cfg["keep"] not in keep_options:
            continue
        if cfg["ordering"] == "rerank" and rerank_score_by_id is None:
            results[exp] = {"status": "blocked_reranker_unavailable",
                            "ordering": "rerank", "keep": cfg["keep"],
                            "kept_ids": [], "final_ids": []}
            continue
        if cfg["ordering"] == "rrf":
            ordered = list(pool_rrf_order)
        else:
            ordered = sorted(
                pool_rrf_order,
                key=lambda c: (-rerank_score_by_id[c["id"]], c.get("rrf_rank", 10 ** 9)))
        kept = ordered[:cfg["keep"]]
        final = rag._assemble_context(kept, max_chars=MAX_CONTEXT_CHARS)
        results[exp] = {
            "status": "ok", "ordering": cfg["ordering"], "keep": cfg["keep"],
            "ordered_ids": [c["id"] for c in ordered],
            "kept_ids": [c["id"] for c in kept],
            "final_ids": [c["id"] for c in final],
            "budget_dropped_ids": [c["id"] for c in kept
                                   if c["id"] not in {f["id"] for f in final}],
            "final_chars": sum(len(c["text"]) for c in final),
            # 无真实 LLM：正文引用未验、不生成，不伪造
            "body_citations": "未验（无真实 LLM，未生成回答）",
        }
    return results


# ---------------------------------------------------------------- 归因

def attribute_anchor(anchor, raw_vector, raw_bm25, pool, exp_result,
                     answer_citation_ids=None):
    """单个锚点来源在某组实验里的丢失位置。

    返回 dict：state ∈ 在最终片段 / 未召回 / 融合截掉 / 重排挤掉 /
    预算截掉 / 回答漏用 / 未验；附命中片段 ID 与名次证据。
    """
    if exp_result.get("status") != "ok":
        return {"anchor": anchor, "state": "未验",
                "reason": exp_result.get("status")}
    pool_by_id = {c["id"]: c for c in pool}
    final_ids = exp_result["final_ids"]
    kept_ids = exp_result["kept_ids"]
    ordered_ids = exp_result["ordered_ids"]

    def hits(chunks):
        return [c for c in chunks if anchor_hit(c, anchor)]

    final_hits = [pool_by_id[i] for i in final_ids
                  if i in pool_by_id and anchor_hit(pool_by_id[i], anchor)]
    if final_hits:
        if answer_citation_ids is not None and not any(
                c["id"] in answer_citation_ids for c in final_hits):
            return {"anchor": anchor, "state": "回答漏用",
                    "chunk_ids": [c["id"] for c in final_hits]}
        return {"anchor": anchor, "state": "在最终片段",
                "chunk_ids": [c["id"] for c in final_hits],
                "body_citation": ("已用" if answer_citation_ids is not None
                                  else "未验（无真实 LLM）")}
    kept_hits = [i for i in kept_ids
                 if i in pool_by_id and anchor_hit(pool_by_id[i], anchor)]
    if kept_hits:
        return {"anchor": anchor, "state": "预算截掉", "chunk_ids": kept_hits}
    pool_hits = hits(pool)
    if pool_hits:
        best = min(pool_hits, key=lambda c: ordered_ids.index(c["id"]))
        state = "重排挤掉" if exp_result["ordering"] == "rerank" else "融合截掉"
        return {"anchor": anchor, "state": state,
                "chunk_ids": [c["id"] for c in pool_hits],
                "best_ordered_rank": ordered_ids.index(best["id"]) + 1,
                "keep": exp_result["keep"],
                "vector_rank": best.get("vector_rank"),
                "bm25_rank": best.get("bm25_rank"),
                "rrf_rank": best.get("rrf_rank")}
    raw_hits = hits(raw_vector) + hits(raw_bm25)
    if raw_hits:
        return {"anchor": anchor, "state": "融合截掉",
                "chunk_ids": sorted({c["id"] for c in raw_hits}),
                "reason": "进了某一路前 15，没进融合前 15 候选池"}
    return {"anchor": anchor, "state": "未召回",
            "reason": "候选来源前 15 都没有锚点页片段"
                      "（full=向量+BM25 两路；bm25-only=仅 BM25 一路）"}


def summarize_comparisons(per_question):
    """每组关键比较的救回 / 误伤 / 未变 / 净变化 / 受影响题 ID。

    口径：逐题逐锚点来源看“锚点是否在最终片段”；另报整题口径
    （全部锚点都在最终片段才算整题完整）。blocked 的实验不计。
    """
    summary = {}
    for variant, baseline in COMPARISONS:
        rescued, harmed, unchanged = [], [], 0
        q_rescued, q_harmed, q_unchanged = [], [], 0
        for q in per_question:
            exps = q["experiments"]
            if (exps.get(variant, {}).get("status") != "ok"
                    or exps.get(baseline, {}).get("status") != "ok"):
                continue
            base_states = [a["state"] == "在最终片段"
                           for a in q["attribution"][baseline]]
            var_states = [a["state"] == "在最终片段"
                          for a in q["attribution"][variant]]
            for i, (b, v) in enumerate(zip(base_states, var_states)):
                tag = f"{q['id']}#{i}"
                if v and not b:
                    rescued.append(tag)
                elif b and not v:
                    harmed.append(tag)
                else:
                    unchanged += 1
            if all(var_states) and not all(base_states):
                q_rescued.append(q["id"])
            elif all(base_states) and not all(var_states):
                q_harmed.append(q["id"])
            else:
                q_unchanged += 1
        summary[f"{variant}_vs_{baseline}"] = {
            "anchor_level": {
                "rescued": len(rescued), "harmed": len(harmed),
                "unchanged": unchanged,
                "net": len(rescued) - len(harmed),
                "rescued_ids": rescued, "harmed_ids": harmed},
            "question_level_all_anchors": {
                "rescued": len(q_rescued), "harmed": len(q_harmed),
                "unchanged": q_unchanged,
                "net": len(q_rescued) - len(q_harmed),
                "rescued_ids": q_rescued, "harmed_ids": q_harmed},
        }
    return summary


def inject_anchor_candidates(pool, all_chunks, anchors):
    """人工加入正确证据（仅诊断）：把锚点页片段补进候选池。

    返回新池，调用方必须单独标记 manual_diagnostic_not_measured，
    不得并入实测汇总。计划书旧线索（Q05 手动放入仍排 17/18）就是这类诊断。
    """
    pool_ids = {c["id"] for c in pool}
    extra = [c for c in all_chunks
             if c["id"] not in pool_ids
             and any(anchor_hit(c, a) for a in anchors)]
    return list(pool) + extra, [c["id"] for c in extra]


# ---------------------------------------------------------------- 候选来源

class BM25OnlySource:
    """真实 PDF 切分 + 真实 BM25。向量一路缺失，明确标记，不冒充完整 E01–E04。

    切分与入库文档口径和生产一致：chunk_pages 切分、ID 用 rag._chunk_ids
    （按 sorted PDF 顺序全量编号，与 ingest main 一次 add_chunks 一致）、
    BM25 语料 = 文件名 token + (context + 正文) token（同 _get_bm25_index）。
    """

    mode = "bm25_only_offline_not_full_E01_E04"

    def __init__(self, papers_dir, chunks_cache=None):
        from rank_bm25 import BM25Okapi
        from app.ingest import chunk_pages, parse_pdf
        pdfs = sorted(Path(papers_dir).glob("*.pdf"))
        if not pdfs:
            raise DiagnosticBlocked(f"{papers_dir} 里没有 PDF")
        # 切分缓存（可选，/tmp）：key = 全部 PDF 内容 sha256 + ingest.py
        # 内容 sha256，任一变化自动重切。解析 30 篇约 3 分钟，缓存只省
        # 时间，不改变片段口径；命中与否记进 provenance。
        cache_key = None
        chunks = None
        if chunks_cache:
            import hashlib
            h = hashlib.sha256()
            for pdf in pdfs:
                h.update(pdf.name.encode())
                h.update(hashlib.sha256(pdf.read_bytes()).digest())
            h.update(hashlib.sha256(
                (ROOT / "app" / "ingest.py").read_bytes()).digest())
            cache_key = h.hexdigest()
            try:
                saved = json.loads(
                    Path(chunks_cache).expanduser().read_text(encoding="utf-8"))
                if saved.get("key") == cache_key:
                    chunks = saved["chunks"]
            except Exception:
                chunks = None
        self._cache_hit = chunks is not None
        per_paper = {}
        if chunks is None:
            chunks = []
            for pdf in pdfs:
                cs = chunk_pages(parse_pdf(pdf))
                chunks.extend(cs)
            if chunks_cache and cache_key:
                try:
                    p = Path(chunks_cache).expanduser()
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(
                        {"key": cache_key, "chunks": chunks},
                        ensure_ascii=False), encoding="utf-8")
                except Exception:
                    pass  # 缓存写失败只影响速度
        for c in chunks:
            per_paper[c["source"]] = per_paper.get(c["source"], 0) + 1
        ids = rag._chunk_ids(chunks)
        self.chunks = []
        for c, cid in zip(chunks, ids):
            doc = (c.get("context") + "\n" + c["text"]) if c.get("context") else c["text"]
            self.chunks.append({
                "id": cid, "text": c["text"], "source": c["source"],
                "page": int(c["page"]), "type": c.get("type", "text"),
                "chunk_start": int(c.get("chunk_start", 0)),
                "_doc": doc})
        corpus = [rag._tokenize(c["source"].replace("-", " ").replace("_", " "))
                  + rag._tokenize(c["_doc"]) for c in self.chunks]
        self._index = BM25Okapi(corpus)
        self.sources = sorted({c["source"] for c in self.chunks})
        self.provenance = {
            "papers": len(pdfs), "chunks_from_pdfs": len(self.chunks),
            "per_paper_chunks": per_paper,
            "expected_store_count": EXPECTED_STORE_COUNT,
            "count_matches_expected": len(self.chunks) == EXPECTED_STORE_COUNT,
            "caption_chunks": sum(1 for c in self.chunks if c["type"] == "caption"),
            "chunks_cache_hit": self._cache_hit,
        }

    def vector_candidates(self, query, limit=POOL_PER_SIDE, source=None):
        return None  # 缺失，不是空结果：调用方必须标记 vector_unavailable

    def bm25_candidates(self, tokens, limit=POOL_PER_SIDE, source=None):
        if not tokens:
            return []
        scores = self._index.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            c = self.chunks[i]
            if source is not None and c["source"] != source:
                continue
            out.append({k: c[k] for k in
                        ("id", "text", "source", "page", "type", "chunk_start")})
            out[-1]["bm25_score"] = float(scores[i])
            if len(out) >= limit:
                break
        return out


class StoreSource:
    """真实 store（隔离副本）+ 真实 embedding 的完整候选来源。

    前置检查 loud：store count 必须等于预期、embedding 模型文件必须完整，
    否则抛 DiagnosticBlocked，不下载模型、不在空库上跑。
    """

    mode = "full_store"

    def __init__(self, store_path, embed_model, expected=EXPECTED_STORE_COUNT):
        audit = audit_store(store_path, expected=expected)
        require_store_ok(audit)
        embed_audit = audit_model_dir(embed_model, EMBED_REQUIRED)
        if not embed_audit["ok"]:
            raise DiagnosticBlocked(
                f"embedding 模型不完整，不能建/查向量索引（不下载）：{embed_audit}")
        import chromadb
        from chromadb.config import Settings
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction)
        client = chromadb.PersistentClient(
            path=str(Path(store_path).expanduser()),
            settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_collection(
            rag.COLLECTION,
            embedding_function=SentenceTransformerEmbeddingFunction(
                model_name=str(Path(embed_model).expanduser())))
        self.store_audit = audit
        data = self.collection.get(include=["metadatas"])
        self.sources = sorted({(m or {}).get("source", "")
                               for m in data.get("metadatas") or []} - {""})
        self.provenance = {"store": audit, "embed_model": embed_audit}

    def vector_candidates(self, query, limit=POOL_PER_SIDE, source=None):
        where = {"source": source} if source else None
        return rag._vector_chunks(self.collection, query, limit=limit, where=where)

    def bm25_candidates(self, tokens, limit=POOL_PER_SIDE, source=None):
        return rag._keyword_chunks(self.collection, tokens, limit=limit, source=source)


# ---------------------------------------------------------------- 主流程

def diagnose_question(question, source, reranker=None, vector_query_mode="zh"):
    q_zh = question["question_zh"]
    named = rag._named_papers(q_zh, source.sources)
    content_query = (rag._comparison_content_query(q_zh, named)
                     if len(named) >= 2 else "")
    v_query = content_query or vector_query_for(question, vector_query_mode)
    tokens = rag._query_tokens(content_query or q_zh)
    multi = len(named) >= 2

    per_paper = {}
    if multi:
        pools, raw_v_all, raw_b_all = [], [], []
        for src in named:
            v = source.vector_candidates(v_query, source=src)
            b = source.bm25_candidates(tokens, source=src)
            pool = build_pool(v or [], b)
            for c in pool:
                c["per_paper_source"] = src
            pools.append(pool)
            raw_v_all.extend(v or [])
            raw_b_all.extend(b)
            per_paper[src] = {
                "vector_top15_ids": None if v is None else [c["id"] for c in v],
                "bm25_top15_ids": [c["id"] for c in b],
                "fused_pool_ids": [c["id"] for c in pool]}
        pool = interleave_per_paper(pools)
        raw_vector, raw_bm25 = raw_v_all, raw_b_all
        vector_unavailable = source.vector_candidates(v_query, source=named[0]) is None
    else:
        v = source.vector_candidates(v_query)
        b = source.bm25_candidates(tokens)
        vector_unavailable = v is None
        raw_vector, raw_bm25 = v or [], b
        pool = build_pool(raw_vector, raw_bm25)

    score_by_id, score_records = None, None
    if reranker is not None:
        score_records = rerank_scores(reranker, q_zh, pool)
        score_by_id = {r["chunk_id"]: r["score"] for r in score_records}
    experiments = run_experiments(pool, score_by_id)
    attribution = {
        exp: [attribute_anchor(a, raw_vector, raw_bm25, pool, res)
              for a in question["anchors"]]
        for exp, res in experiments.items()}

    return {
        "id": question["id"], "question_zh": q_zh,
        "expected_answer": question["expected_answer"],
        "anchors": question["anchors"],
        "named_papers": named, "multi_paper": multi,
        "production_per_paper_k": (
            {str(k): max(2, k // len(named)) for k in KEEP_OPTIONS}
            if multi else None),
        "vector_query": v_query, "vector_query_mode": vector_query_mode,
        "content_query": content_query or None,
        "bm25_tokens": tokens, "rerank_query": q_zh,
        "vector_unavailable": vector_unavailable,
        "raw_vector_top15": [
            {"rank": i + 1, "chunk_id": c["id"], "source": c["source"],
             "page": c["page"]} for i, c in enumerate(raw_vector)],
        "raw_bm25_top15": [
            {"rank": i + 1, "chunk_id": c["id"], "source": c["source"],
             "page": c["page"],
             **({"bm25_score": c["bm25_score"]} if "bm25_score" in c else {})}
            for i, c in enumerate(raw_bm25)],
        "per_paper": per_paper or None,
        "candidate_pool": [
            {"chunk_id": c["id"], "source": c["source"], "page": c["page"],
             "type": c.get("type"), "vector_rank": c.get("vector_rank"),
             "bm25_rank": c.get("bm25_rank"), "rrf_rank": c.get("rrf_rank"),
             "rrf_score": c.get("rrf_score"),
             "per_paper_source": c.get("per_paper_source"),
             "text": c["text"]} for c in pool],
        "rerank_inputs_and_scores": score_records,
        "experiments": experiments,
        "attribution": attribution,
    }


def run_diagnostic(source, reranker=None, questions=None, vector_query_mode="zh"):
    questions = questions or load_dev_text_questions()
    per_question = [diagnose_question(q, source, reranker, vector_query_mode)
                    for q in questions]
    return {
        "schema": SCHEMA_VERSION, "mode": source.mode,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "fixed_conditions": {
            "questions": [q["id"] for q in questions],
            "pool_per_side": POOL_PER_SIDE, "fused_pool_size": FUSED_POOL_SIZE,
            "keep_options": list(KEEP_OPTIONS),
            "max_context_chars": MAX_CONTEXT_CHARS,
            "rrf_k": rag.RRF_K, "vector_query_mode": vector_query_mode,
            "rerank_query": "中文原题（同生产 _rerank）",
            "body_citations": "未验（无真实 LLM，未生成回答）",
            "manual_injection": "未做；如做单独标记，不计实测",
        },
        "provenance": source.provenance,
        "per_question": per_question,
        "summary": summarize_comparisons(per_question),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="S1 E01–E04 重排诊断（离线）")
    ap.add_argument("--mode", choices=["audit", "bm25-only", "full"], required=True)
    ap.add_argument("--papers-dir", default=str(ROOT / "data" / "papers"))
    ap.add_argument("--store", default=None, help="Chroma store 副本/隔离路径")
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--reranker-model", default=None)
    ap.add_argument("--expected-store-count", type=int, default=EXPECTED_STORE_COUNT)
    ap.add_argument("--vector-query-mode", choices=["zh", "cache"], default="zh")
    ap.add_argument("--no-reranker", action="store_true",
                    help="不加载重排模型：E03/E04 标 blocked，不冒充")
    ap.add_argument("--out", default=None, help="结果 JSON 路径（仓库外或 ignored）")
    ap.add_argument("--chunks-cache", default="/tmp/s1-audit/chunks-cache.json",
                    help="bm25-only 切分缓存（/tmp，key 含 PDF 与 ingest 代码哈希）")
    args = ap.parse_args(argv)

    if args.mode == "audit":
        report = {"schema": SCHEMA_VERSION, "mode": "audit",
                  "expected_store_count": args.expected_store_count}
        if args.store:
            report["store"] = audit_store(args.store, args.expected_store_count)
        if args.embed_model:
            report["embed_model"] = audit_model_dir(args.embed_model, EMBED_REQUIRED)
        if args.reranker_model:
            report["reranker_model"] = audit_model_dir(
                args.reranker_model, RERANKER_REQUIRED)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    reranker = None
    if not args.no_reranker:
        if not args.reranker_model:
            raise DiagnosticBlocked("未给 --reranker-model；要么给真实模型路径，"
                                    "要么 --no-reranker 把 E03/E04 标 blocked")
        reranker = load_reranker(args.reranker_model)

    if args.mode == "bm25-only":
        source = BM25OnlySource(args.papers_dir, chunks_cache=args.chunks_cache)
    else:
        if not args.store or not args.embed_model:
            raise DiagnosticBlocked("full 模式必须给 --store（隔离副本）与 --embed-model")
        source = StoreSource(args.store, args.embed_model,
                             expected=args.expected_store_count)

    result = run_diagnostic(source, reranker,
                            vector_query_mode=args.vector_query_mode)
    result["reranker_model"] = (None if args.no_reranker else args.reranker_model)
    if args.out:
        out = Path(args.out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"已写 {out}（mode={result['mode']}，{len(result['per_question'])} 题）")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
