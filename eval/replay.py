"""独立串行评测工具。默认运行合成冒烟用例，只有 answer --live 会重新生成。"""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from app import agent, rag
from app.s3_quality import verify_draft
from eval import scoring
from eval.evidence_audit import evidence_summary, prompt_indices
from eval.run_eval import align_records, evaluate_result

SMOKE = Path(__file__).with_name("datasets") / "smoke.jsonl"


def record_run(*args, **kwargs):
    """替代串行评测进程中的 agent.run。只采集额外字段，复用原响应中的片段和子任务。"""
    search, vector, node = rag.retrieve_with_status, rag._vector_chunks, agent._run_node
    searches, drafts = [], []
    replay = {"searches": searches, "drafts": drafts}

    def record_search(query, top_k=10, llm_call=None):
        item = {"query": query, "top_k": top_k}

        def record_vector(collection, query, *a, **kw):
            item["vector_query"] = query
            return vector(collection, query, *a, **kw)

        with patch.object(rag, "_vector_chunks", record_vector):
            result = search(query, top_k=top_k, llm_call=llm_call)
        item["status"] = result["status"]
        searches.append(item)
        return result

    def record_node(name, fn, state):
        update = node(name, fn, state)
        if name == "answerer":
            replay["retrieval_query"] = state.get("retrieval_query")
            replay["has_history"] = bool(state.get("history") or state.get("history_summary"))
            drafts.append({"draft": update["draft"], "indices": update.get("prompt_chunk_indices")})
        return update

    with patch.object(rag, "retrieve_with_status", record_search), \
            patch.object(agent, "_run_node", record_node):
        result = agent.run(*args, **kwargs)
    result["trace"]["replay"] = replay
    return result


def _retrieve(trace, allow_raw, collection):
    """固定各次检索的原查询和向量查询，按原调用顺序合并。禁止退回 LLM 翻译。"""
    calls = [c for c in trace.get("tool_calls", []) if c.get("success") and not c.get("blocked")]
    if not calls or any(c.get("tool") != "local_search" for c in calls):
        raise ValueError("需要纯本地检索记录，图表和外部工具请从 context 回放")
    searches = trace.get("replay", {}).get("searches")
    if searches is None and allow_raw:
        searches = [c.get("params") or {} for c in calls]
    if not searches or len(searches) != len(calls):
        raise ValueError("缺少对应的检索记录，旧记录仅可用 --raw-query 近似重放")
    if collection is None:
        raise ValueError("需要已打开的本地集合")
    chunks = []
    vector = rag._vector_chunks
    for call, item in zip(calls, searches):
        if item.get("status") not in (None, "ok", "zero_hit"):
            raise ValueError("原检索已降级，无法直接对照")
        query = item.get("query")
        if not query:
            raise ValueError("缺少检索查询")
        frozen = item.get("vector_query")
        if not frozen and not allow_raw:
            raise ValueError("未记录实际向量查询")

        def cached_vector(collection, query, *a, **kw):
            return vector(collection, frozen or query, *a, **kw)

        with patch.object(rag, "get_collection", return_value=collection), \
                patch.object(rag, "_vector_chunks", cached_vector):
            found = rag.retrieve_with_status(query, top_k=item.get("top_k", 10), llm_call=None)
        if found["status"] not in ("ok", "zero_hit"):
            raise ValueError(f"检索异常 {found['status']}")
        task = (call.get("execution") or {}).get("task_id")
        hits = found["chunks"]
        if task:
            hits = [{**c, "subtask_id": task} for c in hits]
        chunks = agent._merge_chunks(chunks, hits) if task else hits
    return chunks


def _draft(state, live, fixed=None):
    """复用实际字符和 token 裁剪。生成回放只允许使用原来送入的片段。"""
    llm = agent._call_llm
    selected = list(fixed) if fixed is not None else None

    def generate(prompt):
        if not live:
            return state.get("draft") or "offline"
        return llm(prompt) if selected == fixed else ""

    with patch.object(agent, "_call_llm", generate), \
            patch.dict(os.environ, MEDEV_ANSWERER_TIMEOUT_RETRY="off"):
        if selected is None:
            return agent.answerer_node(state)
        with patch.object(rag, "context_budget_indices", return_value=selected):
            update = agent.answerer_node(state)
        if selected != fixed:
            raise ValueError("当前 token 限制会改变原送模证据")
        return update


def replay_one(q, result, stage, raw=False, live=False, collection=None):
    """一次只回放指定阶段。保持新检索结果与旧答案分离。"""
    if stage not in ("context", "retrieve", "smoke", "verify") and not (stage == "answer" and live):
        raise ValueError("重新生成需要明确指定 answer --live")
    if not result or result.get("error") or result.get("answer_status") == "error":
        raise ValueError("原记录缺失或执行失败")
    trace = result.get("trace") or {}
    cached = trace.get("replay") or {}
    if (cached.get("has_history") or result.get("section") == "multiturn") and stage != "verify":
        raise ValueError("未保存历史正文，不能重建多轮提示词")
    if any(c.get("pmid") for c in result.get("candidate_citations") or []):
        raise ValueError("不支持含 PubMed 证据的回放")
    chunks = _retrieve(trace, raw, collection) if stage == "retrieve" else result.get("candidate_chunks")
    if not isinstance(chunks, list):
        raise ValueError("缺少候选片段")
    state = agent._initial_state(q["question"], [], "", cached.get("retrieval_query"),
                                 use_pubmed=False, offline=True)
    state.update(chunks=chunks, subtasks=trace.get("subtasks", []), tool_calls=trace.get("tool_calls", []),
                 retries=trace.get("retries", 0), route=trace.get("route", {}))
    if stage in ("context", "retrieve"):
        indices = _draft(state, False)["prompt_chunk_indices"]
        dry = {"candidate_chunks": chunks, "trace": {"prompt_chunk_indices": indices},
               "answer_status": "refused"}
        rec = evaluate_result(q, dry)
        return {"id": q["id"], "prompt_chunk_indices": indices,
                **({"candidate_chunks": chunks} if stage == "retrieve" else {}),
                "local_page_hits": [{k: v for k, v in h.items() if k != "cited"}
                                    for h in rec["local_page_hits"]],
                "local_quote_hits": rec["local_quote_hits"]}

    if stage == "smoke":
        state["draft"] = result["draft"]
        state.update(_draft(state, False))
    else:
        indices = prompt_indices(result)
        if indices is None or (chunks and not indices):
            raise ValueError("缺少有效的原送模下标")
        if stage == "verify":
            drafts = cached.get("drafts")
            if not drafts or drafts[-1]["indices"] != indices:
                raise ValueError("缺少与原送模片段对应的原始草稿，不能用最终答案代替")
            state.update(prompt_chunk_indices=indices, draft=drafts[-1]["draft"])
        else:
            state.update(_draft(state, True, indices))
    # 仅检查一次，不跟随重答或重检。保留 retry，不能把未决草稿算作拒答。
    with patch.object(agent, "_call_llm", return_value=""):
        state.update(agent.verifier_node(state))
    if state.get("retry"):
        return {"id": q["id"], "status": "retry", "target": state["retry_target"],
                "verify_failures": state["verify_failures"], "draft": state["draft"]}
    response = agent._to_response(state)
    if not state["tool_calls"] and trace.get("tools"):
        response["trace"]["tools"] = trace["tools"]
    response["trace"]["replay"] = {**cached, "drafts": [
        {"draft": state["draft"], "indices": state["prompt_chunk_indices"]}]}
    return evaluate_result(q, response)


def _read_records(path, questions):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        rows = (json.loads(line) for line in text.splitlines() if line.strip())
    else:
        payload = json.loads(text)
        rows = payload["records"] if isinstance(payload, dict) else payload
    return align_records(rows, questions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="smoke",
                        choices=["smoke", "context", "verify", "retrieve", "answer"])
    parser.add_argument("--records", type=Path, help="既有 JSON 或 JSONL 记录")
    parser.add_argument("--questions", type=Path, help="与记录匹配的完整题库")
    parser.add_argument("--id", action="append", help="只回放指定题，可多次使用")
    parser.add_argument("--output", type=Path, help="本地诊断 JSON，拒绝覆盖已有文件")
    parser.add_argument("--store", type=Path, help="检索回放用的本地 Chroma 副本")
    parser.add_argument("--raw-query", action="store_true", help="旧检索记录允许用原查询近似重放")
    parser.add_argument("--live", action="store_true", help="仅 answer 可启用真实模型")
    args = parser.parse_args(argv)
    stage = args.stage
    if args.live != (stage == "answer"):
        parser.error("仅 answer --live 可重新调用模型")
    if bool(args.records) != bool(args.questions) or (stage == "smoke" and args.records):
        parser.error("冒烟使用内置题，历史记录需要同时传 --records 和 --questions")
    if not args.records and stage not in ("smoke", "answer"):
        parser.error("该阶段需要 --records 和 --questions")
    if args.output and args.output.exists():
        parser.error("输出已存在，请换一个文件名")
    if args.raw_query and stage != "retrieve":
        parser.error("--raw-query 仅供检索近似回放")
    questions = scoring.load_questions(args.questions or SMOKE)
    records = _read_records(args.records, questions) if args.records else align_records(questions, questions)
    if args.id:
        questions = [q for q in questions if q["id"] in args.id]
        if len(questions) != len(set(args.id)):
            parser.error("存在未知题号")
    if not questions:
        parser.error("没有可回放的问题")
    collection = None
    if stage == "retrieve":
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ANONYMIZED_TELEMETRY="False")
        if not args.store or not (args.store / "chroma.sqlite3").is_file() or not Path(rag.EMBED_MODEL).is_dir():
            parser.error("请指定现有本地 --store 和 EMBED_MODEL")
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(path=str(args.store), settings=Settings(anonymized_telemetry=False))
        collection = client.get_collection(rag.COLLECTION, embedding_function=rag.get_embedding_function())
        if not collection.count():
            parser.error("本地索引为空")
    if args.live and not agent.get_api_key():
        parser.error("真实生成未配置模型密钥")

    rows, failed, original = [], [], []
    for q in questions:
        qid = q["id"]
        result = records.get(qid)
        if not args.records and stage == "answer":
            result = {"candidate_chunks": q["candidate_chunks"],
                      "trace": {"prompt_chunk_indices": list(range(len(q["candidate_chunks"])))}}
        try:
            row = replay_one(q, result, stage, args.raw_query, args.live, collection)
            if stage in ("context", "retrieve"):
                original.append(evaluate_result(q, result))
        except (ValueError, rag.RetrievalError) as exc:
            row = {"id": qid, "status": "unavailable", "reason": str(exc)}
        rows.append(row)
        if not args.records and row.get("status") == "verified":
            visible = [q["candidate_chunks"][i] for i in row["trace"]["prompt_chunk_indices"]]
            row["smoke_issues"] = verify_draft(row["answer"], visible)
        if row.get("status") in ("error", "retry", "unavailable") or row.get("smoke_issues") or (
                not args.records and (row["score"]["fully_correct"] is not True or
                                     any(h["in_prompt"] is False for h in row["local_quote_hits"]))):
            failed.append(qid)
            print(qid, row.get("reason") or row.get("smoke_issues") or row.get("verify_failures") or "未通过")
    summary = {"stage": stage, "total": len(rows), "failed": failed, "live": args.live,
               "raw_query_allowed": args.raw_query}
    if stage in ("context", "retrieve"):
        summary["original_evidence"] = evidence_summary(original)
        summary["evidence"] = evidence_summary([r for r in rows if "local_quote_hits" in r])
    else:
        # 未决草稿、缺记录无可评分终态，计入分母，明细仍保留 retry / unavailable。
        scores = [r.get("score") or scoring.score_record(q, {"error": r["status"]})
                  for q, r in zip(questions, rows)]
        summary["metrics"] = scoring.summarize_scores(scores, questions)
        if args.records:
            summary["fully_correct"] = summary["metrics"]["fully_correct_count"]
        else:
            summary["smoke_passed"] = len(rows) - len(failed)
    print(json.dumps(summary, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as f:
            json.dump({"summary": summary, "records": rows}, f, ensure_ascii=False, indent=2)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
