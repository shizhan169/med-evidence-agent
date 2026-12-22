"""S1 重排诊断框架单测：候选池、归因、救回/误伤汇总、loud 阻塞。

这里全部是 fake 候选，只测诊断逻辑本身（mock/框架验证），
不计实测排名；真实候选与真实模型的结果在诊断输出 JSON 里另行报告。
"""
import pytest

from eval.rerank_diagnostic import (
    DiagnosticBlocked,
    attribute_anchor,
    build_pool,
    inject_anchor_candidates,
    interleave_per_paper,
    load_dev_text_questions,
    load_reranker,
    rerank_scores,
    require_store_ok,
    run_experiments,
    summarize_comparisons,
    vector_query_for,
)

ANCHOR = {"file": "a.pdf", "pages": [1]}


def _c(cid, source="x.pdf", page=9, text=None):
    return {"id": cid, "source": source, "page": page,
            "text": text or f"text of {cid} " * 10}


def _pool_with_anchor_at(rank, n=15):
    """RRF 顺序候选池：锚点片段排在 rank（1 起），其余是无关片段。"""
    pool = [_c(f"c{i}") for i in range(1, n + 1)]
    pool[rank - 1] = _c("anchor", source="a.pdf", page=1)
    for i, c in enumerate(pool):
        c.update({"vector_rank": i + 1, "bm25_rank": None,
                  "rrf_rank": i + 1, "rrf_score": 1.0 / (60 + i + 1)})
    return pool


def test_load_dev_text_questions_is_q01_to_q23_with_secondary_anchors():
    qs = load_dev_text_questions()
    assert [q["id"] for q in qs] == [f"Q{i:02d}" for i in range(1, 24)]
    by_id = {q["id"]: q for q in qs}
    # 跨篇题两个锚点来源都要在（主 + 次），单篇题一个
    assert [a["file"] for a in by_id["Q18"]["anchors"]] == [
        "2018-fortin-harmonization-cortical-thickness.pdf",
        "2020-pomponio-harmonization-mri-datasets.pdf"]
    assert by_id["Q18"]["anchors"][1]["pages"] == [2, 3]
    assert [a["file"] for a in by_id["Q19"]["anchors"]] == [
        "2022-kia-closing-lifecycle-normative-modeling.pdf",
        "2026-ho-unified-multi-cohort-harmonisation.pdf"]
    assert len(by_id["Q01"]["anchors"]) == 1


def test_vector_query_cache_mode_fails_loudly_without_cached_translation():
    q = {"id": "Q01", "question_zh": "中文原题？"}
    assert vector_query_for(q, "zh") == "中文原题？"
    with pytest.raises(DiagnosticBlocked):
        vector_query_for(q, "cache")


def test_build_pool_records_both_ranks_and_dedups():
    v = [_c("a"), _c("b"), _c("c")]
    b = [_c("b"), _c("d")]
    pool = build_pool(v, b, fused_size=15)
    assert [c["id"] for c in pool] == ["b", "a", "d", "c"] or \
        {c["id"] for c in pool} == {"a", "b", "c", "d"}
    by_id = {c["id"]: c for c in pool}
    assert by_id["b"]["vector_rank"] == 2 and by_id["b"]["bm25_rank"] == 1
    assert by_id["a"]["bm25_rank"] is None
    assert by_id["b"]["rrf_rank"] == 1  # 两路都靠前，RRF 分最高
    assert by_id["b"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)


def test_interleave_per_paper_round_robin_and_dedup():
    p1 = [_c("a1"), _c("a2"), _c("shared")]
    p2 = [_c("b1"), _c("shared"), _c("b2")]
    out = interleave_per_paper([p1, p2])
    assert [c["id"] for c in out] == ["a1", "b1", "a2", "shared", "b2"]


def test_run_experiments_only_varies_ordering_and_keep():
    pool = _pool_with_anchor_at(8)
    scores = {c["id"]: (10.0 if c["id"] == "anchor" else 0.0) for c in pool}
    exps = run_experiments(pool, scores)
    assert "anchor" not in exps["E01"]["final_ids"]   # RRF 第 8，保留 5 进不去
    assert "anchor" in exps["E02"]["final_ids"]       # 保留 10 进得去
    assert exps["E03"]["final_ids"][0] == "anchor"    # 重排救回并排第一
    assert "anchor" in exps["E04"]["final_ids"]
    # 四组用的是同一候选池
    assert {tuple(sorted(e["ordered_ids"])) for e in exps.values()} == \
        {tuple(sorted(c["id"] for c in pool))}
    # 无真实 LLM：正文引用标未验，不伪造
    assert all("未验" in e["body_citations"] for e in exps.values())


def test_run_experiments_without_reranker_blocks_e03_e04_not_fakes():
    pool = _pool_with_anchor_at(1)
    exps = run_experiments(pool, None)
    assert exps["E01"]["status"] == "ok"
    assert exps["E03"]["status"] == "blocked_reranker_unavailable"
    assert exps["E04"]["final_ids"] == []


def test_attribution_all_loss_positions():
    pool = _pool_with_anchor_at(8)
    scores = {c["id"]: (0.0 if c["id"] == "anchor" else 1.0) for c in pool}
    exps = run_experiments(pool, scores)
    raw_v, raw_b = pool[:15], []
    # RRF 保留 5：锚点在池里第 8 -> 融合截掉
    a = attribute_anchor(ANCHOR, raw_v, raw_b, pool, exps["E01"])
    assert a["state"] == "融合截掉" and a["best_ordered_rank"] == 8
    # 重排保留 5：锚点被重排压到最后 -> 重排挤掉
    a = attribute_anchor(ANCHOR, raw_v, raw_b, pool, exps["E03"])
    assert a["state"] == "重排挤掉"
    # 保留 10 且在最终片段；给了正文引用但没引它 -> 回答漏用
    a = attribute_anchor(ANCHOR, raw_v, raw_b, pool, exps["E02"])
    assert a["state"] == "在最终片段" and "未验" in a["body_citation"]
    a = attribute_anchor(ANCHOR, raw_v, raw_b, pool, exps["E02"],
                         answer_citation_ids={"c1"})
    assert a["state"] == "回答漏用"
    # 两路前 15 都没有 -> 未召回
    pool_no = _pool_with_anchor_at(8)
    pool_no[7] = _c("other")
    exps_no = run_experiments(pool_no, {c["id"]: 0.0 for c in pool_no})
    a = attribute_anchor(ANCHOR, pool_no, [], pool_no, exps_no["E02"])
    assert a["state"] == "未召回"
    # 进了某一路前 15、没进融合池 -> 融合截掉
    a = attribute_anchor(ANCHOR, [_c("anchor", source="a.pdf", page=1)],
                         [], pool_no, exps_no["E02"])
    assert a["state"] == "融合截掉" and "没进融合" in a["reason"]


def test_attribution_budget_truncation():
    # 锚点排第 2，但第一条片段就吃掉全部 12000 字预算
    pool = [_c("big", text="x" * 12000),
            _c("anchor", source="a.pdf", page=1, text="y" * 500)]
    for i, c in enumerate(pool):
        c.update({"vector_rank": i + 1, "bm25_rank": None, "rrf_rank": i + 1})
    exps = run_experiments(pool, {c["id"]: 0.0 for c in pool})
    assert exps["E02"]["kept_ids"] == ["big", "anchor"]
    assert exps["E02"]["final_ids"] == ["big"]
    a = attribute_anchor(ANCHOR, pool, [], pool, exps["E02"])
    assert a["state"] == "预算截掉"


def _fake_question(qid, states):
    """states: {exp: 在最终片段与否}，单锚点。"""
    return {"id": qid,
            "experiments": {e: {"status": "ok"} for e in states},
            "attribution": {e: [{"state": "在最终片段" if ok else "未召回"}]
                            for e, ok in states.items()}}


def test_summarize_rescued_harmed_unchanged_net():
    per_q = [
        # Q01: 重排救回（E01 无 -> E03 有），保留 10 也救回
        _fake_question("Q01", {"E01": False, "E02": True,
                               "E03": True, "E04": True}),
        # Q05: 重排误伤（E01 有 -> E03 无），E04 仍无
        _fake_question("Q05", {"E01": True, "E02": True,
                               "E03": False, "E04": False}),
        # Q11: 全程不变
        _fake_question("Q11", {"E01": True, "E02": True,
                               "E03": True, "E04": True}),
    ]
    s = summarize_comparisons(per_q)
    e03 = s["E03_vs_E01"]["anchor_level"]
    assert (e03["rescued"], e03["harmed"], e03["unchanged"], e03["net"]) == \
        (1, 1, 1, 0)
    assert e03["rescued_ids"] == ["Q01#0"] and e03["harmed_ids"] == ["Q05#0"]
    e04 = s["E04_vs_E02"]["question_level_all_anchors"]
    assert (e04["rescued"], e04["harmed"], e04["net"]) == (0, 1, -1)
    assert s["E02_vs_E01"]["anchor_level"]["rescued"] == 1


def test_manual_injection_is_separate_from_measured_pool():
    pool = [_c("c1")]
    all_chunks = [_c("c1"), _c("anchor", source="a.pdf", page=1),
                  _c("other", source="a.pdf", page=2)]
    new_pool, added = inject_anchor_candidates(pool, all_chunks, [ANCHOR])
    assert added == ["anchor"]           # 只补锚点页，不补同文件其他页
    assert [c["id"] for c in pool] == ["c1"]  # 原实测池不动
    assert len(new_pool) == 2


def test_store_mismatch_and_missing_reranker_fail_loudly(tmp_path):
    with pytest.raises(DiagnosticBlocked):
        require_store_ok({"ok": False, "path": "/tmp/x", "expected_count": 5085,
                          "store_count": 0, "collections": [], "error": None})
    with pytest.raises(DiagnosticBlocked):
        load_reranker(tmp_path / "no-such-model")


def test_load_reranker_sets_max_length_512_q04_regression(tmp_path, monkeypatch):
    """Q04 回归（2026-12-22 实测）：CrossEncoder 不设 max_length 时
    sentence-transformers 不截断，长片段 token 数超模型上限 512 会在
    位置编码处 IndexError。load_reranker 必须显式传 max_length=512，
    让 tokenizer 截断而不是打分崩掉。"""
    import sys
    import types

    for name in ("config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        (tmp_path / name).write_bytes(b"x")
    captured = {}

    class FakeCrossEncoder:
        def __init__(self, path, **kwargs):
            captured["path"] = path
            captured["kwargs"] = kwargs

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    load_reranker(tmp_path)
    assert captured["kwargs"] == {"max_length": 512}


def test_rerank_scores_long_and_empty_text_and_empty_pool():
    """长文本如实记录 token 数与截断标记；空文本不崩；空池不喂模型。"""
    class FakeTokenizer:
        def __call__(self, query, text):
            return {"input_ids": [0] * (len(query.split()) + len(text.split()) + 2)}

    class FakeReranker:
        tokenizer = FakeTokenizer()
        max_length = 512

        def predict(self, pairs):
            assert pairs  # 空池应在调用前返回，不进 predict
            return [float(len(t)) for _, t in pairs]

    chunks = [_c("long", text="word " * 600), _c("empty", text="")]
    recs = rerank_scores(FakeReranker(), "query words", chunks)
    assert recs[0]["input_tokens"] > 512
    assert recs[0]["truncated_by_model"] is True
    assert recs[1]["truncated_by_model"] is False
    assert rerank_scores(FakeReranker(), "q", []) == []
