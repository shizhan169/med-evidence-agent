"""S3 跨篇上下文预算 + answerer 超时降级 + 内容拒答状态（离线 mock）。

背景：2026-12-23 S3 14 题诊断子集，Planner 跨篇 Q33/Q35 三个子任务
各检索一份（RRF keep10+邻接，单份 ≤12000 字符）合并后 44 片段/
约 2.9 万字符，Prompt 约 3.1 万字符，answerer 两次 120 秒超时；
R06 正文拒答带解释和引用，状态误判 verified。本文件锁住三处修复。
不调真实 LLM、不联网。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.agent as agent
from app.rag import apply_context_budget


def _chunk(i, subtask, n=700, adjacent=False):
    c = {"text": f"chunk{subtask}-{i} " + "x" * n,
         "source": f"202{i}-{subtask}-paper.pdf", "page": i,
         "subtask_id": subtask}
    if adjacent:
        c["adjacent"] = True
    return c


def _planner_chunks():
    """3 个子任务 × (10 主片段 + 5 邻接)，模拟合并后的证据列表。"""
    chunks = []
    for st in ("S1", "S2", "S3"):
        chunks += [_chunk(i, st) for i in range(10)]
        chunks += [_chunk(100 + i, st, adjacent=True) for i in range(5)]
    return chunks


# ---------- 上下文预算 ----------

def test_budget_under_limit_unchanged():
    chunks = [_chunk(i, "S1", n=100) for i in range(5)]
    assert apply_context_budget(chunks, max_chars=12000) == chunks


def test_budget_disabled_when_nonpositive():
    chunks = _planner_chunks()
    assert apply_context_budget(chunks, max_chars=0) == chunks


def test_budget_caps_planner_merge_and_keeps_anchors():
    chunks = _planner_chunks()
    kept = apply_context_budget(chunks, max_chars=12000)
    assert sum(len(c["text"]) for c in kept) <= 12000
    # 每子任务前 2 条主片段（引用锚点）必保，不被别的子任务挤掉
    for st in ("S1", "S2", "S3"):
        texts = [c["text"] for c in kept if c["subtask_id"] == st]
        assert any(t.startswith(f"chunk{st}-0 ") for t in texts)
        assert any(t.startswith(f"chunk{st}-1 ") for t in texts)
    # P1：返回为分配顺序（各子任务锚点轮流在前），尾部裁剪先砍上下文
    first_round = [c["text"][:9] for c in kept[:3]]
    assert first_round == ["chunkS1-0", "chunkS2-0", "chunkS3-0"]


def test_budget_drops_tail_adjacent_before_head_main():
    chunks = _planner_chunks()
    kept = apply_context_budget(chunks, max_chars=12000)
    kept_texts = {c["text"][:12] for c in kept}
    # 尾部邻接（补低排名主片段的）先砍
    assert not any(c.get("adjacent") and c["page"] >= 103 for c in kept)
    assert kept_texts  # 非空


def test_budget_env_rollback(monkeypatch):
    from app.rag import context_budget_chars
    monkeypatch.setenv("MEDEV_CONTEXT_BUDGET_CHARS", "0")
    assert context_budget_chars() == 0
    monkeypatch.setenv("MEDEV_CONTEXT_BUDGET_CHARS", "20000")
    assert context_budget_chars() == 20000
    monkeypatch.delenv("MEDEV_CONTEXT_BUDGET_CHARS")
    assert context_budget_chars() == 12000


# ---------- answerer 超时有界降级 ----------

def _answerer_state(chunks):
    return {"query": "比较三篇论文", "chunks": chunks, "history": [],
            "history_summary": "", "subtasks": [], "retries": 0,
            "pubmed_results": [], "degradations": []}


def test_answerer_timeout_retries_once_with_reduced_context(monkeypatch):
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise TimeoutError("read timed out")
        return "缩减后答出 [来源：2020-S1-paper.pdf p.0]。"

    monkeypatch.setattr(agent, "_call_llm", fake_llm)
    out = agent.answerer_node(_answerer_state(_planner_chunks()))
    assert out["draft"].startswith("缩减后答出")
    assert len(prompts) == 2
    assert len(prompts[1]) < len(prompts[0])  # 第二次上下文更小
    kinds = [d["kind"] for d in out["degradations"]]
    assert "context_budget_trimmed" in kinds
    assert "answerer_timeout_retry" in kinds


def test_answerer_double_timeout_is_error_not_refused(monkeypatch):
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        raise TimeoutError("timed out")

    monkeypatch.setattr(agent, "_call_llm", fake_llm)
    out = agent.answerer_node(_answerer_state(_planner_chunks()))
    assert len(calls) == 2  # 有界：只重试一次，不无限重试
    assert out["draft"].startswith("[待接 LLM]")  # verifier 判 error


def test_answerer_non_timeout_error_no_retry(monkeypatch):
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(agent, "_call_llm", fake_llm)
    out = agent.answerer_node(_answerer_state(_planner_chunks()))
    assert len(calls) == 1
    assert out["draft"].startswith("[待接 LLM]")


def test_answerer_timeout_retry_can_be_disabled(monkeypatch):
    monkeypatch.setenv("MEDEV_ANSWERER_TIMEOUT_RETRY", "off")
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        raise TimeoutError("timed out")

    monkeypatch.setattr(agent, "_call_llm", fake_llm)
    agent.answerer_node(_answerer_state(_planner_chunks()))
    assert len(calls) == 1


# ---------- 内容拒答状态（R06 类） ----------

# S3 子集 R06 原文（正文拒答、旧状态误判 verified）
R06_DRAFT = ("根据现有文献无法回答。现有片段仅提到早期亨廷顿病存在全脑萎缩率"
             "增加，未提供纹状体萎缩率 "
             "[来源：2012-hedman-human-brain-changes-review-56-longitudinal-mri.pdf p.15]。")


def test_content_refusal_r06_fixture():
    assert agent._is_content_refusal(R06_DRAFT)
    assert agent._is_content_refusal("根据现有文献无法回答。")
    assert agent._is_content_refusal(
        "根据现有文献无法回答 [来源：2022-poos-longitudinal-brain-atrophy-ftd.pdf p.7]。")


def test_content_refusal_multi_subtask_all_refused():
    draft = ("S1：根据现有文献无法回答。提供片段未包含疗效证据；片段中结果"
             "仅报告交互作用 [来源：2024-verdi-paper.pdf p.9]。\n\n"
             "S2：根据现有文献无法回答。提供片段未包含安全性证据；片段中"
             "相关参考文献仅提及异质性 [来源：2024-verdi-paper.pdf p.14]。")
    assert agent._is_content_refusal(draft)


def test_partial_refusal_with_substance_not_refused():
    # 对照组：一段拒答、一段实质回答（B1 Q18/Q26 型），不能误判 refused
    draft = ("- Fortin 2018：使用 ComBat 算法对多中心皮层厚度测量进行 "
             "harmonization [来源：2018-fortin-paper.pdf p.15]\n"
             "- Pomponio 2020：根据现有文献无法回答其具体方法；片段仅提到 "
             "ComBat 是可用方法之一 [来源：2020-pomponio-paper.pdf p.3]")
    assert not agent._is_content_refusal(draft)
    assert not agent._is_content_refusal(
        "患者组为408人 [来源：2025-fraza-paper.pdf p.3]。参考模型人数"
        "根据现有文献无法回答；片段仅说明样本包含53名对照 "
        "[来源：2025-fraza-paper.pdf p.3]。")


def test_normal_verified_answer_not_refused():
    assert not agent._is_content_refusal(
        "UKB 基线年龄 47–80 岁，样本量 N 为 2,752–2,832 "
        "[来源：2023-dibiase-paper.pdf p.2]。")
    assert not agent._is_content_refusal("")


def test_verifier_r06_status_refused():
    state = {"query": "亨廷顿病患者的纹状体萎缩率是多少？",
             "chunks": [{"text": "x", "source":
                         "2012-hedman-human-brain-changes-review-56-longitudinal-mri.pdf",
                         "page": 15}],
             "draft": R06_DRAFT, "subtasks": [], "pubmed_results": [],
             "history": [], "history_summary": "", "retries": 0}
    out = agent.verifier_node(state)
    assert out["answer_status"] == "refused"
    # P2 契约：纯拒答不附引用（执行书 P2 引用渲染），解释句不进正文
    assert out["final"] == agent.REFUSAL
    assert "[来源" not in out["final"]
