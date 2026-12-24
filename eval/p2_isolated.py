"""P2 隔离验证：同一批合成证据上对照 P1 原流程与 P2。

场景（虚拟论文）：草稿含错页引用、无据数字、漏答字段。
P1 原流程（MEDEV_P2=off，自由文本）只查引用存在；P2 结构化逐条
核查 + 局部纠错 + 渲染。记录草稿、逐条核查决定与最终答案。
用法：python -m eval.p2_isolated <out.json>
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CHUNKS = [
    {"source": "2021-alpha-brain.pdf", "page": 3, "chunk_id": "a3",
     "text": "The Alpha cohort included 1,240 participants with a mean "
             "age of 52.4 years."},
    {"source": "2023-beta-brain.pdf", "page": 5, "chunk_id": "b5",
     "text": "The Beta cohort included 860 participants and 1,240 scans."},
]
QUERY = "Alpha 2021 和 Beta 2023 两篇研究的样本量分别是多少？"
# 同一内容错误：Alpha 数值引到 Beta 页（错归属）、Beta 数值写成扫描数
P1_DRAFT = ("Alpha 队列纳入 1240 人 [来源：2023-beta-brain.pdf p.5]。"
            "Beta 队列纳入 1240 人 [来源：2023-beta-brain.pdf p.5]。")
P2_DRAFT = json.dumps({"fields": [
    {"task_id": "", "field": "sample_size",
     "doc_id": "2021-alpha-brain.pdf", "status": "answered",
     "claims": [{"claim_id": "c1", "field": "sample_size",
                 "doc_id": "2021-alpha-brain.pdf", "object": "Alpha cohort",
                 "metric": "participants", "value": 1240, "unit": "人",
                 "text": "Alpha 队列纳入 1240 人。", "evidence_ids": ["E2"],
                 "quote": "included 1,240 participants"}]},
    {"task_id": "", "field": "sample_size",
     "doc_id": "2023-beta-brain.pdf", "status": "answered",
     "claims": [{"claim_id": "c2", "field": "sample_size",
                 "doc_id": "2023-beta-brain.pdf", "object": "Beta cohort",
                 "metric": "participants", "value": 1240, "unit": "人",
                 "text": "Beta 队列纳入 1240 人。", "evidence_ids": ["E2"],
                 "quote": "1,240 scans"}]}],
    "background": [], "refusal": False}, ensure_ascii=False)


def _state(draft):
    return {"query": QUERY, "chunks": list(CHUNKS), "draft": draft,
            "final": "", "answer_status": "", "route": {}, "plan": {},
            "subtasks": [], "tool_calls": [], "figure": {}, "error": "",
            "history": [], "history_summary": "",
            "retrieval_query": QUERY, "retries": 2, "retry": False,
            "verify_failures": [], "retry_target": "",
            "pubmed_results": [], "use_pubmed": False,
            "degradations": [], "gap_ledger": {"entries": {}}}


def main():
    out_path = Path(sys.argv[1])
    import app.agent as agent
    # P1 原流程
    os.environ["MEDEV_P2"] = "off"
    p1 = agent.verifier_node(_state(P1_DRAFT))
    # P2
    os.environ.pop("MEDEV_P2", None)
    p2res = agent.verifier_node(_state(P2_DRAFT))
    result = {
        "scenario": "wrong_attribution+unit_swap_same_evidence",
        "p1_original": {
            "draft": P1_DRAFT, "status": p1.get("answer_status"),
            "final": p1.get("final"),
            "wrong_claim_released": "Beta 队列纳入 1240 人" in
            (p1.get("final") or ""),
        },
        "p2": {
            "draft": P2_DRAFT, "status": p2res.get("answer_status"),
            "final": p2res.get("final"),
            "decisions": (p2res.get("p2_result") or {}).get("decisions"),
            "corrections": (p2res.get("p2_result") or {}).get(
                "corrections"),
            "render_check": (p2res.get("p2_result") or {}).get(
                "render_check"),
            "wrong_claim_released": "Beta 队列纳入 1240 人" in
            (p2res.get("final") or ""),
            "gap_labeled": "部分回答" in (p2res.get("final") or ""),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
