"""评测自动化（S1 基线报告）：跑评测、与上一轮对比、按新指标判基线。

旧 12/15 停表规则已移除。S1 基线门槛（可配置阈值）：
- error = 0（缺模型/空库/依赖故障不能混进基线）
- 编造 = 0、禁用工具实际执行违规 = 0
- 无状态/fully_correct 退步
needs_review 题数如实报告，不冒充通过也不单独判失败（内容待人工复核）。

用法：
    python eval/run_eval_auto.py [--questions dev.jsonl] [--allow-network]
    python eval/run_eval_auto.py --recalculate eval/results.json
默认离线：不调 PubMed/VLM，除非显式授权参数。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "eval") in sys.path:
    sys.path.remove(str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

from eval import run_eval  # noqa: E402
from eval.scoring import recalculate_results  # noqa: E402

RESULTS_JSON = ROOT / "eval" / "results.json"
RESULTS_PREV_JSON = ROOT / "eval" / "results_prev.json"
COMPARE_MD = ROOT / "eval" / "results_compare.md"

DEFAULT_THRESHOLDS = {
    "max_errors": 0,
    "max_fabrications": 0,
    "max_forbidden_tool_violations": 0,
}

_STATUS_ORDER = {"error": 0, "refused": 1, "partial": 2, "verified": 3}


def _status(record):
    score = record.get("score") or {}
    if score.get("status"):
        return score["status"]
    if record.get("error"):
        return "error"
    if record.get("answer_status"):
        return record["answer_status"]
    return "refused" if record.get("refused") else "verified"


def _question_change(prev: dict, new: dict):
    qid = new["id"]
    prev_status, new_status = _status(prev), _status(new)
    prev_score, new_score = prev.get("score") or {}, new.get("score") or {}
    if new_status == "error" and prev_status != "error":
        return "regression", f"{qid}：上轮 {prev_status}，这轮 error"
    if prev_score.get("status_conflict") or new_score.get("status_conflict"):
        return None, ""
    # 优先使用本次评分的拒答判定，兼容没有 score 的旧记录。
    if new.get("type") == "应拒答" or new.get("answerable") is False:
        if (prev_score.get("refusal_correct", prev_status == "refused")
                and new_score.get("fabrication", new_status in ("verified", "partial"))):
            return "regression", f"{qid}：上轮正确拒答，这轮回答了（编造）"
        if (prev_score.get("fabrication", prev_status in ("verified", "partial"))
                and new_score.get("refusal_correct", new_status == "refused")):
            return "improvement", f"{qid}：上轮编造，这轮正确拒答"
        return None, ""
    if prev_status != new_status:
        if prev_status in ("verified", "partial") and new_status == "refused":
            return "regression", f"{qid}：上轮答出，这轮拒答"
        if prev_status == "refused" and new_status in ("verified", "partial"):
            return "improvement", f"{qid}：上轮拒答，这轮答出"
        if _STATUS_ORDER.get(new_status, 0) < _STATUS_ORDER.get(prev_status, 0):
            return "regression", f"{qid}：状态 {prev_status} → {new_status}"
        return "improvement", f"{qid}：状态 {prev_status} → {new_status}"
    # 同状态下看新维度；旧记录缺字段时跳过，不误报
    for key, label in (("fully_correct", "整题通过"),
                       ("citation_pair_recall", "正文引用配对召回"),
                       ("fact_coverage", "必答事实覆盖")):
        pv, nv = prev_score.get(key), new_score.get(key)
        if pv is not None and nv is not None and pv != nv:
            if nv < pv:
                return "regression", f"{qid}：{label} {pv} → {nv}"
            return "improvement", f"{qid}：{label} {pv} → {nv}"
    if prev.get("citation_hit") and not new.get("citation_hit") \
            and prev_status == new_status == "verified":
        # 仅当新旧都有 citation_hit 字段时才用旧口径兜底
        if "citation_hit" in prev and "citation_hit" in new:
            return "regression", f"{qid}：引用命中变未命中"
    if not prev.get("citation_hit") and new.get("citation_hit") \
            and "citation_hit" in prev and "citation_hit" in new:
        return "improvement", f"{qid}：引用未命中变命中"
    prev_route, new_route = prev.get("route_correct"), new.get("route_correct")
    if prev_route is True and new_route is False:
        return "regression", f"{qid}：路由对变错"
    if prev_route is False and new_route is True:
        return "improvement", f"{qid}：路由错变对"
    status_cn = {"full": "完全命中", "partial": "不完全命中", "miss": "未命中", "none": "无标注"}
    prev_cs, new_cs = prev.get("citation_status"), new.get("citation_status")
    if prev_cs and new_cs and prev_cs != new_cs:
        order = {"full": 2, "partial": 1, "miss": 0}
        if order.get(new_cs, 0) < order.get(prev_cs, 0):
            return "regression", f"{qid}：引用从{status_cn[prev_cs]}变{status_cn[new_cs]}"
        return "improvement", f"{qid}：引用从{status_cn[prev_cs]}变{status_cn[new_cs]}"
    comp_cn = {"complete": "完全完成", "partial": "部分完成", "incomplete": "未完成"}
    prev_comp, new_comp = prev.get("task_completion"), new.get("task_completion")
    if prev_comp and new_comp and prev_comp != new_comp:
        order = {"complete": 2, "partial": 1, "incomplete": 0}
        if order[new_comp] < order[prev_comp]:
            return "regression", f"{qid}：复杂任务完成度从{comp_cn[prev_comp]}变{comp_cn[new_comp]}"
        return "improvement", f"{qid}：复杂任务完成度从{comp_cn[prev_comp]}变{comp_cn[new_comp]}"
    return None, ""


def compare_records(prev_records: list, new_records: list) -> dict:
    prev_by_id = {r["id"]: r for r in prev_records}
    regressions, improvements = [], []
    for new in new_records:
        prev = prev_by_id.get(new["id"])
        if prev is None:
            improvements.append({
                "id": new["id"], "section": new.get("section", ""),
                "description": f"{new['id']}：新题（上轮没有）",
            })
            continue
        kind, desc = _question_change(prev, new)
        entry = {"id": new["id"], "section": new.get("section", ""), "description": desc}
        if kind == "regression":
            regressions.append(entry)
        elif kind == "improvement":
            improvements.append(entry)
    return {"regressions": regressions, "improvements": improvements}


def _metrics_of(summary: dict) -> dict:
    if not isinstance(summary, dict):
        return {}
    return summary.get("metrics") or summary


def baseline_verdict(new_summary: dict, regressions: list, thresholds: dict = None):
    """S1 基线判定（替代旧停表规则）。返回 (passed, reasons)。
    summary 可以是完整 summary（含 metrics）或 metrics 本身；
    缺新指标时明确报缺失，不用旧口径冒充。"""
    metrics = _metrics_of(new_summary)
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons = []
    counts = metrics.get("status_counts")
    if not counts or "total" not in metrics:
        return False, ["缺少 S1 新指标（metrics.status_counts/total），"
                       "请用新评测器重跑或离线重算后再判基线"]
    if sum(counts.values()) != metrics["total"]:
        reasons.append(
            f"状态计数 {counts} 与总题数 {metrics['total']} 不一致（分母不完整）")
    errors = counts.get("error", 0)
    if errors > limits["max_errors"]:
        reasons.append(f"error {errors} 题，超过基线门槛 {limits['max_errors']}")
    fabrications = metrics.get("fabrication_count", 0)
    if metrics.get("status_conflicts"):
        reasons.append("回答正文与终态冲突，需先复核")
    if fabrications > limits["max_fabrications"]:
        reasons.append(f"编造 {fabrications} 次，超过基线门槛 {limits['max_fabrications']}")
    violations = metrics.get("forbidden_tool_violations", 0)
    if violations > limits["max_forbidden_tool_violations"]:
        reasons.append(
            f"禁用工具实际执行违规 {violations} 次，"
            f"超过基线门槛 {limits['max_forbidden_tool_violations']}")
    if regressions:
        reasons.append("新增退步：\n" + "\n".join(
            f"  - {r['description']}" for r in regressions))
    return (not reasons), reasons


# 旧名兼容：语义已是 S1 基线判定，不再是 12/15 停表
stop_rule_verdict = baseline_verdict


def _summary_line(summary: dict) -> str:
    metrics = _metrics_of(summary)
    counts = metrics.get("status_counts") or {}
    if counts:
        base = (
            f"总 {metrics.get('total')} 题：verified {counts.get('verified', 0)} / "
            f"partial {counts.get('partial', 0)} / refused {counts.get('refused', 0)} / "
            f"error {counts.get('error', 0)}；"
            f"正文引用配对召回 {metrics.get('citation_pair_recall')}；"
            f"拒答正确 {metrics.get('should_refuse_correct')}/"
            f"{metrics.get('should_refuse_total')}；编造 {metrics.get('fabrication_count')} 次；"
            f"needs_review {metrics.get('needs_review_count')} 题；"
            f"store_count {metrics.get('store_count')}"
        )
    else:
        orig, fig = summary.get("original", {}), summary.get("figure", {})
        base = (
            f"原 20 题：可回答已答 {orig.get('answerable_answered')}/{orig.get('answerable_total')}，"
            f"引用准确率 {orig.get('citation_accuracy', 0):.1%}，"
            f"应拒答 {orig.get('should_refuse_correct')}/{orig.get('should_refuse_total')}，"
            f"编造 {orig.get('fabrication_count')} 次；"
            f"图表 {fig.get('total')} 题：可回答已答 {fig.get('answerable_answered')}/"
            f"{fig.get('answerable_total')}"
        )
    router = summary.get("router") or {}
    planning = summary.get("planning") or {}
    vlm = summary.get("vlm") or {}
    mt = summary.get("multiturn") or {}
    extra = []
    if router:
        extra.append(f"路由 {router.get('correct')}/{router.get('total')}，"
                     f"准确率 {router.get('accuracy', 0):.1%}")
    if planning:
        extra.append(f"planning 完全完成 {planning.get('complete')}/{planning.get('total')}")
    if vlm:
        extra.append(f"VLM 引用准确率 {vlm.get('citation_accuracy', 0):.1%}，"
                     f"vision 路由 {vlm.get('vision_routed')}/{vlm.get('total')}")
    if mt:
        extra.append(f"多轮 {mt.get('total_turns')} 轮")
    if extra:
        base += "；" + "；".join(extra)
    return base


def build_compare_markdown(prev_summary: dict, new_summary: dict, comparison: dict,
                           passed: bool, reasons: list) -> str:
    lines = [
        "# 评测对比（上一轮 vs 本轮，S1 基线口径）",
        "",
        f"## 结论：{'通过' if passed else '不通过'}",
        "",
    ]
    if passed:
        lines.append("S1 基线门槛：error=0、编造=0、禁用工具违规=0、无新增退步。"
                     "needs_review 题数见汇总，内容待人工复核。")
    else:
        lines.append("S1 基线不通过，原因：")
        lines += [f"- {r}" for r in reasons]
    lines += [
        "",
        "## 汇总对比",
        "",
        f"- 上一轮：{_summary_line(prev_summary)}",
        f"- 本轮：{_summary_line(new_summary)}",
        "",
        "## 退步",
        "",
    ]
    lines += [f"- {r['description']}" for r in comparison["regressions"]] or ["- 无"]
    lines += ["", "## 进步", ""]
    lines += [f"- {r['description']}" for r in comparison["improvements"]] or ["- 无"]
    lines += [
        "",
        "## 说明",
        "",
        "- 引用分只认正文实际引用，候选片段不给分；error 占总分母。",
        "- 内容事实无法确定性判定的题标 needs_review，不冒充通过。",
        "- 完整记录见 eval/results.json；上一轮见 eval/results_prev.json。",
        "",
    ]
    return "\n".join(lines)


def main(questions_file=None, allow_network: bool = False,
         allow_pubmed: bool = False, allow_vlm: bool = False,
         expected_chunk_count=None):
    prev = None
    if RESULTS_JSON.exists():
        prev = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        RESULTS_PREV_JSON.write_text(
            json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"上一轮结果已备份到 {RESULTS_PREV_JSON}")
    else:
        print("没有上一轮结果，只跑本轮 S1 基线、不对比。")
    run_eval.main(questions_file=questions_file, allow_network=allow_network,
                  allow_pubmed=allow_pubmed, allow_vlm=allow_vlm,
                  expected_chunk_count=expected_chunk_count)
    new = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    new_summary = {**new.get("summary", {}), "metrics": new.get("metrics", {})}
    print("\n本轮：" + _summary_line(new_summary))
    if prev is None:
        passed, reasons = baseline_verdict(new_summary, [])
        print("结论：" + ("S1 基线通过" if passed else "S1 基线不通过：" + "；".join(reasons)))
        return 0 if passed else 1
    prev_summary = {**prev.get("summary", {}), "metrics": prev.get("metrics", {})}
    # 用当前规则重算旧答卷，不能沿用旧版本残留的 metrics 与 score。
    questions = run_eval.load_questions(questions_file) if questions_file else None
    prev_recalc = recalculate_results(prev, questions, evaluate=run_eval.evaluate_result)
    prev_records = prev_recalc["records"]
    prev_summary["metrics"] = prev_recalc["metrics"]
    print("上一轮：" + _summary_line(prev_summary))
    comparison = compare_records(prev_records, new["records"])
    passed, reasons = baseline_verdict(new_summary, comparison["regressions"])
    for label, items in (("退步", comparison["regressions"]),
                         ("进步", comparison["improvements"])):
        print(f"\n{label}：")
        print("\n".join(f"  - {r['description']}" for r in items) if items else "  无")
    print("\n结论：" + ("通过（S1 基线）" if passed else "不通过（S1 基线）"))
    for r in reasons:
        print(f"  - {r}")
    COMPARE_MD.write_text(
        build_compare_markdown(prev_summary, new_summary, comparison, passed, reasons),
        encoding="utf-8")
    print(f"对比报告已写入 {COMPARE_MD}")
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedEvidence 评测自动化（S1 基线）")
    parser.add_argument("--questions", default=None)
    parser.add_argument("--allow-network", action="store_true",
                        help="显式授权 PubMed+VLM 出网（默认离线禁止）")
    parser.add_argument("--allow-pubmed", action="store_true")
    parser.add_argument("--allow-vlm", action="store_true")
    parser.add_argument("--expected-chunk-count", type=int, default=None)
    parser.add_argument("--recalculate", default=None,
                        help="离线重算已有结果 JSON（B0/B1），不跑 agent")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    if args.recalculate:
        out = run_eval.recalculate_file(args.recalculate, args.questions,
                                        args.output_json)
        print(json.dumps(out["metrics"], ensure_ascii=False, indent=2))
        sys.exit(0)
    sys.exit(main(questions_file=args.questions, allow_network=args.allow_network,
                  allow_pubmed=args.allow_pubmed, allow_vlm=args.allow_vlm,
                  expected_chunk_count=args.expected_chunk_count))
