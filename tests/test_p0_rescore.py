"""P0 独立评分入口：按题号对齐、旧口径兼容、隔离检查。"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import rescore  # noqa: E402

LEGACY_SHA256 = "daa05547d47a59141e3f8d725b09927d6cb6f4db57daa35128b010348addd21c"


def test_legacy_scorer_readonly_hash():
    data = (ROOT / "eval" / "legacy_scoring.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == LEGACY_SHA256


def _question(qid="V1", text="虚拟队列多少人？"):
    return {"id": qid, "question": text, "primary_type": "single",
            "answerable": True,
            "required_facts": [{"id": qid + "-F1", "text": "队列 10 人",
                                "units": "人", "tolerance": "exact",
                                "evidence_groups": [[{
                                    "source": "2099-virt.pdf", "page": 1,
                                    "quote": "10"}]]}],
            "allowed_routes": ["retriever"], "required_tools": [],
            "forbidden_tools": [], "source_papers": ["2099-virt.pdf"]}


def _record(qid="V1", text="虚拟队列多少人？"):
    return {"id": qid, "question": text,
            "result": {"answer": "队列 10 人 [来源：2099-virt.pdf p.1]。",
                       "answer_status": "verified", "verified": True,
                       "trace": {"route": {"task_type": "simple"},
                                 "tool_calls": []}}}


def test_align_by_id_not_line_order():
    qs = [_question("V1"), _question("V2", "另一题？")]
    recs = [_record("V2", "另一题？"), _record("V1")]  # 顺序调换
    out = rescore.rescore(qs, recs)
    assert [c["id"] for c in out["cases"]] == ["V1", "V2"]
    assert out["alignment"]["errors"] == []
    assert out["legacy_summary"]["facts"] == "2/2"


def test_missing_duplicate_mismatch_reported():
    qs = [_question("V1"), _question("V2", "另一题？")]
    recs = [_record("V1"), _record("V1"), _record("V9", "野题？")]
    out = rescore.rescore(qs, recs)
    kinds = {e["kind"] for e in out["alignment"]["errors"]}
    assert "duplicate_record" in kinds
    assert "missing_record" in kinds
    assert "unknown_record" in kinds
    # 缺记录题记 error 进分母
    v2 = [c for c in out["cases"] if c["id"] == "V2"][0]
    assert v2["legacy"]["status"] == "error"


def test_question_text_mismatch_flagged():
    out = rescore.rescore([_question()], [_record(text="被改过的题干？")])
    assert any(e["kind"] == "question_mismatch"
               for e in out["alignment"]["errors"])


def test_no_terminal_status_listed():
    rec = _record()
    rec["result"] = {"answer": "队列 10 人。", "trace": {}}
    out = rescore.rescore([_question()], [rec])
    assert out["cases"][0]["legacy"]["status"] == "error"
    assert any(e["kind"] == "missing_terminal_status"
               for e in out["alignment"]["errors"])


def test_runtime_code_does_not_read_eval_datasets():
    """隔离：运行侧 app/ 不得引用题库/金标准/评分器。"""
    banned = ["dev_v3", "required_facts", "legacy_scoring", "scoring_v2",
              "evidence_groups", "eval/datasets", "frozen"]
    hits = []
    for path in (ROOT / "app").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for word in banned:
            if word in text:
                hits.append(f"{path.name}:{word}")
    assert hits == [], hits


def test_scoring_code_has_no_question_special_cases():
    """新评分器不得按题号/特定文件名设特例。"""
    text = (ROOT / "eval" / "scoring_v2.py").read_text(encoding="utf-8")
    for word in ["Q01", "Q22", "Q33", "bethlehem", "segal", "marquand"]:
        assert word.lower() not in text.lower()
