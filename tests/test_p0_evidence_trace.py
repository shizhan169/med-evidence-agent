"""P0 发送边界证据记录：假传输层捕获最终请求并与清单比对。

覆盖短输入、恰好满预算、多一字符、跨段截断、重试后换证据、图像输入、
开关关闭时业务请求不变。全部虚拟数据，不出网。
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import agent, evidence_trace, rag, vision  # noqa: E402


class FakeTransport:
    """假 OpenAI 传输层：捕获 create kwargs，返回固定回答。"""

    captured = []

    def __init__(self, *args, **kwargs):
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        FakeTransport.captured.append(kwargs)

        class Msg:
            content = "虚拟回答 [来源：2099-virt-alpha.pdf p.3]。"

        class Choice:
            message = Msg()

        class Resp:
            choices = [Choice()]
            usage = None
        return Resp()


@pytest.fixture(autouse=True)
def fake_openai(monkeypatch):
    FakeTransport.captured = []
    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeTransport)
    monkeypatch.setattr(agent, "get_api_key", lambda: "test-key-not-real")
    evidence_trace.clear()
    yield
    evidence_trace.clear()


def chunk(text, source="2099-virt-alpha.pdf", page=3, start=0, **kw):
    base = {"text": text, "source": source, "page": page,
            "chunk_start": start, "chunk_id": f"{source}-{page}-{start}-0"}
    base.update(kw)
    return base


def answer_with(chunks, query="虚拟问题？", budget=12000, subtasks=None):
    state = {"query": query, "chunks": chunks, "pubmed_results": [],
             "history": [], "history_summary": [], "retries": 0,
             "subtasks": subtasks or [], "route": {"task_type": "simple"}}
    import os
    old = os.environ.get("MEDEV_CONTEXT_BUDGET_CHARS")
    os.environ["MEDEV_CONTEXT_BUDGET_CHARS"] = str(budget)
    try:
        return agent.answerer_node(state)
    finally:
        if old is None:
            os.environ.pop("MEDEV_CONTEXT_BUDGET_CHARS", None)
        else:
            os.environ["MEDEV_CONTEXT_BUDGET_CHARS"] = old


def last_request():
    records = evidence_trace.get_records()
    assert records, "应有发送边界记录"
    return records[-1]


def test_short_input_manifest_matches_captured_request(monkeypatch):
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    out = answer_with([chunk("虚拟证据甲：队列 456 人。")])
    assert "虚拟回答" in out["draft"]
    sent_prompt = FakeTransport.captured[-1]["messages"][0]["content"]
    req = last_request()
    assert req["actual_chars"] == len(sent_prompt)
    assert req["prompt_sha256"] == hashlib.sha256(
        sent_prompt.encode()).hexdigest()
    assert req["token_method"]
    ev = [e for e in req["evidence"] if e["sent"]]
    assert len(ev) == 1
    s, e = ev[0]["sent_span"]
    assert "虚拟证据甲" in sent_prompt[s:e]  # 左闭右开区间可定位
    assert ev[0]["doc_id"] == "2099-virt-alpha.pdf"
    assert ev[0]["pdf_page"] == 3
    assert ev[0]["evidence_id"]
    assert ev[0]["text_sha256"] == hashlib.sha256(
        "虚拟证据甲：队列 456 人。".encode()).hexdigest()
    assert ev[0]["hit_type"] == "main"


def test_exact_budget_and_one_char_over(monkeypatch):
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    a = chunk("甲" * 100, page=1, start=0)
    b = chunk("乙" * 100, page=2, start=0)
    # P1：预算含引用标签与分隔符，恰好满预算按证据区总成本算
    from app.p1_retrieval import evidence_block_cost
    budget = evidence_block_cost(a) + evidence_block_cost(b)
    answer_with([a, b], budget=budget)  # 恰好满预算：两段都送
    req = last_request()
    assert [e["sent"] for e in req["evidence"]] == [True, True]
    answer_with([a, chunk("乙" * 101, page=2, start=0)], budget=budget)
    req = last_request()  # 多一字符：第二段被裁剪并记原因
    sent = [e for e in req["evidence"] if e["sent"]]
    trimmed = [e for e in req["evidence"] if not e["sent"]]
    assert len(sent) == 1 and len(trimmed) == 1
    assert trimmed[0]["not_sent_reason"]


def test_cross_segment_truncation_recorded_partial(monkeypatch):
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    desc = evidence_trace.chunk_descriptor(
        chunk("虚拟长证据" * 50), block_text="虚拟长证据" * 50 +
        "\n[来源：2099-virt-alpha.pdf p.3]", intended=True)
    prompt = "前缀 " + ("虚拟长证据" * 50)[:120]  # 截断在证据块中间
    with evidence_trace.pending_evidence([desc], budget_chars=120):
        agent._call_llm(prompt)
    req = last_request()
    ev = req["evidence"][0]
    assert ev["sent"] is True and ev["truncated"] is True
    s, e = ev["sent_span"]
    assert prompt[s:e] == ("虚拟长证据" * 50)[:120]


def test_retry_with_changed_evidence_recorded_separately(monkeypatch):
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    calls = {"n": 0}
    real_create = FakeTransport.create

    def flaky(self, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            FakeTransport.captured.append(kwargs)
            raise TimeoutError("timed out")
        return real_create(self, **kwargs)
    monkeypatch.setattr(FakeTransport, "create", flaky)
    big = chunk("甲" * 9000, page=1, start=0)
    small = chunk("乙证据小段", page=2, start=0)
    out = answer_with([big, small], budget=12000)
    assert "虚拟回答" in out["draft"]
    reqs = [r for r in evidence_trace.get_records()
            if r["tool"] == "answerer" or r["route"] == "answerer"]
    assert len(reqs) >= 2
    assert reqs[0]["attempt"] == 1 and reqs[1]["attempt"] == 2
    assert reqs[0]["request_id"] != reqs[1]["request_id"]
    # 重试预算减半后证据集合变化，清单如实反映第二次实际发送
    second_sent = {e["doc_id"] + str(e["pdf_page"])
                   for e in reqs[1]["evidence"] if e["sent"]}
    captured2 = FakeTransport.captured[-1]["messages"][0]["content"]
    for e in reqs[1]["evidence"]:
        if e["sent"]:
            s, en = e["sent_span"]
            assert captured2[s:en]
    assert second_sent


def test_switch_off_business_request_unchanged(monkeypatch):
    chunks = [chunk("虚拟证据甲：队列 456 人。"),
              chunk("虚拟证据乙：对照 280 人。", page=4)]
    monkeypatch.setenv("MEDEV_EVIDENCE_TRACE", "off")
    evidence_trace.clear()
    out_off = answer_with(chunks)
    prompt_off = FakeTransport.captured[-1]["messages"][0]["content"]
    assert evidence_trace.get_records() == []
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    evidence_trace.clear()
    out_on = answer_with(chunks)
    prompt_on = FakeTransport.captured[-1]["messages"][0]["content"]
    assert prompt_off == prompt_on
    assert out_off["draft"] == out_on["draft"]


def test_image_input_recorded_without_base64(monkeypatch):
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    image = b"\x89PNG-virtual-image-bytes"
    seen = {}

    def fake_vlm(image_bytes, prompt):
        seen["image"] = image_bytes
        seen["prompt"] = prompt
        return "图中约 -0.6%/年"
    with evidence_trace.pending_figure(
            figure_no="2", page=8, source="2099-virt-alpha.pdf",
            clip=(0.0, 10.0, 100.0, 200.0), caption="Figure 2. 虚拟图注"):
        reading = vision.call_vlm(image, "颞叶下降多快？",
                                  caption="Figure 2. 虚拟图注",
                                  vlm_call=fake_vlm)
    assert reading
    req = last_request()
    fig = req["figures"][0]
    assert fig["figure_no"] == "2" and fig["pdf_page"] == 8
    assert fig["clip"] == [0.0, 10.0, 100.0, 200.0]
    assert fig["image_sha256"] == hashlib.sha256(image).hexdigest()
    assert fig["transport"] in ("replay", "fake")
    blob = json.dumps(req, ensure_ascii=False)
    assert "base64" not in blob and image.decode("latin1") not in blob


def test_subtask_ranks_and_adjacent_preserved(monkeypatch):
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    chunks = [
        chunk("主命中证据", page=1, subtask_id="S1"),
        chunk("邻接证据", page=1, start=50, subtask_id="S1", adjacent=True),
        chunk("第二子问证据", page=2, subtask_id="S2"),
    ]
    answer_with(chunks, subtasks=[{"task_id": "S1", "query": "子问一"},
                                  {"task_id": "S2", "query": "子问二"}])
    req = last_request()
    by_text = {e["text_sha256"]: e for e in req["evidence"]}
    adj = by_text[hashlib.sha256("邻接证据".encode()).hexdigest()]
    assert adj["hit_type"] == "adjacent"
    assert adj["subtasks"] == [{"task_id": "S1", "rank": 2}]
    main = by_text[hashlib.sha256("主命中证据".encode()).hexdigest()]
    assert main["subtasks"] == [{"task_id": "S1", "rank": 1}]


def test_prompt_builders_byte_identical_blocks():
    chunks = [chunk("证据一"), chunk("证据二", page=4)]
    prompt = rag.build_prompt("问题？", chunks)
    for c in chunks:
        assert rag.chunk_block(c) in prompt
    results = [{"pmid": "12345", "title": "T", "authors": "A",
                "journal": "J", "year": "2099", "abstract": "摘要"}]
    pprompt = rag.build_pubmed_prompt("问题？", results)
    assert rag.pubmed_block(results[0]) in pprompt


def test_run_response_carries_trace_and_off_removes_it(monkeypatch):
    """全链路：LangGraph 节点上下文隔离下记录仍回传到响应；关开关无字段。"""
    monkeypatch.delenv("MEDEV_EVIDENCE_TRACE", raising=False)
    monkeypatch.setattr(
        rag, "retrieve",
        lambda q, top_k=10, llm_call=None: [chunk("虚拟证据：队列 456 人。")])
    out = agent.run("虚拟问题？", use_pubmed=False)
    assert out["answer_status"] in ("verified", "partial", "refused")
    requests = out["evidence_trace"]["requests"]
    assert any(r["tool"] == "answerer" and
               any(e["sent"] for e in r["evidence"]) for r in requests)
    monkeypatch.setenv("MEDEV_EVIDENCE_TRACE", "off")
    out_off = agent.run("虚拟问题？", use_pubmed=False)
    assert "evidence_trace" not in out_off
