"""Coverage regressions with invented paper names, claims and retrieval traces."""

import pytest

from app import p2_verify as p2


FEN = "2014-fen-lagoon.pdf"
FENN = "2014-fenn-river.pdf"
OAK = "2018-oak-creek.pdf"


def evidence(*docs):
    return [{"evidence_id": f"E{i}", "doc_id": doc, "attributions": []}
            for i, doc in enumerate(docs, 1)]


def size(doc=FEN, eid="E1", **kw):
    return {"claim_id": eid, "field": "sample_size", "doc_id": doc,
            "value": 71, "unit": "人", "text": "共纳入 71 人",
            "verified_evidence_ids": [eid], **kw}


def gaps(question, claims, sent, tasks=()):
    units = p2.expected_units(question, tasks, sent)
    return p2.coverage(units, claims, [], [], sent)[1]


def test_independent_clauses_do_not_create_cartesian_product():
    q = "Fen 2014 纳入多少人，Oak 2018 的平均年龄是多少？"
    ev = evidence(FEN, OAK)
    age = size(OAK, "E2", field="age", unit="岁", text="平均年龄 71 岁")
    assert not gaps(q, [size(), age], ev)
    assert [(u["doc_id"], u["field"]) for u in gaps(q, [size()], ev)] == [
        (OAK, "age")]


def test_parallel_question_requires_both_fields_for_both_papers():
    q = "Fen 2014 与 Oak 2018 的样本量、年龄分别是多少？"
    ev = evidence(FEN, OAK)
    assert {(u["doc_id"], u["field"]) for u in gaps(q, [size()], ev)} == {
        (OAK, "sample_size"), (OAK, "age"), (FEN, "age")}


def test_name_substring_cannot_add_ambiguity_or_fill_missing_side():
    q = "Fen 2014 的样本量是多少？"
    assert not gaps(q, [size()], evidence(FEN, FENN))
    assert gaps(q, [size(FENN)], evidence(FENN))


@pytest.mark.parametrize("q", [
    "Fen 2014 的数据集中纳入多少人？",
    "Fen 2014 的作者报告纳入多少人？",
    "Fen 2014 的研究对象共有多少人？",
])
def test_context_nouns_are_not_additional_requests(q):
    assert not gaps(q, [size()], evidence(FEN))


def test_qualifiers_are_not_separate_questions_but_do_restrict_answers():
    q = "Fen 2014 随访时女性受试者有多少人？"
    ev = evidence(FEN)
    good = size(text="随访时共有 71 名女性受试者。")
    assert [u["field"] for u in p2.expected_units(q, [], ev)] == ["sample_size"]
    assert not gaps(q, [good], ev)
    assert gaps(q, [size(text="基线时共有 71 名男性受试者。")], ev)


def test_explicit_fields_remain_required_when_they_are_not_modifiers():
    q = "Fen 2014 用了什么方法，数据集、样本量、性别比例和随访时长分别如何？"
    assert {u["field"] for u in gaps(q, [size()], evidence(FEN))} == {
        "method", "cohort", "sex", "followup"}


@pytest.mark.parametrize("field", ["", "other", "sample_size"])
def test_retrieval_metadata_or_one_number_cannot_answer_other_fields(field):
    ev = evidence(FEN)
    ev[0]["attributions"] = [{"field": "age"}, {"field": "result"}]
    q = "Fen 2014 的样本量、年龄和准确率各是多少？"
    assert {u["field"] for u in gaps(q, [size(field=field)], ev)} == {
        "age", "result"}


def test_first_hit_and_task_label_cannot_override_requested_source():
    q = "Oak 2018 的样本量是多少？"
    ev = evidence(FEN, OAK)
    tasks = [{"task_id": "t", "query": q,
              "evidence_ids": [FEN + " p.1", OAK + " p.2"]}]
    assert not gaps(q, [size(OAK, "E2")], ev, tasks)
    assert gaps(q, [size(task_id="t")], ev, tasks)


def test_one_task_comparing_two_sources_cannot_pass_with_one_side():
    q = "比较 Fen 2014 和 Oak 2018 的样本量。"
    tasks = [{"task_id": "t", "query": q, "evidence_ids": [FEN + " p.1"]}]
    ev = evidence(FEN, OAK)
    one = size(task_id="t")
    assert [u["doc_id"] for u in gaps(q, [one], ev, tasks)] == [OAK]
    assert not gaps(q, [one, size(OAK, "E2", task_id="t")], ev, tasks)


def test_shared_hit_does_not_transfer_an_answer_between_different_tasks():
    q = "Fen 2014 样本量和平均年龄是多少？"
    ev = evidence(FEN)
    ev[0]["attributions"] = [{"task_id": "a"}, {"task_id": "b"}]
    tasks = [{"task_id": "a", "query": "Fen 2014 样本量"},
             {"task_id": "b", "query": "Fen 2014 平均年龄"}]
    assert [u["task_id"] for u in gaps(q, [size(task_id="a")], ev, tasks)] == ["b"]


def test_plan_omission_does_not_remove_an_explicit_side():
    q = "Fen 2014 与 Oak 2018 样本量分别是多少？"
    tasks = [{"task_id": "a", "query": "Fen 2014 样本量"}]
    missing = gaps(q, [size(task_id="a")], evidence(FEN, OAK), tasks)
    assert [u["doc_id"] for u in missing] == [OAK]


def test_reused_evidence_number_does_not_change_preserved_document():
    q = "Fen 2014 与 Oak 2018 样本量分别是多少？"
    saved = size(preserved=True, verified_citations=[{"source": FEN, "page": 9}])
    assert [u["doc_id"] for u in gaps(q, [saved], evidence(OAK))] == [OAK]
    assert not gaps(q, [saved, size(OAK)], evidence(OAK))


def test_sides_use_their_own_verified_sources():
    q = "Fen 2014 与 Oak 2018 样本量分别是多少？"
    sides = [{"doc_id": FEN}, {"doc_id": OAK}]
    merged = size(doc="", verified_sides=sides,
                  verified_evidence_ids=["E1", "E2"])
    assert not gaps(q, [merged], evidence(FEN, OAK))
    assert gaps(q, [merged], evidence(FEN, FENN))


def test_blank_task_cannot_fill_two_distinct_times_from_one_claim():
    q = "Fen 2014 基线和随访时的样本量是多少？"
    tasks = [{"task_id": "a", "query": "Fen 2014 基线样本量"},
             {"task_id": "b", "query": "Fen 2014 随访时的样本量"}]
    assert gaps(q, [size(text="随访时有 71 人")], evidence(FEN), tasks)


def test_literature_topic_does_not_create_a_separate_method_request():
    query = "recent papers on seasonal runoff models"
    pubmed = [{"evidence_id": "E1", "doc_id": "PubMed", "pmid": "888"}]
    cited = {"claim_id": "c", "text": "溪谷径流研究报告了季节变化。",
             "verified_evidence_ids": ["E1"], "doc_id": "PubMed"}
    assert not gaps(query, [cited], pubmed)
    assert gaps(query + ": which methods were used?", [cited], pubmed)


def test_free_text_task_can_bind_by_its_own_heading_and_source():
    q = "比较两篇水文研究中的模型和局限性"
    tasks = [{"task_id": "a", "query": "研究模型", "evidence_ids": [FEN + " p.6"]},
             {"task_id": "b", "query": "研究局限", "evidence_ids": [OAK + " p.9"]}]
    sent = [{**ev, "page": pg} for ev, pg in zip(evidence(FEN, OAK), [6, 9])]
    model = {"claim_id": "m", "text": "模型：研究采用动态水文模型。",
             "doc_id": FEN, "verified_evidence_ids": ["E1"]}
    limits = {"claim_id": "l", "text": "局限性：样本地域单一。",
              "doc_id": OAK, "verified_evidence_ids": ["E2"]}
    assert not gaps(q, [model, limits], sent, tasks)
    assert [u["task_id"] for u in gaps(q, [model], sent, tasks)] == ["b"]
    wrong_source = dict(limits, doc_id=FEN, verified_evidence_ids=["E1"])
    assert gaps(q, [model, wrong_source], sent, tasks)


def test_preserved_task_attribution_never_uses_the_new_round_number():
    task = [{"task_id": "a", "query": "研究样本量"}]
    saved = size(preserved=True, verified_task_ids=["a"],
                 verified_citations=[{"source": FEN, "page": 9}])
    assert not gaps("研究样本量", [saved], evidence(OAK), task)
    sent = evidence(OAK)
    sent[0]["attributions"] = [{"task_id": "a"}]
    assert gaps("研究样本量", [dict(saved, verified_task_ids=["b"])], sent, task)
