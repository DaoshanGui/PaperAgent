"""Entity decisions made before retrieval, including ambiguous and general requests."""

from __future__ import annotations

import json

import pytest

from agent import AgentState
from pipeline.entities import PaperIndex, resolve_query, specific_question, translated_names
from pipeline.orchestrator import ResearchPipeline
from pipeline.understanding import NLUStage
from providers import AssistantTurn, TextChunk
from tests.support import ScriptedClient, allow_guard, general_nlu
from web.presentation import readable_trace
from tests.test_paper_tasks import ONE, TWO, Papers, Selector, nlu

MAPLE = {**ONE, "title": "Maple-Net: Reading documents"}
OAK = {
    **TWO,
    "title": "Efficient Document Mining via Graphs",
    "text": "We refer to it as Oak-Search. The model ranks documents.",
}


def test_exact_normalized_short_and_literal_mentions():
    index = PaperIndex([MAPLE, OAK])
    assert index.lookup("《Ｍａｐｌｅ‑Net》").paper_id == "p1"
    assert index.lookup("maple net").paper_id == "p1"
    assert index.lookup("P2").paper_id == "p2"
    assert index.lookup("Efficient Document Mining").paper_id == "p2"
    assert index.lookup("Efficient").paper_id is None
    assert index.lookup("Map").paper_id is None
    assert index.mentions("Maple-Net: Reading documents 评测") == [MAPLE["title"]]
    assert index.mentions("MyMaple-Net and Maple-Net-XL") == []


def test_method_requires_local_declaration_and_a_unique_owner():
    other = {**MAPLE, "text": "Oak-Search is a popular baseline. We compare to Oak-Search."}
    match = PaperIndex([other, OAK]).lookup("Oak-Search")
    assert (match.paper_id, match.via, match.source_chunk) == ("p2", "declaration", "c2")
    assert PaperIndex([other]).lookup("Oak-Search").paper_id is None
    assert PaperIndex([OAK]).lookup("Oak").paper_id is None
    second = {**MAPLE, "text": "We call our model Oak-Search."}
    assert PaperIndex([second, OAK]).lookup("Oak-Search").candidates == ("p1", "p2")
    for section in ("Related Work", "References", "Bibliography", "参考文献"):
        match = PaperIndex([{**second, "section": section}, OAK]).lookup("Oak-Search")
        assert match.paper_id == "p2"
    assert PaperIndex([second, OAK]).lookup(OAK["title"]).paper_id == "p2"


def test_english_name_must_come_from_the_actual_translated_question():
    query = "枫树网络论文和文档挖掘论文的实验结果"
    raw = nlu(
        query,
        targets=["枫树网络论文", "文档挖掘论文"],
        sparse_query_en="Compare Maple-Net and Efficient Document Mining results.",
        paper_aliases={"枫树网络论文": "Maple-Net", "文档挖掘论文": "Efficient Document Mining"},
    )
    client = ScriptedClient({"NLU": json.dumps(raw)})
    parsed = NLUStage(client, planning=True).run(query, [], {})
    resolved = resolve_query(parsed, [MAPLE, OAK])
    assert [m["paper_id"] for m in resolved["matches"]] == ["p1", "p2"]
    assert [m["name"] for m in resolved["matches"]] == raw["comparison_targets"]
    assert translated_names(parsed, {"枫树网络论文": "p1", "未提及": "Maple-Net"}) == {}
    assert translated_names(parsed, {"枫树网络论文": "Map"}) == {}
    assert translated_names(parsed, ["Maple-Net"]) == {}
    swapped = {"枫树网络论文": "Efficient Document Mining", "文档挖掘论文": "Maple-Net"}
    assert translated_names(parsed, swapped) == {}
    assert PaperIndex([MAPLE, OAK]).lookup("Maple-Net", "Oak-Search").paper_id == "p1"


@pytest.mark.parametrize(
    "query",
    [
        "Maple 和 Oak 有什么区别？",
        "Maple 是什么？Oak 是什么？",
        "Explain how these concepts are related.",
        "What is Maple? What is Oak?",
    ],
)
def test_general_comparisons_are_not_forced_to_use_documents(query):
    assert not specific_question(query)
    raw = nlu(query, needs_retrieval=False, knowledge_mode="general")
    assert resolve_query(raw, [ONE, TWO])["route"] == "unchanged"


def test_implicit_titles_are_recognized_without_substring_matches():
    raw = nlu("Maple 如何训练？Oak 用了哪两种指标？", targets=[], needs_retrieval=False)
    decision = resolve_query(raw, [ONE, TWO])
    assert decision["route"] == "evidence"
    assert [m["paper_id"] for m in decision["matches"]] == ["p1", "p2"]
    assert not resolve_query(nlu("Oakland", targets=[]), [ONE, TWO])["matches"]


def run(monkeypatch, papers, parsed, query, *, strategy="planned", source="unspecified"):
    stages = []
    guard = allow_guard()
    guard["request"]["search_source"] = source

    def stream(**request):
        if "Collect evidence" in request["system"]:
            stages.append("Evidence")
            yield from Selector().metered_stream("Evidence", **request)
            return
        stage = request["system"].split("Execute only the ")[1].split(" contract")[0]
        stages.append(stage)
        content = {
            "Guardrails": json.dumps(guard),
            "NLU": json.dumps(parsed),
            "Generate": (
                "Maple trains [p1/c1].\n\nOak ranks [p2/c2]."
                if "Evidence" in stages
                else "A general explanation."
            ),
            "Grounding": json.dumps(
                {
                    "action": "answer",
                    "claims": [
                        {"id": i, "kind": "paper", "supported": True, "task_ids": [str(i)]}
                        for i in (1, 2)
                    ],
                }
            ),
        }[stage]
        yield TextChunk(content)
        yield AssistantTurn(content, [], 10, 4)

    monkeypatch.setattr("pipeline.client.stream", stream)
    agent = ResearchPipeline.build({"model": "fixture"}, strategy=strategy, searcher=papers)
    return agent.run(query, AgentState()), stages


def test_two_specific_method_questions_override_an_incorrect_general_route(monkeypatch):
    query = "How does Maple-Net train? Which inputs does Oak-Search rank?"
    parsed = {**general_nlu(query), "resolved_references": ["Maple-Net", "Oak-Search"]}
    papers = Papers((MAPLE, OAK))
    result, stages = run(monkeypatch, papers, parsed, query)
    assert result.action == "answer" and result.trace.status == "ok"
    assert stages == ["Guardrails", "NLU", "Evidence", "Generate", "Grounding"]
    assert [args[1]["paper_ids"] for args in papers.calls] == [["p1"], ["p2"]]
    assert [t["verified"] for t in result.trace.plan["tasks"]] == [["c1"], ["c2"]]
    entity = next(s.output for s in result.trace.stages if s.stage == "PaperResolution")
    assert entity["matches"][1]["source_chunk"] == "c2"
    public = next(s for s in readable_trace(result.trace)["stages"] if s["name"] == "核对论文名称")
    assert "原文检索" in public["summary"]
    assert OAK["title"] in public["details"][1]["value"]
    assert OAK["text"] not in str(public) and "source_chunk" not in str(public)


@pytest.mark.parametrize("source", ["unspecified", "local"])
def test_ambiguous_short_title_requests_clarification_before_search(monkeypatch, source):
    query = "What did Maple report?"
    papers = Papers((ONE, {**TWO, "title": "Maple: Another study"}))
    result, stages = run(monkeypatch, papers, nlu(query, targets=["Maple"]), query, source=source)
    assert result.action == "clarify" and not result.citations and not papers.calls
    assert stages == ["Guardrails", "NLU"] and result.trace.plan["budget"]["tool_calls"] == 0
    assert "Maple: A study" in result.answer and "Another study" in result.answer


def test_missing_named_paper_never_runs_an_unrestricted_search(monkeypatch):
    query = "What did Cedar report?"
    papers = Papers((ONE, TWO))
    result, _ = run(monkeypatch, papers, nlu(query, targets=["Cedar"]), query)
    assert result.action == "clarify" and not papers.calls and not result.trace.plan["tasks"]


def test_capability_check_still_precedes_entity_resolution(monkeypatch):
    query = "What did Pine report?"
    papers = Papers((ONE, TWO))
    result, _ = run(monkeypatch, papers, nlu(query, targets=["Pine"]), query, source="web")
    assert result.action == "unsupported" and not papers.calls
    assert not any(s.stage == "PaperResolution" for s in result.trace.stages)


@pytest.mark.parametrize("strategy", ["tools", "planned"])
def test_normal_concept_query_does_not_read_the_library(monkeypatch, strategy):
    class NoAccess:
        @property
        def chunks(self):
            raise AssertionError("Generic definitions must not load the corpus")

    query = "What is Maple? What is Oak?"
    parsed = {**general_nlu(query), "comparison_targets": ["Maple", "Oak"]}
    result, stages = run(monkeypatch, NoAccess(), parsed, query, strategy=strategy)
    assert result.action == "answer" and result.trace.status == "ok"
    assert stages == ["Guardrails", "NLU", "Generate"]


def test_author_declarations_and_citations_are_different():
    for mention, text in [
        ("SFM", "We propose Snow Forest Models (SFM) for this task."),
        ("星云", "本文提出了“星云”架构。"),
        ("IceNet", "Our model, called IceNet, implements this operation."),
    ]:
        assert PaperIndex([{**ONE, "text": text}]).lookup(mention).paper_id == "p1"
    for text in ["We evaluate a model called IceNet.", "We compare IceNet (Smith, 2020)."]:
        assert PaperIndex([{**ONE, "text": text}]).lookup("IceNet").paper_id is None


def test_duplicate_id_and_short_title_cannot_decide_the_owner():
    other = {**TWO, "paper_id": "maple"}
    assert PaperIndex([ONE, other]).lookup("Maple").paper_id is None
    assert PaperIndex([ONE, other]).lookup(ONE["title"]).paper_id == "p1"


def test_no_old_bindings_after_switching_indices():
    from pipeline.budget import TurnBudget
    from pipeline.planning import ResearchPlan

    plan = ResearchPlan.build(nlu("Compare Maple and Oak"), "evidence", TurnBudget({}))
    assert plan.resolve([ONE], bindings={"Maple": "p1", "Oak": "p2"}) == {"p1"}
    assert [task.paper_id for task in plan.tasks] == ["p1", None]


def test_unchanged_route_for_a_broad_topic():
    raw = nlu("Which work studies graph retrieval?", targets=[], resolved_references=["retrieval"])
    assert resolve_query(raw, [MAPLE, OAK])["route"] == "unchanged"
