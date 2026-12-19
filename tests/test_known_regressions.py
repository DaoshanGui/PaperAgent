"""Phase-one reproductions for citations, saved sessions and mixed profile turns."""

import json
from copy import deepcopy

import pytest

from agent import AgentState
from pipeline.citations import CITATION_PATTERN
from pipeline.orchestrator import ResearchPipeline
from pipeline.profile import parse_profile_turn
from tests.support import FakeSearcher, standard_client, supported_audit
from web.presentation import session_metrics


@pytest.mark.parametrize(
    "citation, repair", [("[p1 / c1]", False), ("[ p1\t/ c1 ]", True)]
)
def test_audited_spaced_citation_reaches_memory(citation, repair):
    claim = f"The result holds only under condition X {citation}"
    assert CITATION_PATTERN.findall(claim) == [("p1", "c1")]
    client = standard_client(
        Generate=["Unverified draft [p1/unknown]", claim] if repair else claim,
        Grounding=supported_audit(claim),
    )
    state = AgentState(memory_mode="on")
    result = ResearchPipeline(strategy="legacy", client=client, searcher=FakeSearcher()).run(
        "Explain", state
    )
    assert result.trace.status == "ok"
    assert result.citations == ["c1"]
    assert result.answer.startswith("The result holds only under condition X [1]\n")
    assert result.references[0]["chunk_ids"] == ["c1"]
    (fact,) = state.research_memory["facts"]
    assert fact["text"] == claim
    assert fact["source_chunk_ids"] == ["c1"]
    assert fact["source_paper_ids"] == ["p1"]


@pytest.mark.parametrize(
    "memory",
    [
        {"schema_version": 99},
        {"schema_version": 2, "facts": []},
        {"schema_version": 2, "active": {}, "facts": [{}], "summary": []},
        {"verified_facts": [{"excerpt": "private"}, None]},
        {"facts": [{"text": "private"}]},
        {"active": {"papers": [{"paper_id": "p1"}]}},
        {"active": {}, "summary": [{"text": "private", "source_paper_ids": [{}]}]},
        ["private"],
    ],
)
def test_session_usage_remains_readable_when_memory_is_unknown(memory):
    state = {
        "research_memory": memory,
        "total_input_tokens": 12,
        "messages": [{"role": "user", "content": "private"}],
    }
    original = deepcopy(state)
    metrics = session_metrics(state, [])
    assert metrics["usage"]["input_tokens"] == 12
    context = metrics["context"]
    assert context["memory_unavailable"] and context["memory_tokens"] == 0
    assert context["recent_messages"] == 1
    assert context["estimated_tokens"] == context["history_tokens"] > 0
    assert "private" not in json.dumps(metrics)
    assert state == original


@pytest.mark.parametrize(
    "declared, separator, follow_up",
    [
        ("如何降低幻觉？", "", "有哪些相关论文？"),
        ("如何降低幻觉?", " ", "有哪些相关论文? 请比较它们。"),
        ("如何降低幻觉？", "\n", "给我推荐两篇，再比较方法。"),
        ("如何降低幻觉？", "，", "还有哪些限制？"),
        ("减少幻觉", "，", "有哪些相关论文？"),
        ("减少幻觉", ", ", "有什么入门论文？"),
        ("如何降低幻觉", "，", "该看哪些文献？"),
        ("如何降低幻觉", "，", "能否解释一下常用方法？"),
    ],
)
def test_research_question_does_not_swallow_a_follow_up_request(
    declared, separator, follow_up
):
    statement = "我的研究问题是" + declared
    turn = parse_profile_turn(statement + separator + follow_up)
    assert turn.remaining == follow_up
    assert not turn.local_only
    (change,) = turn.changes
    assert change.field == "question"
    assert change.value == declared
    assert change.quote == statement
