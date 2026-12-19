"""Long-lived facts, bounded prompt views and the transient context of a single turn."""

import json
from copy import deepcopy

import pytest

from agent import AgentState
from domain.models import Claim
from pipeline.memory import ResearchMemory
from pipeline.memory_stage import MemoryStage
from pipeline.orchestrator import ResearchPipeline
from tests.support import EVIDENCE, FakeSearcher, standard_client


def test_commit_structured_claims_without_an_answer_or_reparsing(monkeypatch):
    def forbidden(*args):
        pytest.fail("structured facts must not be parsed from rendered Markdown")

    monkeypatch.setattr("pipeline.citations.bind_answer", forbidden)
    claim = Claim(1, "Only when X", (("p1", "c1"),), supported=True)
    result = MemoryStage().commit(
        ResearchMemory("on"),
        user_message="question",
        nlu={},
        evidence=[EVIDENCE],
        citations=["c1"],
        claims=[
            claim,
            Claim(2, "unsupported", claim.sources),
            Claim(3, "wrong", (("p2", "c1"),), supported=True),
            Claim(4, "background", claim.sources, kind="general", supported=True),
        ],
        reflect={"action": "answer"},
    )
    assert [f["text"] for f in result["facts"]] == ["Only when X"]
    assert result["facts"][0]["source_chunk_ids"] == ["c1"]


def test_context_selects_complete_older_facts_and_preserves_private_archive():
    from pipeline.context_budget import ContextBudget

    facts = [
        {
            "id": str(i),
            "kind": "audited_claim",
            "text": f"Paper {i} only when X",
            "source_chunk_ids": [f"c{i}"],
            "source_paper_ids": [f"paper-{i}"],
        }
        for i in range(100)
    ]
    memory = ResearchMemory("on", verified_facts=facts)
    messages = [
        {"role": "user", "content": "old" * 5000},
        {"role": "assistant", "content": "recent"},
    ]
    original = deepcopy(memory.to_dict())
    view = ContextBudget(210).select(messages, memory, query="Compare paper-0 with paper-99")
    assert view.history == messages[1:]
    texts = [f["text"] for f in view.memory["facts"]]
    assert "Paper 0 only when X" in texts and "Paper 99 only when X" in texts
    assert view.usage["estimated_tokens"] <= 210 and view.usage["omitted_facts"] > 0
    assert memory.to_dict() == original
    assert "old" not in json.dumps(view.memory)


def test_legacy_excerpts_never_enter_a_verified_prompt():
    from pipeline.context_budget import ContextBudget

    old = {"verified_facts": [{"paper_id": "p", "chunk_id": "c", "excerpt": "unreviewed"}]}
    memory = ResearchMemory.from_dict(old)
    assert not ContextBudget().select([], memory).memory["facts"]
    assert memory.to_dict()["facts"][0]["kind"] == "legacy_excerpt"


@pytest.mark.parametrize("limit", [0, 64, 2048])
def test_budget_applies_before_routing_and_diagnostics_do_not_copy_archive(limit):
    history = [{"role": "user", "content": f"turn {i}"} for i in range(20)]
    state = AgentState(messages=deepcopy(history))
    pipeline = ResearchPipeline(
        {"context_budget_tokens": limit},
        strategy="legacy",
        client=standard_client(),
        searcher=FakeSearcher(),
    )
    result = pipeline.run("method", state)
    assert result.trace.context_usage["estimated_tokens"] <= limit
    nlu = next(s for s in result.trace.stages if s.stage == "NLU")
    assert len(nlu.input["history"]) <= 6
    assert state.messages[:-2] == history
    assert "facts" not in result.trace.stages[-1].output
    assert "turn 0" not in json.dumps(result.trace.to_dict())
    if not limit:
        assert nlu.input["history"] == []
