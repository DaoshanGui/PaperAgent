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


def test_cli_archive_uses_history_ids_instead_of_another_copy(tmp_path):
    from nano_claude import cmd_load, cmd_save

    state = AgentState()
    for i in range(7):
        ResearchPipeline(strategy="legacy", client=standard_client(), searcher=FakeSearcher()).run(
            f"archived question number {i}", state
        )
    path = tmp_path / "session.json"
    cmd_save(str(path), state, {})
    data = json.loads(path.read_text())
    assert data["session_version"] == 2 and len(data["messages"]) == 14
    last = data["turn_traces"][-1]
    assert "archived question number 5" not in json.dumps(last)
    assert last["message_ids"] == [13, 14]
    assert last["stages"][1]["input"]["history_message_ids"] == list(range(7, 13))
    restored = AgentState()
    cmd_load(str(path), restored, {})
    assert restored.messages == state.messages and restored.research_memory == state.research_memory
    assert restored.turn_traces[-1].message_ids == [13, 14]


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        '{"session_version":9}',
        '{"messages":42}',
        '{"turn_count":false}',
        '{"turn_traces":[{"stages":[],"user_message":"q","turn_index":0,"message_ids":[1,2]}]}',
    ],
)
def test_invalid_cli_export_keeps_current_session(tmp_path, raw):
    from nano_claude import cmd_load

    state = AgentState(messages=[{"role": "user", "content": "keep"}], turn_count=12)
    path = tmp_path / "broken.json"
    path.write_text(raw)
    cmd_load(str(path), state, {})
    assert state.turn_count == 12 and state.messages[0]["content"] == "keep"


def test_budget_releases_unused_fact_space_to_recent_dialogue():
    from pipeline.context_budget import ContextBudget
    from tests.support import fact

    history = [{"role": "user", "content": "a" * 850}]
    view = ContextBudget(400).select(history, ResearchMemory("on", verified_facts=[fact(1)]))
    assert len(view.memory["facts"]) == 1
    assert view.history == history and view.usage["estimated_tokens"] <= 400


def test_research_sources_cannot_disappear_from_a_restored_claim():
    from pipeline.memory import restore_session_memory
    from tests.support import fact

    data = ResearchMemory("on", verified_facts=[fact(1, source_paper_ids=[])]).to_dict()
    recovered, error = restore_session_memory(data, "on")
    assert error and recovered.verified_facts == []


def test_website_cli_and_replay_share_the_same_recent_window(capsys):
    from eval.run_long_memory import probe_prompt
    from nano_claude import cmd_context
    from pipeline.context_budget import ContextBudget
    from web.presentation import session_metrics

    state = AgentState(messages=[{"role": "user", "content": str(i)} for i in range(12)])
    view = ContextBudget().select(state.messages, ResearchMemory())
    assert cmd_context("", state, {})
    printed = capsys.readouterr()
    shown = printed.out + printed.err
    assert f"{view.usage['estimated_tokens']:,} / 4,096" in shown
    assert (
        session_metrics(vars(state), [])["context"]["estimated_tokens"]
        == view.usage["estimated_tokens"]
    )
    sample = json.loads(
        probe_prompt({"query": "hello"}, state.messages, ResearchMemory()).split("\n", 1)[1]
    )
    assert sample["recent_history"] == view.history and sample["memory"] == view.memory
