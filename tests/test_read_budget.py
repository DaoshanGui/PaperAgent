"""A saved read cannot produce new evidence, more tool slots, or a verified claim."""

import json
from types import SimpleNamespace

import pytest

from eval.passage_replay import RecordedSearches, StopAfterReads
from pipeline.budget import BudgetedClient, TurnBudget
from pipeline.evidence_loop import LocalEvidenceLoop
from pipeline.passages import ReadingHistory, plan_supplement
from pipeline.planning import ResearchPlan
from pipeline.trace import TurnTrace
from providers import AssistantTurn
from retrieval.evidence_ranking import EVIDENCE_MODE

ABSTRACT = dict(
    paper_id="red",
    title="Red",
    section="Abstract",
    chunk_id="a",
    chunk_index=1,
    text="We introduce a benchmark. It covers two languages.",
)
INTRO = dict(ABSTRACT, section="Introduction", chunk_id="i", chunk_index=5, text="Motivation.")
BODY = dict(ABSTRACT, section="Methods", chunk_id="m", chunk_index=10, text="Our procedure uses")
NEXT = dict(BODY, chunk_id="n", chunk_index=11, text="three samples per trial.")
BLUE = dict(ABSTRACT, title="Blue", paper_id="blue", chunk_id="b", text="We study translation.")
ROWS = [BODY, ABSTRACT, INTRO]
EXPAND = "retrieve_chunk", {"chunk_id": "m", "context": 1}


def choose(hits=ROWS, more=(NEXT,), question="核心贡献", enabled=True):
    search = {"query": question, "filters": {"paper_ids": ["red"]}}
    return plan_supplement(hits, search, [*hits, *more], allow_overview_stop=enabled)


@pytest.mark.parametrize("question", ["核心贡献", "主要内容", "Key contributions?", "overview"])
def test_only_a_broad_overview_can_skip_speculative_body_neighbors(question):
    assert choose(question=question) == (None, "skip_overview_neighbors")
    assert choose(question=question, enabled=False) == (EXPAND, None)


@pytest.mark.parametrize(
    "question", ["核心贡献和训练指标", "abstract", "What are the contributions in Table 1?"]
)
def test_details_and_requests_for_the_abstract_keep_their_read(question):
    assert choose(question=question) == (EXPAND, None)


def test_never_skip_a_bridge_a_clipped_list_or_a_missing_primary_abstract():
    after = dict(NEXT, chunk_id="x", chunk_index=12)
    assert choose([*ROWS, after]) == (EXPAND, None)
    assert choose(more=[dict(NEXT, section="Abstract")]) == (EXPAND, None)
    assert choose([BODY, dict(ABSTRACT, text="Our benchmark covers"), INTRO]) == (EXPAND, None)
    assert choose([BODY, ABSTRACT]) == (EXPAND, None)
    for text in ("Our contributions are as follows. We propose", "本文贡献包括两项，首先"):
        assert choose([dict(BODY, text=text), ABSTRACT, INTRO]) == (EXPAND, None)
    later = dict(ABSTRACT, chunk_id="late", chunk_index=40)
    assert choose([BODY, later, INTRO], [ABSTRACT, NEXT]) == (
        ("retrieve_chunk", {"chunk_id": "a", "context": 0}),
        None,
    )
    assert choose([BODY, dict(later, chunk_index=2), INTRO], [ABSTRACT, NEXT]) == (EXPAND, None)


def test_skip_empty_expansion_only_when_catalogue_is_consistent():
    assert choose([BODY], []) == (None, "skip_no_new_neighbor")
    assert choose(more=[dict(NEXT, document_version="changed")]) == (EXPAND, None)
    assert choose(more=[dict(NEXT, chunk_index=None)]) == (EXPAND, None)


def test_only_an_unambiguous_single_abstract_bypasses_ranking():
    assert choose([BODY], [ABSTRACT], "metrics") == (
        ("retrieve_chunk", {"chunk_id": "a", "context": 0}),
        "read_single_abstract",
    )
    request, _ = choose([BODY], [ABSTRACT, dict(ABSTRACT, chunk_id="a2", chunk_index=2)], "metrics")
    assert request[0] == "search_papers"
    assert request[1]["filters"] == {"paper_ids": ["red"], "sections": ["Abstract"]}


def test_history_compacts_titles_and_exact_repeats_without_hiding_joint_evidence():
    overlap = "more than twenty characters of shared text"
    first = dict(BODY, text="One sentence. We need " + overlap)
    second = dict(NEXT, text=overlap + " to prove this. Last sentence.")
    tasks = {"1": {"ids": ["m", "n", "a"]}, "2": {"ids": ["b"]}}
    history = ReadingHistory()
    initial = history.render([first, ABSTRACT, BLUE], tasks, initial=True)["initial_passages"]
    assert [r["title"] for r in initial if "title" in r] == ["Red", "Blue"]
    assert {r["chunk_id"] for r in initial} == {"a", "b", "m"}
    again = history.render([first], tasks)
    assert again == {"passages": [], "already_read_ids": ["m"]}
    joined = history.render([first, second], tasks)["passages"]
    assert any(r.get("chunk_ids") == ["m", "n"] and "to prove this" in r["text"] for r in joined)
    assert history.render([first, second], tasks)["passages"] == []
    assert ReadingHistory().render([first], tasks)["passages"][0]["text"] == first["text"]
    assert all("title" in row for row in [first, second, ABSTRACT, BLUE])


class Papers:
    config = SimpleNamespace(result_top_k=5)
    chunks = {r["chunk_id"]: r for r in (*ROWS, NEXT, BLUE)}

    def search(self, query, top_k, *, filters, **kwargs):
        return ROWS if filters["paper_ids"] == ["red"] else [BLUE]

    def passages(self, cid, radius):
        return [BODY, NEXT] if radius else [self.chunks[cid]]


class Repeat(StopAfterReads):
    def __init__(self):
        self.requests = []

    def metered_stream(self, stage, **request):
        last = request["messages"][-1]["content"]
        self.requests.append(
            (request["system"], last if last.startswith("Error:") else json.loads(last))
        )
        if request["tool_schemas"]:
            tool = {"name": "retrieve_chunk", "id": "again", "input": {"chunk_id": "m"}}
            yield AssistantTurn("", [tool], 0, 0, usage_reported=False)
        else:
            yield from super().metered_stream(stage, **request)


def run(papers, *, cap=4, client=None, **changes):
    nlu = dict(
        intent="new_search",
        standalone_query="比较 Red 和 Blue 的核心贡献",
        comparison_targets=["Red", "Blue"],
        paper_tasks=[{"target": target, "question": "核心贡献"} for target in ("Red", "Blue")],
    )
    nlu.update(changes)
    budget = TurnBudget({"max_tool_calls": cap})
    plan = ResearchPlan.build(nlu, "evidence", budget)
    trace = TurnTrace(1, nlu["standalone_query"])
    meter = BudgetedClient(client or StopAfterReads(), budget)
    result = LocalEvidenceLoop(papers, meter).run(
        nlu, {}, [], trace, lambda *a, **kw: None, plan=plan
    )
    assert result.reflection["source"] == "evidence_loop"
    return plan, trace, result


def test_saved_slots_are_not_transferred_to_model_or_billed_as_calls():
    client = Repeat()
    plan, trace, result = run(Papers(), client=client)
    assert plan.budget.tool_calls == 3 and plan.budget.model_calls == len(client.requests) == 2
    assert "at most 1 further tool calls" in client.requests[0][0]
    assert client.requests[1][1]["already_read_ids"] == ["m"]
    assert client.requests[1][1]["passages"] == []
    assert result.reflection["action"] == "refuse" and len(plan.gaps()) == 2
    assert not any(t.verified or t.selected for t in plan.tasks)
    assert [t.acquired for t in plan.tasks] == [["m", "a", "i"], ["b"]]
    assert [s.output for s in trace.stages if s.stage == "EvidenceBudget"] == [
        {"decisions": {"1": "skip_overview_neighbors"}, "follow_up_slots": 1}
    ]
    tools = [s for s in trace.stages if s.stage == "EvidenceTool"]
    assert len(tools) == 3 and tools[-1].output[0]["chunk_id"] == "m"


@pytest.mark.parametrize(
    "changes", [{"intent": "follow_up"}, {"constraints": ["include ablations"]}]
)
def test_follow_ups_and_constrained_comparisons_keep_the_extra_read(changes):
    plan, _, _ = run(Papers(), **changes)
    assert plan.budget.tool_calls == 3 and "n" in plan.tasks[0].acquired


def test_overview_does_not_suppress_other_questions_on_the_same_paper():
    plan, trace, _ = run(
        Papers(),
        cap=6,
        paper_tasks=[
            {"target": "Red", "question": "核心贡献"},
            {"target": "Red", "question": "number of samples"},
            {"target": "Blue", "question": "overview"},
        ],
    )
    tools = [s for s in trace.stages if s.stage == "EvidenceTool"]
    assert [s.meta["task_id"] for s in tools] == ["1", "3", "2", "1"]
    assert "n" in plan.tasks[0].acquired and "n" not in plan.tasks[1].acquired


def test_singleton_uses_the_normal_retrieval_checks_and_no_section_search():
    class Single(Papers):
        def search(self, query, top_k, *, filters, **kwargs):
            assert set(filters) == {"paper_ids"}
            return [BODY] if filters["paper_ids"] == ["red"] else [BLUE]

    plan, trace, _ = run(
        Single(),
        paper_tasks=[
            {"target": "Red", "question": "metrics"},
            {"target": "Blue", "question": "metrics"},
        ],
    )
    reads = [s for s in trace.stages if s.stage == "EvidenceTool"]
    assert plan.budget.tool_calls == len(reads) == 3
    assert reads[-1].meta["tool"] == "retrieve_chunk"
    assert reads[-1].input["applied_context"] == 0
    assert plan.tasks[0].acquired == ["m", "a"] and plan.tasks[1].acquired == ["b"]


def test_a_changed_passage_cannot_be_hidden_as_a_repeat():
    papers = Papers()
    papers.passages = lambda *args: [dict(BODY, text="changed")]
    client = Repeat()
    plan, trace, _ = run(papers, client=client)
    assert any(s.error == "passage changed during the turn" for s in trace.stages)
    assert "n" not in plan.tasks[0].acquired


def test_recorded_search_never_falls_back_to_a_model():
    stage = {
        "meta": {"initial": True, "task_id": "1"},
        "input": {"query": "metrics", "filters": {"paper_ids": ["red"]}},
        "output": [{"chunk_id": "m"}],
    }
    record = {"trace": {"stages": [stage]}}
    reads = {"first": {"1": ["m"]}, "planned": {"1": ["m", "a"]}}
    library = Papers()
    library.search = lambda *args, **kwargs: pytest.fail("unexpected search")
    searcher = RecordedSearches(library, record, reads)
    args = dict(sparse_query=None, mode=EVIDENCE_MODE)
    with pytest.raises(ValueError):
        searcher.search("changed", 5, filters={"paper_ids": ["red"]}, **args)
    assert searcher.search("metrics", 5, filters={"paper_ids": ["red"]}, **args) == [BODY]
    assert searcher.search(
        "metrics", 2, filters={"paper_ids": ["red"], "sections": ["Abstract"]}, **args
    ) == [ABSTRACT]
    with pytest.raises(ValueError):
        RecordedSearches(library, record, {**reads, "first": {"1": ["b"]}})
    with pytest.raises(ValueError):
        RecordedSearches(library, record, {**reads, "planned": {"1": ["m", "b"]}})
