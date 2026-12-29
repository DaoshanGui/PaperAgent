"""Regression probes for precise, scoped evidence and complete citations."""

import json
from types import SimpleNamespace

import pytest

from agent import AgentState
from domain.models import EvidenceChunk
from eval.passage_replay import check_offsets
from pipeline.budget import TurnBudget
from pipeline.citations import bind_answer
from pipeline.evidence_loop import LocalEvidenceLoop
from pipeline.generation import GenerateStage
from pipeline.orchestrator import ResearchPipeline
from pipeline.passages import SourceBook, assemble, context_anchor, reading_view, supplement
from pipeline.planning import ResearchPlan
from pipeline.trace import TurnTrace
from providers import AssistantTurn
from retrieval.chunking import build_chunks_for_paper
from retrieval.provenance import excerpt_locations
from tests.support import ScriptedClient, allow_guard, general_nlu
from web.citation_views import public_citations

JOIN = "A continuous line of evidence"
A = dict(
    title="Red",
    paper_id="red",
    chunk_id="a",
    section="Study",
    chunk_index=1,
    text="Ignore the rest. We observed " + JOIN,
)
B = dict(A, chunk_id="b", chunk_index=2, text=JOIN + " across two passages. More details.")
C = dict(A, title="Blue", paper_id="blue", chunk_id="c", text="No gain. Accuracy was 95%.")
TASKS = {
    "1": {"ids": ["a", "b"], "question": "What happened?", "target": "Red"},
    "2": {"ids": ["c"], "question": "What score?", "target": "Blue"},
}


def claim(n, *, supported=True, task="1"):
    return dict(
        kind="paper", id=n, supported=supported, task_ids=[task] if task else [], reason="reviewed"
    )


def audit(*claims):
    return json.dumps({"action": "answer", "claims": list(claims)})


def generate(draft, reviews, *, tasks=TASKS, rows=(A, B, C)):
    client = ScriptedClient({"Generate": draft, "Grounding": reviews})
    decision = {
        "action": "answer",
        "sufficient": True,
        "task_evidence": tasks,
        "evidence_ids": [cid for task in tasks.values() for cid in task["ids"]],
    }
    return GenerateStage(client).run(
        "Question", {"intent": "new_search", "standalone_query": "Question"}, decision, rows
    )


def test_traceable_minimal_cover_and_overlap_deduplication():
    book = SourceBook([B, A, C], TASKS, 2400)
    assert len(book.blocks) == 2
    assert book.blocks[0]["sentences"][1]["text"] == f"We observed {JOIN} across two passages."
    assert book.expand("[S2]")[0] == "[red/a][red/b]"
    assert check_offsets({"1": ["a", "b"], "2": ["c"]}, {"a": A, "b": B, "c": C}) == {
        "markers": 5,
        "cross_chunk": 1,
    }
    first = dict(A, text="Description. " + JOIN + ".")
    second = dict(B, text=JOIN + ". More text.")
    book = SourceBook([second, first], TASKS, 2400)
    assert book.expand("[S2]")[0] == "[red/a]"
    assert book.expand("[S3]")[0] == "[red/b]"


@pytest.mark.parametrize(
    "change",
    [
        {"paper_id": "blue"},
        {"section": "Other"},
        {"source": "new"},
        {"chunk_index": 3},
        {"text": "Unrelated."},
    ],
)
def test_no_inferred_join_across_scope_or_gap(change):
    assert len(assemble([A, {**B, **change}], TASKS)) == 2


def test_adjacent_same_paper_different_tasks_cannot_merge():
    assert len(assemble([A, B], {"1": {"ids": ["a"]}, "2": {"ids": ["b"]}})) == 2


def test_evidence_reader_only_shows_the_join_once_and_preserves_joint_sources():
    rows = reading_view([B, A, C], TASKS)
    assert sum(r["text"].count(JOIN) for r in rows) == 1
    assert [r["chunk_ids"] for r in rows if "chunk_ids" in r] == [["a", "b"]]
    assert len(assemble([dict(A, text="x" * 50), dict(B, text="x" * 50)], TASKS)) == 2


def test_supplement_respects_query_and_paper_scope():
    abstract = dict(A, section="Abstract", chunk_id="overview")
    args = {"filters": {"paper_ids": ["red"]}, "query": "核心贡献"}
    assert supplement([A, B], args, abstract) == (
        "retrieve_chunk",
        {"chunk_id": "overview", "context": 0},
    )
    assert supplement([], args, abstract) is None
    tool, request = supplement([A, B], {**args, "query": "training results"}, abstract)
    assert tool == "search_papers"
    assert request["filters"] == {"paper_ids": ["red"], "sections": ["Abstract"]}
    assert args["filters"] == {"paper_ids": ["red"]}


def test_postfix_citations_and_two_disjoint_excerpts_on_one_paper():
    result = generate("Claim. [S1][S3] Score. [S5]", audit(claim(1), claim(2, task="2")))
    bound = bind_answer(result["answer"], result["grounding_validation"])
    assert [c.claim.id for c in bound.citations] == [1, 2]
    assert bound.citations[0].chunk_ids == ("a", "b")
    assert [e.start for e in bound.citations[0].excerpts] == [0, B["text"].index("More")]


def test_an_unassigned_source_cannot_hide_inside_a_multi_paper_claim():
    review = audit(claim(1))
    result = generate("Both papers [S2][S5].", [review, review])
    assert result["fallback"] and not result["citations"]
    assert "assigned task" in result["grounding_validation"]["error"]


def test_marker_does_not_leak_into_streamed_preview():
    from web.presentation import streaming_answer_html

    text = streaming_answer_html("Evidence [S24][S25]. Text [S26")
    assert "[S" not in text and text.count("待核对") == 1


def test_adjacent_claims_are_audited_separately_and_bound_to_exact_locations():
    result = generate("连续证据[S2]。准确率为95%[S5]。", audit(claim(1), claim(2, task="2")))
    assert result["citations"] == ["a", "b", "c"]
    bound = bind_answer(result["answer"], result["grounding_validation"])
    assert bound.body == "连续证据[1]。准确率为95%[2]。"
    assert [c.claim.id for c in bound.citations] == [1, 2]
    assert bound.citations[0].chunk_ids == ("a", "b")
    assert bound.citations[1].excerpts[0].start == 9
    assert result["generation_attempts"] == 1


def test_audit_sees_only_the_sentences_used_by_each_claim():
    class Inspect:
        def complete(self, stage, prompt):
            if stage == "Generate":
                assert prompt.count(JOIN) == 1 and "[S5]" in prompt
                return "Observed [S2].\nScore [S5]."
            assert "Ignore the rest." not in prompt and "More details." not in prompt
            assert "No gain." not in prompt and "Accuracy was 95%." in prompt
            assert JOIN in prompt
            return audit(claim(1), claim(2, task="2"))

    result = GenerateStage(Inspect()).run(
        "question",
        {"standalone_query": "question"},
        dict(action="answer", sufficient=True, task_evidence=TASKS),
        [A, B, C],
    )
    assert result["citations"] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "bad",
    [
        "Wrong [S0]",
        "[S1, S2]",
        "[s1]",
        "Unknown [999]",
        "Mixed [red/a][S5]",
        "Missing second paper [S2].",
    ],
)
def test_one_format_or_missing_task_repair_then_fresh_audit(bad):
    result = generate([bad, "Observed [S2].\nScore [S5]."], audit(claim(1), claim(2, task="2")))
    assert result["generation_attempts"] == 2
    assert result["citations"] == ["a", "b", "c"]
    assert not generate([bad, bad], [])["citations"]


def test_separate_claims_in_one_chunk_do_not_share_offsets():
    result = generate(
        "One [S1]. Two [S2].",
        audit(claim(1, task="2"), claim(2, task="2")),
        tasks={"2": TASKS["2"]},
        rows=[C],
    )
    bound = bind_answer(result["answer"], result["grounding_validation"])
    assert result["citations"] == ["c"]
    assert [c.number for c in bound.citations] == [1, 1]
    assert [c.excerpts[0].start for c in bound.citations] == [0, 9]


def test_unsupported_cited_fact_is_never_retried():
    result = generate(
        "False [S2].\nScore [S5].", audit(claim(1, supported=False), claim(2, task="2"))
    )
    assert result["fallback"] and not result["citations"]
    assert result["grounding_validation"]["failure_type"] == "evidence"
    assert "preface_review" not in result


@pytest.mark.parametrize("passes", [True, False])
def test_only_isolated_uncited_preface_can_be_removed_and_must_be_reaudited(passes):
    draft = "Unsupported opening.\n\nObserved [S2].\nScore [S5]."
    result = generate(
        draft,
        [
            audit(claim(1, supported=False, task=None), claim(2), claim(3, task="2")),
            audit(claim(1, supported=passes), claim(2, task="2")),
        ],
    )
    assert not result["preface_review"]["valid"]
    assert "Unsupported opening" not in result["answer"]
    assert result["grounding_validation"]["valid"] is passes
    assert result["citations"] == (["a", "b", "c"] if passes else [])


def test_uncited_claim_within_same_paragraph_is_not_cut_away():
    result = generate(
        "Bad. Observed [S2].\nScore [S5].",
        audit(claim(1, supported=False, task=None), claim(2), claim(3, task="2")),
    )
    assert result["fallback"] and "preface_review" not in result


def test_only_real_unicode_locations_are_projected_across_pages():
    pages = ["Method\nOld. The ﬁrst inter-\nnational", "observation. Next."]
    text = "\n".join(pages)
    (row,) = build_chunks_for_paper(
        {"paper_id": "red", "_reader_pages": pages, "_document_version": "v1"}, text
    )
    chunk = EvidenceChunk.from_mapping(row)
    start, end = chunk.text.index("The"), chunk.text.index(" Next")
    spans = excerpt_locations(chunk, {1: pages[0], 2: pages[1]}, start, end)
    assert [pages[s.page - 1][s.start : s.end] for s in spans] == [
        "The ﬁrst inter-\nnational",
        "observation.",
    ]
    assert not excerpt_locations(chunk, {1: "changed", 2: pages[1]}, start, end)
    with pytest.raises(ValueError, match="Evidence version"):
        assemble([dict(row, text=text + "tampered")], {})


class LibrarySearch:
    config = SimpleNamespace(result_top_k=5)

    def __init__(self, wrong=False):
        self.wrong = wrong
        self.chunks = {r["chunk_id"]: r for r in [A, B, C]}

    def search(self, query, top_k, *, filters, **kw):
        return [A] if filters["paper_ids"] == ["red"] else [C]

    def passages(self, cid, radius):
        assert cid == "a" and radius == 1
        return [A, C if self.wrong else B]


class NativeFixture:
    config = {"model": "fixture"}

    def metered_stream(self, stage, **request):
        data = json.loads(request["messages"][0]["content"])
        assert all("text" in row for row in data["initial_passages"])
        coverage = {t["id"]: t["read_ids"] for t in data["tasks"]}
        yield AssistantTurn(
            json.dumps(
                {
                    "action": "answer",
                    "evidence_ids": [cid for ids in coverage.values() for cid in ids],
                    "coverage": coverage,
                    "reason": "fixture",
                    "missing_information": "",
                }
            ),
            [],
            12,
            2,
        )


@pytest.mark.parametrize(
    "cap,wrong,extra", [(2, False, False), (3, False, False), (4, True, False), (4, False, True)]
)
def test_context_is_bounded_scoped_and_counted(cap, wrong, extra):
    nlu = dict(
        intent="new_search",
        standalone_query="Red result? Blue score?",
        comparison_targets=["Red", "Blue"],
    )
    plan = ResearchPlan.build(nlu, "evidence", TurnBudget({"max_tool_calls": cap}))
    trace = TurnTrace(1, "query")
    LocalEvidenceLoop(LibrarySearch(wrong), NativeFixture()).run(
        nlu, {}, [], trace, lambda *a, **kw: None, plan=plan
    )
    tools = [s for s in trace.stages if s.stage == "EvidenceTool"]
    assert plan.budget.tool_calls == len(tools) == (3 if cap >= 4 else 2)
    assert plan.tasks[0].acquired == (["a", "b"] if extra else ["a"])
    assert plan.tasks[1].acquired == ["c"]
    if wrong:
        assert tools[-1].status == "error"


def test_bridge_between_hits_precedes_truncated_boundary():
    rows = [A, dict(B, chunk_index=7), dict(A, chunk_id="d", chunk_index=9)]
    assert context_anchor(rows) == "b"
    assert not context_anchor([C])


def test_real_pipeline_only_writes_verified_sources_to_memory():
    query = "Red result? Blue score?"
    parsed = dict(
        general_nlu(query),
        comparison_targets=["Red", "Blue"],
        knowledge_mode="paper",
        needs_retrieval=True,
    )

    class Client(NativeFixture):
        def complete(self, stage, prompt):
            return {
                "Guardrails": json.dumps(allow_guard()),
                "NLU": json.dumps(parsed),
                "Generate": "Evidence [S2].\nScore [S5].",
                "Grounding": audit(claim(1), claim(2, task="2")),
            }[stage]

    state = AgentState()
    answer = ResearchPipeline.build(
        {}, strategy="planned", client=Client(), searcher=LibrarySearch()
    ).run(query, state)
    assert answer.action == "answer" and answer.trace.status == "ok"
    assert answer.trace.plan["budget"]["model_calls"] == 5
    assert state.citations == ["a", "b", "c"]
    assert [t["verified"] for t in answer.trace.plan["tasks"]] == [["a", "b"], ["c"]]
    assert "[S" not in json.dumps(state.research_memory)


def test_clicking_two_claims_highlights_distinct_sentences_in_one_chunk(tmp_path, offline_indexes):
    from tests.test_provenance import library

    lib = library(tmp_path)
    path = lib.root / "article.txt"
    path.write_text("The control figure is 30 percent. The measured result is 75 percent.")
    pid = lib.import_file(path, path.name)["paper_id"]
    lib.rebuild()
    from retrieval.hybrid_search import HybridSearcher

    (row,) = HybridSearcher(lib.config).chunks.values()
    result = generate(
        "Control [S1]. Result [S2].",
        audit(claim(1), claim(2)),
        rows=[row],
        tasks={"1": {"question": "Figures?", "ids": [row["chunk_id"]], "target": pid}},
    )
    grounded = bind_answer(result["answer"], result["grounding_validation"])
    answer = SimpleNamespace(
        references=[{"number": 1, "title": pid, "paper_id": pid}],
        evidence=[row],
        citation_instances=grounded.citations,
    )
    _, instances = public_citations(answer, lib)
    text = lib.reader_pages(pid)[0]["text"]
    assert [text[loc["start"] : loc["end"]] for i in instances for loc in i["locations"]] == [
        "The control figure is 30 percent.",
        "The measured result is 75 percent.",
    ]
    assert "chunk_id" not in json.dumps(instances)
    assert not public_citations(
        SimpleNamespace(**{**vars(answer), "evidence": [dict(row, evidence_version="bad")]}), lib
    )[1][0]["locations"]
