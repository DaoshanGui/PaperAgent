"""Multi-paper plans, actual tool reads and grounded outputs must agree."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import AgentState
from domain.errors import InvalidData
from pipeline.budget import TurnBudget
from pipeline.evidence_loop import LocalEvidenceLoop
from pipeline.orchestrator import ResearchPipeline
from pipeline.paper_tasks import validate_tasks, with_quoted_titles
from pipeline.planning import ResearchPlan, paper_for
from pipeline.trace import TurnTrace
from pipeline.understanding import NLUStage
from providers import AssistantTurn, TextChunk
from tests.support import EVIDENCE, ScriptedClient, allow_guard, general_nlu

ONE = {**EVIDENCE, "title": "Maple: A study", "text": "Maple uses sampling."}
TWO = {
    **EVIDENCE,
    "title": "Oak: A survey",
    "paper_id": "p2",
    "chunk_id": "c2",
    "text": "Oak measures accuracy.",
}
OTHER = {**TWO, "paper_id": "p3", "chunk_id": "c3", "title": "Pine"}
PAPERS = ["Maple", "Oak"]


def nlu(question, targets=PAPERS, **kwargs):
    return {
        **general_nlu(question),
        "knowledge_mode": "paper",
        "needs_retrieval": True,
        "comparison_targets": targets,
        **kwargs,
    }


def make_plan(query="Compare Maple and Oak", *, rows=(ONE, TWO), cap=10, **kwargs):
    parsed = nlu(query, **kwargs)
    plan = ResearchPlan.build(parsed, "evidence", TurnBudget({"max_tool_calls": cap}))
    plan.resolve(rows, parsed["resolved_references"])
    return plan


def test_independent_questions_do_not_form_a_cartesian_product():
    query = "AgentBench 在评估时使用了什么样的推理策略？ WebArena 如何保证环境的可复现性？"
    rows = [{**ONE, "title": "AgentBench: evaluation"}, {**TWO, "title": "WebArena: environment"}]
    for targets, refs in [
        (["AgentBench", "WebArena"], []),
        ([], ["AgentBench", "WebArena", "metric"]),
    ]:
        plan = make_plan(query, rows=rows, targets=targets, resolved_references=refs)
        assert [(t.paper_id, t.question) for t in plan.tasks] == [
            ("p1", "AgentBench 在评估时使用了什么样的推理策略"),
            ("p2", "WebArena 如何保证环境的可复现性"),
        ]


def test_shared_questions_are_retained_but_read_round_robin():
    plan = make_plan(subquestions=["How are the datasets collected?", "How is latency measured?"])
    assert [t.paper_id for t in plan.tasks] == ["p1", "p1", "p2", "p2"]
    assert [tid for tid, _ in plan.searches()] == ["1", "3", "2", "4"]
    plan.observe("search_papers", [ONE], task_id="1")
    assert [t.acquired for t in plan.tasks] == [["c1"], [], [], []]
    with pytest.raises(InvalidData):
        plan.select({"action": "answer", "evidence_ids": ["c1"]}, {"2": ["c1"]})


def test_shared_topic_and_distinct_pronouns():
    plan = make_plan("比较 Maple 和 Oak 在 Dataset7 的结果，前者怎么训练，后者如何评价？")
    q1, q2 = [args["query"] for _, args in plan.searches()]
    assert "Dataset7" in q1 and "Dataset7" in q2
    assert "训练" in q1 and "评价" not in q1 and "Oak" not in q1
    assert "评价" in q2 and "训练" not in q2 and "Maple" not in q2


def test_title_resolution_handles_quotes_and_preserves_ambiguity():
    alias = {**TWO, "title": "Maple：Yet another study"}
    assert paper_for("《Maple: A study》", [ONE, alias]) == "p1"
    assert paper_for("Maple", [ONE, alias]) is None
    assert paper_for("Map", [ONE, TWO]) is None
    plan = make_plan(
        "比较《Maple: A study》和《Oak: A survey》的贡献",
        targets=["《Maple: A study》", "《Oak: A survey》"],
    )
    a, b = plan.searches()
    assert "Oak" not in a[1]["query"] and "Maple" not in b[1]["query"]
    assert "贡献" in a[1]["query"] and "贡献" in b[1]["query"]


@pytest.mark.parametrize(
    "broken",
    [
        {"target": "Pine", "question": "训练方法"},
        {"target": "Oak", "question": "训练方法"},
        {"target": "Maple", "question": "虚构结论"},
        {"target": "Maple", "question": "训练方法", "sparse_query_en": "training 100 examples"},
    ],
)
def test_nlu_cannot_invent_or_swap_subtasks(broken):
    with pytest.raises(ValueError):
        validate_tasks(
            [broken, {"target": "Oak", "question": "评价指标"}],
            PAPERS,
            "Maple 训练方法？Oak 评价指标？",
            [],
        )


def test_explicit_task_translations_are_isolated():
    raw = [
        {"target": "Maple", "question": "训练方法", "sparse_query_en": "training method"},
        {"target": "Oak", "question": "评价指标", "sparse_query_en": "evaluation metric"},
    ]
    message = "Maple 训练方法？Oak 评价指标？"
    tasks = validate_tasks(raw + [raw[0]], PAPERS, message, [])
    searches = make_plan(message, paper_tasks=tasks).searches()
    assert [q["sparse_query_en"] for _, q in searches] == ["training method", "evaluation metric"]
    with pytest.raises(ValueError):
        validate_tasks(raw[:1], PAPERS, message, [])
    with pytest.raises(ValueError):
        validate_tasks(raw, PAPERS, message, ["additional question"])


class Papers:
    config = SimpleNamespace(result_top_k=5)

    def __init__(self, rows=(ONE, TWO, OTHER)):
        self.chunks = {r["chunk_id"]: r for r in rows}
        self.calls = []

    def search(self, query, top_k, *, filters, **kwargs):
        self.calls.append((query, filters, kwargs))
        return [r for r in self.chunks.values() if r["paper_id"] in filters["paper_ids"]][:top_k]

    def passages(self, cid, radius):
        self.calls.append((cid, radius))
        return [self.chunks[cid]]


class Selector:
    config = {"model": "fixture"}

    def __init__(self, extra=None):
        self.extra = extra
        self.requests = []

    def metered_stream(self, stage, **request):
        data = json.loads(request["messages"][0]["content"])
        self.requests.append((request["tool_schemas"], data))
        if self.extra and len(self.requests) == 1:
            yield AssistantTurn("", [self.extra], 5, 2)
            return
        ids = [row["chunk_id"] for row in data["initial_passages"]]
        yield AssistantTurn(
            json.dumps(
                {
                    "action": "answer" if ids else "refuse",
                    "evidence_ids": ids,
                    "reason": "fixture",
                    "missing_information": "" if ids else "no source",
                    "coverage": {t["id"]: t["read_ids"] for t in data["tasks"]},
                }
            ),
            [],
            10,
            5,
        )


def collect(papers, selector, *, cap=10, follow=False, targets=PAPERS):
    parsed = nlu(
        "Maple training? Oak evaluation?", targets, intent="follow_up" if follow else "new_search"
    )
    plan = ResearchPlan.build(parsed, "evidence", TurnBudget({"max_tool_calls": cap}))
    trace = TurnTrace(1, "fixture")
    result = LocalEvidenceLoop(papers, selector, ranking="evidence_rerank").run(
        parsed, {}, ["c3", "c1"], trace, lambda *a, **kw: None, plan=plan
    )
    return result.reflection, plan, trace


def test_two_single_paper_reads_before_first_decision():
    papers, selector = Papers(), Selector()
    decision, plan, trace = collect(papers, selector, cap=2)
    assert decision["action"] == "answer"
    assert [c[1] for c in papers.calls] == [{"paper_ids": ["p1"]}, {"paper_ids": ["p2"]}]
    assert all(c[2]["mode"] == "evidence_rerank" for c in papers.calls)
    assert len(selector.requests) == 1 and selector.requests[0][0] == []
    assert plan.budget.tool_calls == 2
    assert [s.meta["task_id"] for s in trace.stages if s.stage == "EvidenceTool"] == ["1", "2"]
    assert [t.selected for t in plan.tasks] == [["c1"], ["c2"]]
    assert all(not t.verified for t in plan.tasks)


def test_insufficient_tool_slots_report_the_unread_paper():
    papers, selector = Papers(), Selector()
    decision, plan, _ = collect(papers, selector, cap=1)
    assert decision["action"] == "partial_answer" and "Oak" in decision["missing_information"]
    assert len(papers.calls) == plan.budget.tool_calls == 1
    assert selector.requests[0][0] == [] and not plan.tasks[1].selected


def test_follow_up_prioritizes_the_other_paper_with_two_slots():
    papers = Papers()
    decision, plan, _ = collect(papers, Selector(), follow=True, cap=2)
    assert papers.calls[0] == ("c1", 0)
    assert papers.calls[1][1] == {"paper_ids": ["p2"]}
    assert plan.budget.tool_calls == 2 and decision["action"] == "answer"


def test_first_cited_followup_read_stays_in_scope():
    papers = Papers()
    decision, plan, _ = collect(papers, Selector(), follow=True, cap=3)
    assert papers.calls[0] == ("c1", 0)
    assert plan.budget.tool_calls == 3 and decision["action"] == "answer"
    assert set(decision["evidence_ids"]) == {"c1", "c2"}


def test_extra_model_tool_cannot_escape_plan_and_spends_remaining_budget():
    selector = Selector(
        {
            "name": "search_papers",
            "id": "extra",
            "input": {"query": "Pine", "filters": {"paper_ids": ["p3"]}},
        }
    )
    papers = Papers()
    _, plan, trace = collect(papers, selector, cap=3)
    assert len(papers.calls) == 2 and plan.budget.tool_calls == 3
    assert selector.requests[1][0] == []
    assert trace.stages[-2].status == "error"
    assert all("c3" not in t.acquired for t in plan.tasks)


def test_no_match_does_not_fall_back_to_the_entire_index():
    papers, selector = Papers((OTHER,)), Selector()
    decision, plan, _ = collect(papers, selector, follow=True)
    assert decision["action"] == "refuse" and plan.gaps()
    assert not papers.calls and not selector.requests


def test_partial_resolution_does_not_spend_unscoped_calls():
    papers = Papers((ONE, OTHER))
    decision, plan, _ = collect(papers, Selector())
    assert len(papers.calls) == 1 and papers.calls[0][1] == {"paper_ids": ["p1"]}
    assert decision["action"] == "partial_answer" and plan.tasks[1].paper_id is None


def test_out_of_scope_result_is_never_presented_to_model():
    papers = Papers()
    papers.search = lambda *a, **kw: [OTHER]
    decision, _, trace = collect(papers, Selector())
    assert decision["source"] == "evidence_error"
    assert all(s.status == "error" for s in trace.stages)
    assert not decision["evidence_ids"]


@pytest.mark.parametrize("link", ["correct", "numeric", "swapped", "boolean"])
def test_real_agent_separates_questions_and_checks_claim_owners(monkeypatch, link):
    query = "Maple training? Oak evaluation?"
    answer = "Maple samples [p1/c1].\n\nOak reports accuracy [p2/c2]."
    plan_rows = [
        {"target": "Maple", "question": "Maple training"},
        {"target": "Oak", "question": "Oak evaluation"},
    ]

    def stream(**req):
        if "Collect evidence" in req["system"]:
            yield from Selector().metered_stream("Evidence", **req)
            return
        stage = req["system"].split("Execute only the ")[1].split(" contract")[0]
        if stage == "Generate":
            assert "Task evidence:" in req["messages"][0]["content"]
        if stage == "Grounding" and "Answer units:" in req["messages"][0]["content"]:
            assert "eligible_task_ids" in req["messages"][0]["content"]
        ids = {
            "correct": ["1", "2"],
            "numeric": [1, 2],
            "swapped": ["2", "1"],
            "boolean": [True, 2],
        }
        result = {
            "Guardrails": json.dumps(allow_guard()),
            "NLU": json.dumps(nlu(query, paper_tasks=plan_rows)),
            "Generate": answer,
            "Grounding": json.dumps(
                {
                    "action": "answer",
                    "claims": [
                        {
                            "id": i,
                            "kind": "paper",
                            "supported": True,
                            "task_ids": [ids[link][i - 1]],
                        }
                        for i in [1, 2]
                    ],
                }
            ),
        }[stage]
        yield TextChunk(result)
        yield AssistantTurn(result, [], 12, 3)

    monkeypatch.setattr("pipeline.client.stream", stream)
    agent = ResearchPipeline.build({"model": "fixture"}, strategy="planned", searcher=Papers())
    state = AgentState()
    result = agent.run(query, state)
    if link in ("swapped", "boolean"):
        assert result.action == "refuse"
        assert not any(t["verified"] for t in result.trace.plan["tasks"])
        return
    assert result.action == "answer" and result.trace.status == "ok"
    tasks = result.trace.plan["tasks"]
    assert [t["verified"] for t in tasks] == [["c1"], ["c2"]]
    assert result.trace.plan["budget"]["model_calls"] == 5
    assert {f["paper_id"] for f in result.references} == {"p1", "p2"}


def test_title_repair_retains_numeric_and_identifier_checks():
    titles = ["Maple: Self-Feedback", "Oak"]
    query = "比较《Maple: Self-Feedback》和《Oak》在 2024 年的结果"
    translated = "Compare Maple and Oak results in 2024"
    assert "Self-Feedback" in with_quoted_titles(query, translated, titles)
    for changed in [translated + " in 2025", translated.replace("2024", "2025"), "", "比较"]:
        with pytest.raises(ValueError):
            with_quoted_titles(query, changed, titles)
    with pytest.raises(ValueError):
        with_quoted_titles(query, translated, [])
    with pytest.raises(ValueError):
        with_quoted_titles(query + " 对比 GPT", translated, titles)


def test_quoted_names_apply_to_planned_paper_qa_only():
    query = "比较《Maple: Self-Feedback》和《Oak: A survey》的贡献"
    raw = nlu(query, targets=[], sparse_query_en="Compare Maple and Oak contributions")

    def parse(planned, value):
        client = ScriptedClient({"NLU": [json.dumps(value)] * 2})
        return NLUStage(client, planning=planned).run(query, [], {})

    parsed = parse(True, raw)
    assert parsed["comparison_targets"] == ["Maple: Self-Feedback", "Oak: A survey"]
    assert "Self-Feedback" in parsed["sparse_query_en"] and parsed["parse_attempts"] == 1
    assert parse(False, raw)["intent"] == "clarification"
    missing = {**raw, "comparison_targets": ["Maple: Self-Feedback"]}
    assert parse(True, missing)["intent"] == "clarification"
    discovery = parse(True, {**raw, "request_type": "paper_discovery"})
    assert discovery["comparison_targets"] == [] and discovery["sparse_query_en"] == ""


def test_three_papers_do_not_starve_the_third_at_the_tool_limit():
    papers = Papers()
    decision, plan, _ = collect(papers, Selector(), targets=[*PAPERS, "Pine"], cap=3)
    assert [args[1]["paper_ids"] for args in papers.calls] == [["p1"], ["p2"], ["p3"]]
    assert len(plan.tasks) == 3 and decision["action"] == "answer"


def test_aliases_of_one_paper_dont_trigger_a_second_first_read():
    plan = make_plan("How was sampling used?", targets=["Maple", "p1"])
    assert [t.paper_id for t in plan.tasks] == ["p1"]
    assert not plan.multi_paper and not plan.searches()


def test_quoted_title_final_punctuation_is_not_part_of_the_method_name():
    titles = ["Maple: Feature Ranking", "Oak: Word-Level"]
    query = "比较《Maple: Feature Ranking》和《Oak: Word-Level》"
    english = "Compare Maple: Feature Ranking and Oak: Word-Level."
    assert with_quoted_titles(query, english, titles) == english[:-1]
    with pytest.raises(ValueError):
        with_quoted_titles(query + " 2020", english, titles)
    with pytest.raises(ValueError):
        with_quoted_titles(query, english, [])


def test_per_task_restores_only_the_titles_in_that_task():
    titles = ["Maple: Feature Ranking", "Oak: Word-Level"]
    raw = [
        {"target": titles[0], "question": "《Maple: Feature Ranking》的贡献"},
        {
            "target": titles[1],
            "question": "《Oak: Word-Level》的贡献",
            "sparse_query_en": "Oak contributions",
        },
    ]
    query = "《Maple: Feature Ranking》的贡献？《Oak: Word-Level》的贡献？"
    second = validate_tasks(raw, titles, query, [])[1]
    assert (
        "Oak: Word-Level" in second["sparse_query_en"] and "Maple" not in second["sparse_query_en"]
    )
    raw[1]["sparse_query_en"] = "Oak contributions 2024"
    with pytest.raises(ValueError):
        validate_tasks(raw, titles, query, [])
