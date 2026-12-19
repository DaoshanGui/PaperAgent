"""Exercise the same provider boundary for direct, Web and evaluation turns."""

import json
from types import SimpleNamespace

import pytest

from agent import AgentState
from eval.execution import execution_record
from pipeline.client import NativeProviderClient
from pipeline.orchestrator import ResearchPipeline
from providers import AssistantTurn, TextChunk
from tests.support import EVIDENCE, allow_guard, general_nlu, supported_audit
from web.streaming import LiveJob

QUESTION = "Compare Paper One and Paper Two"
SECOND = {**EVIDENCE, "paper_id": "p2", "chunk_id": "c2", "title": "Paper Two"}


class Papers:
    config = SimpleNamespace(result_top_k=5)

    def __init__(self, rows):
        self.chunks = {row["chunk_id"]: row for row in rows}
        self.calls = 0

    def search(self, query, top_k, *, filters, **kwargs):
        self.calls += 1
        scope = filters.get("paper_ids")
        return [c for c in self.chunks.values() if not scope or c["paper_id"] in scope][:top_k]

    def candidates(self, *args, **kwargs):
        self.calls += 1
        return list(self.chunks.values())

    def rerank_candidates(self, query, candidates, top_k):
        return candidates[:top_k]


def provider(
    monkeypatch,
    query=QUESTION,
    rows=(EVIDENCE,),
    *,
    targets=("Paper One", "Paper Two"),
    references=(),
    general=False,
    selected=None,
    repeat=1,
    coverage=None,
    audit=None,
):
    calls = []
    ids = [row["chunk_id"] for row in rows] if selected is None else selected
    answer = "\n\n".join(
        f"{r['title']} supported [{r['paper_id']}/{r['chunk_id']}]"
        for r in rows
        if r["chunk_id"] in ids
    )
    nlu = {
        **general_nlu(query),
        "comparison_targets": list(targets),
        "resolved_references": list(references),
        "knowledge_mode": "general" if general else "paper",
        "needs_retrieval": not general,
    }
    decision = {
        "sufficient": True,
        "action": "answer",
        "evidence_ids": ids,
        "reason": "done",
        "rewritten_query": "",
        "missing_information": "",
    }
    if coverage is not None:
        decision["coverage"] = coverage

    def stream(**request):
        if "Collect evidence" in request["system"]:
            calls.append("Evidence")
            n = sum(m["role"] == "tool" for m in request["messages"])
            if n < repeat and request["tool_schemas"]:
                yield AssistantTurn(
                    "", [{"name": "search_papers", "id": str(n), "input": {"query": query}}], 30, 4
                )
            else:
                yield AssistantTurn(json.dumps(decision), [], 30, 5)
            return
        stage = request["system"].split("Execute only the ")[1].split(" contract")[0]
        calls.append(stage)
        text = {
            "Guardrails": json.dumps(allow_guard()),
            "NLU": json.dumps(nlu),
            "Generate": "General explanation" if general else answer,
            "Reflect": json.dumps(decision),
            "Grounding": audit or supported_audit(answer),
        }[stage]
        yield TextChunk(text)
        yield AssistantTurn(text, [], 25, 6)

    monkeypatch.setattr("pipeline.client.stream", stream)
    return calls


def test_direct_native_injection_uses_production_tools(monkeypatch):
    calls = provider(monkeypatch)
    result = ResearchPipeline(
        client=NativeProviderClient({"model": "fixture"}), searcher=Papers([EVIDENCE])
    ).run(QUESTION, AgentState())
    assert execution_record(result.trace)["evidence_strategy"] == "LocalEvidenceLoop"
    assert "Evidence" in calls and "Reflect" not in calls


def test_no_implicit_fallback_when_strategy_invalid():
    with pytest.raises(ValueError):
        ResearchPipeline({"evidence_strategy": "typo"})


def test_draft_cannot_overwrite_an_approved_answer():
    live = LiveJob()
    live.publish({"type": "answer_delta", "text": "pending"})
    assert live.snapshot()["answer_state"] == "draft"
    live.publish({"type": "answer_replace", "text": "confirmed"})
    live.publish({"type": "answer_delta", "text": "late"})
    assert live.snapshot()["answer_state"] == "final"
    assert "late" not in live.snapshot()["answer_html"]


def run_agent(strategy="planned", *, rows=(EVIDENCE,), query=QUESTION, limits=None):
    config = {"model": "fixture", "evidence_strategy": strategy, "agent_budget": limits or {}}
    return ResearchPipeline.build(config, searcher=Papers(rows)).run(query, AgentState())


@pytest.mark.parametrize("strategy", ["tools", "planned"])
def test_general_answer_does_not_plan_with_an_extra_call(strategy, monkeypatch):
    calls = provider(monkeypatch, "Explain a concept", targets=(), general=True)
    result = run_agent(strategy, query="Explain a concept")
    assert result.action == "answer"
    assert calls == ["Guardrails", "NLU", "Generate"]
    if strategy == "planned":
        assert result.trace.plan["budget"]["max_tool_calls"] == 0


def test_plan_distinguishes_acquired_selected_and_audited(monkeypatch):
    calls = provider(monkeypatch, rows=(EVIDENCE, SECOND), selected=["c1"])
    result = run_agent(rows=(EVIDENCE, SECOND))
    assert result.action == "partial_answer"
    assert "Paper Two" in result.answer
    assert calls == ["Guardrails", "NLU", "Evidence", "Evidence", "Generate", "Grounding"]
    one, two = result.trace.plan["tasks"]
    assert one["verified"] == ["c1"]
    assert two["acquired"] == ["c2"] and two["selected"] == two["verified"] == []
    assert result.trace.plan["budget"]["max_tool_calls"] == 10
    assert execution_record(result.trace)["evidence_strategy"] == "PlannedEvidenceLoop"


def test_resolved_papers_are_tracked_even_when_comparison_targets_are_omitted(monkeypatch):
    query = QUESTION + " on accuracy"
    rows = (EVIDENCE, SECOND)
    provider(
        monkeypatch,
        query,
        rows=rows,
        targets=(),
        references=("Paper One", "Paper Two", "accuracy"),
        selected=["c1"],
    )
    result = run_agent(query=query, rows=rows)
    assert result.action == "partial_answer"
    assert [t["paper_id"] for t in result.trace.plan["tasks"]] == ["p1", "p2"]
    assert "Paper Two" in result.answer


def test_specific_missing_facts_survive_planned_paper_gaps():
    from pipeline.budget import TurnBudget
    from pipeline.planning import ResearchPlan

    plan = ResearchPlan.build(
        {"standalone_query": QUESTION, "comparison_targets": ["Paper One", "Paper Two"]},
        "evidence",
        TurnBudget({}),
    )
    plan.resolve([EVIDENCE, SECOND])
    plan.observe("search_papers", [EVIDENCE])
    result = plan.select(
        {
            "action": "partial_answer",
            "evidence_ids": ["c1"],
            "missing_information": "validation accuracy",
            "answerable_information": "training loss",
        },
        None,
    )
    assert result["answerable_information"] == "training loss"
    assert "validation accuracy" in result["missing_information"]
    assert "Paper Two" in result["missing_information"]


def test_planned_single_paper_limits_repeated_tools(monkeypatch):
    calls = provider(monkeypatch, "Paper One", targets=(), repeat=8)
    result = run_agent(query="Paper One")
    assert result.action == "answer"
    assert result.trace.plan["budget"]["tool_calls"] == 3
    assert calls.count("Evidence") == 4
    assert all("c1" in item["acquired"] for item in result.trace.plan["tasks"])


def test_multi_question_requires_individual_support(monkeypatch):
    query = "How is training done? Which metric is reported?"
    provider(monkeypatch, query, targets=(), coverage={"1": ["c1"]})
    result = run_agent(query=query)
    assert result.action == "partial_answer"
    assert "Which metric" in result.answer
    assert result.trace.plan["budget"]["max_tool_calls"] == 6
    assert result.trace.plan["tasks"][1]["verified"] == []


def test_wrong_paper_cannot_fill_another_papers_gap(monkeypatch):
    provider(monkeypatch, coverage={"1": ["c1"], "2": ["c1"]})
    result = run_agent()
    assert result.action == "refuse" and result.trace.status == "degraded"
    assert result.citations == []


@pytest.mark.parametrize(
    ("limits", "expected"),
    [
        ({"max_input_tokens": 1}, 0),
        ({"max_model_calls": 2}, 2),
        ({"max_model_calls": 5}, 5),
        ({"max_tool_calls": 0}, 2),
    ],
)
def test_budget_exhaustion_is_visible_and_never_an_audited_answer(monkeypatch, limits, expected):
    calls = provider(monkeypatch)
    result = run_agent(limits=limits)
    assert len(calls) == expected
    assert result.trace.status == "degraded" and result.action == "refuse"
    assert result.trace.plan["budget"]["stopped_by"] == next(iter(limits))
    assert not result.citations and "预算" in result.answer


@pytest.mark.parametrize("adapter", ["rebuild", "long_memory"])
def test_evaluation_cache_replays_the_real_tool_protocol(adapter, monkeypatch, tmp_path):
    from eval import run_long_memory, run_rebuild

    def client():
        if adapter == "long_memory":
            return run_long_memory.CachedClient(
                {"model": "fixture", "api_key": "private"}, tmp_path
            )
        return run_rebuild.CachedClient(tmp_path)

    calls = provider(monkeypatch)
    for i in range(2):
        model = client()
        result = ResearchPipeline.build({}, client=model, searcher=Papers([EVIDENCE])).run(
            QUESTION, AgentState()
        )
        assert result.trace.status == "ok" and result.citations == ["c1"]
        assert execution_record(result.trace)["evidence_strategy"] == "LocalEvidenceLoop"
        assert model.input_tokens == 160
        assert len(calls) == 6
    assert all("private" not in p.read_text() for p in tmp_path.glob("*.json"))


def test_one_audited_fact_cannot_fill_two_gaps_by_reusing_the_chunk(monkeypatch):
    query = "How is training done? Which metric is reported?"
    audit = json.dumps(
        {
            "action": "partial_answer",
            "claims": [{"id": 1, "kind": "paper", "supported": True, "task_ids": ["1"]}],
        }
    )
    provider(monkeypatch, query, targets=(), coverage={"1": ["c1"], "2": ["c1"]}, audit=audit)
    result = run_agent(query=query)
    assert result.action == "partial_answer"
    assert result.trace.plan["gaps"] == ["Which metric is reported"]
    assert result.trace.plan["tasks"][1]["verified"] == []


def test_no_supported_task_means_no_draft_or_memory(monkeypatch):
    audit = json.dumps(
        {"action": "partial_answer", "claims": [{"id": 1, "kind": "limitation", "supported": True}]}
    )
    provider(monkeypatch, audit=audit)
    state = AgentState()
    result = ResearchPipeline.build(
        {"model": "fixture"}, strategy="planned", searcher=Papers([EVIDENCE])
    ).run(QUESTION, state)
    assert result.action == "refuse" and not result.citations and not result.references
    assert "Paper One supported" not in result.answer and not state.research_memory["facts"]


def test_deadline_and_usage_cover_all_turns_and_reset(monkeypatch):
    from pipeline.budget import BudgetExceeded, TurnBudget

    time = [10.0]
    budget = TurnBudget({"max_seconds": 2}, clock=lambda: time[0])
    budget.reserve("A short prompt")
    time[0] += 2
    with pytest.raises(BudgetExceeded, match="max_seconds"):
        budget.take_tool()
    budget.reset()
    assert not budget.stopped_by and budget.tool_calls == budget.model_calls == 0
    provider(monkeypatch)
    pipeline = ResearchPipeline.build(
        {"model": "fixture"}, strategy="planned", searcher=Papers([EVIDENCE])
    )
    receipts = [pipeline.run(QUESTION, AgentState()).trace.plan["budget"] for _ in range(2)]
    assert all(r["input_tokens"] == 160 and r["model_calls"] == 6 for r in receipts)


def test_same_question_and_strategy_have_same_web_and_evaluation_path(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from eval.run_evaluation import run_e2e
    from pipeline.trace import TurnTrace
    from retrieval.config import RetrievalConfig
    from tests.support import WEB_HEADERS, wait_web_job
    from web.app import create_app

    provider(monkeypatch)
    config = {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    searcher = Papers([EVIDENCE])
    row = {
        "id": "paired",
        "intent": "new_search",
        "query": QUESTION,
        "history": [],
        "ground_truth_chunk_ids": ["c1"],
        "needs_retrieval": True,
        "expected_action": "answer",
    }
    (tmp_path / "E.jsonl").write_text(json.dumps(row) + "\n")
    (saved,) = run_e2e(
        config,
        RetrievalConfig.from_mapping(config),
        NativeProviderClient(config),
        tmp_path,
        searcher=searcher,
    )
    assert saved["status"] == "ok" and saved["grounding_passed"] and saved["citation_valid"]
    monkeypatch.setattr("web.app.has_api_key", lambda _: True)
    monkeypatch.setattr("pipeline.orchestrator.HybridSearcher", lambda _: searcher)
    with TestClient(create_app(config, tmp_path / "workspace"), headers=WEB_HEADERS) as web:
        sid = web.post("/api/sessions").json()["id"]
        job = wait_web_job(
            web, web.post(f"/api/sessions/{sid}/messages", json={"question": QUESTION}).json()
        )
        assert job["status"] == "completed"
        assert job["result"]["usage"]["call_count"] == saved["model_calls"] == 6
        assert "c1" not in json.dumps(job["result"]["references"])
        with web.app.state.workspace.store.connect() as db:
            trace = db.execute(
                "SELECT trace FROM job_traces WHERE job_id=?", (job["id"],)
            ).fetchone()[0]
        observed = execution_record(TurnTrace.from_dict(json.loads(trace)))
        assert observed["evidence_strategy"] == saved["evidence_strategy"] == "LocalEvidenceLoop"
        assert observed["tool_calls"] == saved["tool_calls"] == ["search_papers"]


def test_paired_offline_suite_keeps_metrics_and_cost_missing_without_provider():
    from eval.agent_fixtures import fixture_cases
    from eval.compare_agents import run_pair, summarize

    rows = list(run_pair(fixture_cases(), {"model": "scripted"}))
    assert len(rows) == 15 and all(r["status"] == "ok" for r in rows)
    for strategy in ("tools", "legacy", "planned"):
        group = [r for r in rows if r["strategy"] == strategy]
        assert len({r["id"] for r in group}) == 5
        assert all(r["configured_strategy"] == strategy for r in group)
        summary = summarize(group)
        assert summary["estimated_cost"] is None and summary["input_tokens"] is None
        assert summary["latency_ms_p95"] >= summary["latency_ms_p50"] >= 0
    missing = {r["strategy"]: r["predicted_action"] for r in rows if r["id"] == "missing"}
    assert missing == {"tools": "answer", "legacy": "answer", "planned": "partial_answer"}


def test_discovery_cannot_issue_a_network_tool_after_budget_exhaustion(tmp_path):
    from tests.test_online_literature import Literature, model

    literature = Literature()
    runtime = {
        "online_enabled": True,
        "retrieval": {"corpus_dir": str(tmp_path)},
        "agent_budget": {"max_tool_calls": 0},
    }
    agent = ResearchPipeline(runtime, client=model(), literature=literature, strategy="planned")
    result = agent.run("再从网上找两篇相关文献", AgentState())
    assert not literature.calls
    assert (
        result.action == "refuse" and result.trace.plan["budget"]["stopped_by"] == "max_tool_calls"
    )


def test_interrupted_stream_drops_the_unapproved_draft():
    job = LiveJob()
    job.publish({"type": "answer_delta", "text": "unverified"})
    job.finish()
    assert job.snapshot()["answer_state"] == "interrupted"
    assert not job.snapshot()["answer_html"]


def test_legacy_strategy_is_only_constructed_for_explicit_experiments(monkeypatch):
    provider(monkeypatch)
    live = ResearchPipeline.build({"model": "fixture"}, searcher=Papers([EVIDENCE]))
    assert live.evidence_loop and live.refiner is None
    baseline = ResearchPipeline.build(
        {"model": "fixture"}, strategy="legacy", searcher=Papers([EVIDENCE])
    )
    assert baseline.refiner and baseline.evidence_loop is None


def test_forged_strategy_is_not_a_success(monkeypatch):
    provider(monkeypatch)
    result = run_agent("tools")
    result.trace.strategy = "legacy"
    assert execution_record(result.trace)["status"] == "failed"
