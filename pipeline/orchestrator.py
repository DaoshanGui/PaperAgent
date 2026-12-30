"""Research-paper QA orchestration with bounded degradation."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeVar

from domain.contracts import CompletionClient, EventSink, RetrievalService
from domain.errors import InvalidData
from domain.execution import checkpoint
from domain.models import Citation, EvidenceChunk, ExecutionStatus, TurnResult, UserRequest
from pipeline.budget import BudgetedClient, TurnBudget
from pipeline.citations import bind_answer, render_references
from pipeline.client import NativeProviderClient
from pipeline.context_budget import DEFAULT_TOKENS, ContextBudget
from pipeline.discovery import CatalogueSearch
from pipeline.evidence import EvidenceRefinementResult, EvidenceStrategy
from pipeline.evidence_loop import LocalEvidenceLoop
from pipeline.generation import GenerateStage
from pipeline.memory import ResearchMemory, restore_session_memory
from pipeline.memory_stage import MemoryStage
from pipeline.planning import ResearchPlan
from pipeline.profile import generation_guidance
from pipeline.prompt_context import question_context
from pipeline.refinement import EvidenceRefiner, RerankStage, RetrieveStage
from pipeline.reflection import ReflectStage
from pipeline.routing import RequestRouter, resolve_profile
from pipeline.trace import Timer, TurnTrace, memory_diagnostics
from pipeline.understanding import GuardrailsStage, NLUStage
from pipeline.usage import summarize_usage
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.literature import ArxivSearch
from retrieval.result_cache import CachedSearcher

if TYPE_CHECKING:
    from agent import AgentState


STAGE_NAMES = (
    "Guardrails",
    "NLU",
    "Retrieve",
    "Rerank",
    "Reflect",
    "Generate",
    "Memory",
)
T = TypeVar("T")


@dataclass
class PipelineResult:
    """User-visible result plus the evidence and trace that produced it."""

    answer: str
    citations: list[str]
    intent: str
    action: str
    evidence: list[dict[str, Any]]
    trace: TurnTrace
    references: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] | None = None

    citation_instances: tuple[Citation, ...] = ()

    def as_turn(self) -> TurnResult:
        """Keep execution failures distinct from a valid refusal or clarification."""
        return TurnResult(
            ExecutionStatus(self.trace.status),
            self.action,
            self.intent,
            self.answer,
            tuple(EvidenceChunk.from_mapping(row) for row in self.evidence),
            self.citation_instances,
            self.trace.turn_id,
            self.usage,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": list(self.citations),
            "intent": self.intent,
            "action": self.action,
            "evidence": [dict(item) for item in self.evidence],
            "trace": self.trace.to_dict(),
            "references": self.references,
            "citation_instances": [asdict(c) for c in self.citation_instances],
            "usage": self.usage,
        }


@dataclass
class WorkingMemory:
    """Per-request context. Only a reviewed turn can change persistent memory."""

    trace: TurnTrace
    question: str
    history: list[dict[str, Any]]
    memory: ResearchMemory
    memory_error: str | None
    usage_start: int
    token_before: tuple[int, int]
    plan: ResearchPlan | None = None


@dataclass
class EvidenceDecision:
    nlu: dict[str, Any]
    reflection: dict[str, Any]
    evidence: list[dict[str, Any]]
    catalogue: list[dict[str, Any]] | None = None
    refinement: EvidenceRefinementResult | None = None

    def retrieval_state(self) -> dict[str, Any]:
        if self.refinement is not None:
            return {"needs_retrieval": True, **self.refinement.to_dict()}
        discovery = (
            self.nlu.get("request_type") == "paper_discovery"
            and self.reflection["action"] != "unsupported"
        )
        return {
            "needs_retrieval": discovery,
            **({"mode": "catalogue"} if discovery else {}),
            "initial_query": self.nlu["standalone_query"],
            "final_query": self.nlu["standalone_query"],
            "candidates": self.catalogue or [],
            "evidence": self.evidence,
            "attempts": [],
            "reflection": dict(self.reflection),
        }


class ResearchPipeline:
    """Run one research turn and commit a coherent update to ``AgentState``."""

    def __init__(
        self,
        config: Mapping[str, Any] | RetrievalConfig | None = None,
        *,
        client: CompletionClient | None = None,
        searcher: RetrievalService | None = None,
        literature: Any | None = None,
        paper_importer: Callable | None = None,
        strategy: str | None = None,
    ):
        self.runtime_config = dict(config or {}) if isinstance(config, Mapping) else {}
        self.config = (
            config if isinstance(config, RetrievalConfig) else RetrievalConfig.from_mapping(config)
        )
        chosen = (
            self.runtime_config.get("evidence_strategy", "tools") if strategy is None else strategy
        )
        self.strategy = EvidenceStrategy(chosen)
        self.context_budget = ContextBudget(
            self.runtime_config.get("context_budget_tokens", DEFAULT_TOKENS)
        )
        self.client = client
        self.budget = None
        if self.strategy is EvidenceStrategy.PLANNED:
            self.budget = TurnBudget(self.runtime_config.get("agent_budget", {}))
            client = BudgetedClient(client, self.budget)
        self.stage_client = client
        local_search = HybridSearcher
        if self.runtime_config.get("cache_search"):
            local_search = CachedSearcher.for_backend(local_search)
        scope = self.runtime_config.get("paper_scope")
        self.paper_scope = None
        if scope is not None:
            if not isinstance(scope, (list, tuple)) or not scope or not all(
                isinstance(item, str) and item.strip() for item in scope
            ):
                raise ValueError("Invalid paper scope")
            if searcher is not None:
                raise ValueError("A scoped request must use its own index reader")
            self.paper_scope = frozenset(scope)
            searcher = local_search(self.config, paper_ids=self.paper_scope)
        self.online_enabled = scope is None and self.runtime_config.get("online_enabled", False) is True
        self.literature = literature or ArxivSearch()
        self.paper_importer = paper_importer if scope is None else None
        self.profile_store = None
        self.searcher = searcher if searcher is not None else local_search(self.config)
        self.guardrails = GuardrailsStage(client, scoped=scope is not None)
        self.nlu = NLUStage(client, planning=self.budget is not None, scoped=scope is not None)
        self.refiner = None
        self.evidence_loop = None
        ranking = self.runtime_config.get("ranking", "hybrid_rerank")
        if self.strategy is EvidenceStrategy.LEGACY:
            if ranking != "hybrid_rerank":
                raise ValueError("Custom ranking requires tools or planned evidence collection")
            self.refiner = EvidenceRefiner(
                RetrieveStage(self.searcher),
                RerankStage(self.searcher),
                ReflectStage(client),
                top_k=self.config.result_top_k,
                max_second_retrievals=self.config.max_second_retrievals,
            )
        else:
            self.evidence_loop = LocalEvidenceLoop(self.searcher, client, ranking=ranking)
        self.generate = GenerateStage(client)
        self.memory_stage = MemoryStage(client)
        self.on_event = None

    def set_event_handler(self, handler: EventSink) -> None:
        """Send public progress and answer deltas to an optional UI subscriber."""
        self.on_event = handler
        if self.refiner:
            self.refiner.on_event = handler
        if isinstance(self.client, NativeProviderClient):
            self.client.on_event = handler

    def _paper_titles(self):
        # Active focus contains only the latest papers. The corpus registry resolves
        # older paper IDs still retained in historical facts and summaries.
        titles = {}
        if self.config.papers_meta_path.exists():
            titles = {
                paper["paper_id"]: paper["title"]
                for line in self.config.papers_meta_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                for paper in [json.loads(line)]
                if (self.paper_scope is None or paper["paper_id"] in self.paper_scope)
                and paper["paper_id"] not in self.config.excluded_paper_ids
            }
        return titles

    def _question_context(self, user_message, history, nlu, memory):
        titles = self._paper_titles() if nlu.get("intent") == "follow_up" else {}
        return self.context_budget.downstream(
            question_context(user_message, history, nlu=nlu, memory=memory, paper_titles=titles)
        )

    def _emit(self, kind, **data):
        if self.on_event is not None:
            self.on_event({"type": kind, **data})

    @classmethod
    def build(cls, config, *, client=None, searcher=None, strategy=None):
        """Common composition point for Web, CLI and evaluation. Injection never picks a strategy."""
        if client is None:
            client = NativeProviderClient(config)
        return cls(config, client=client, searcher=searcher, strategy=strategy)

    @classmethod
    def with_native_provider(cls, config, *, searcher=None) -> ResearchPipeline:
        """Compatibility alias for callers that supply only provider configuration."""
        return cls.build(config, searcher=searcher)

    def _execute(
        self,
        trace: TurnTrace,
        name: str,
        stage_input: Any,
        operation: Callable[[], T],
        fallback: T,
        **metadata: Any,
    ) -> T:
        checkpoint()
        messages = {
            "Guardrails": "正在理解问题范围",
            "NLU": "正在整理问题和上下文",
            "Generate": "正在组织回答",
            "Memory": "正在更新会话记忆",
        }
        if name in messages:
            self._emit("progress", message=messages[name])
        timer = Timer()
        try:
            with timer:
                output = operation()
        except Exception as exc:  # noqa: BLE001 - stage boundary must degrade safely
            checkpoint()
            error = f"{type(exc).__name__}: {exc}"
            trace.record(
                name,
                stage_input,
                memory_diagnostics(fallback) if name == "Memory" else fallback,
                timer.elapsed_ms,
                status="error",
                error=error,
                started_at=timer.started_at,
                ended_at=timer.ended_at,
                **metadata,
            )
            return fallback
        status = (
            "degraded"
            if isinstance(output, Mapping)
            and (output.get("source") == "safe_fallback" or output.get("fallback") is True)
            else "ok"
        )
        trace.record(
            name,
            stage_input,
            memory_diagnostics(output) if name == "Memory" else output,
            timer.elapsed_ms,
            status=status,
            started_at=timer.started_at,
            ended_at=timer.ended_at,
            **metadata,
        )
        return output

    def execute(self, request: UserRequest, state: AgentState) -> TurnResult:
        if request.online_enabled != self.online_enabled:
            raise InvalidData("Request and pipeline online settings differ")
        return self.run(request.text, state).as_turn()

    def _collect(self, nlu, context, prior_citations, trace, plan):
        if self.evidence_loop is not None:
            return self.evidence_loop.run(
                nlu, context, prior_citations, trace, self._emit, plan=plan
            )
        assert self.refiner is not None
        return self.refiner.collect(
            trace, nlu["standalone_query"], nlu.get("sparse_query_en") or None, context=context
        )

    @staticmethod
    def _record_recovery(state: AgentState, trace: TurnTrace, memory_error: str | None) -> None:
        stage = trace.stages[-1]
        if state.memory_recovery is not None:
            stage.meta["snapshot_recovery"] = state.memory_recovery
            state.memory_recovery = None
        if memory_error is not None:
            stage.error = f"Invalid research memory was reset: {memory_error}"
            stage.meta["recovered_from_invalid_state"] = True
            state.unreadable_research_memory = state.research_memory
        if stage.status == "ok":
            stage.status = "degraded"

    def run(self, user_message: str, state: AgentState) -> PipelineResult:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        if self.budget:
            self.budget.reset()
        trace = TurnTrace(state.turn_count, user_message, strategy=self.strategy.value)
        user_message, profile, focus, local_answer = resolve_profile(
            user_message, self.profile_store, trace
        )
        memory, memory_error = restore_session_memory(state.research_memory, state.memory_mode)
        if local_answer is not None:
            recovering = memory_error is not None or state.memory_recovery is not None
            if recovering:
                trace.record("Memory", {}, memory_diagnostics(memory.to_dict()), 0.0)
                self._record_recovery(state, trace, memory_error)
                state.research_memory = memory.to_dict()
            trace.finish("degraded" if recovering else "ok")
            state.turn_count += 1
            state.turn_traces.append(trace)
            return PipelineResult(
                local_answer, [], "meta", "answer", [], trace, usage=summarize_usage([])
            )

        usage_start = len(getattr(self.client, "usage_calls", []))
        token_before = (
            int(getattr(self.client, "input_tokens", 0) or 0),
            int(getattr(self.client, "output_tokens", 0) or 0),
        )

        view = self.context_budget.select(
            state.messages,
            memory,
            query=user_message,
            focus=focus,
            titles=self._paper_titles() if memory.verified_facts or memory.summary else {},
        )
        trace.context_usage = view.usage
        history, memory_context = view.history, view.memory
        turn = WorkingMemory(
            trace, user_message, history, memory, memory_error, usage_start, token_before
        )
        router = RequestRouter(
            self.guardrails, self.nlu, self.online_enabled, self.paper_importer is not None,
            entity_rows=(lambda: self.searcher.chunks.values()) if self.budget else None,
            scoped=self.paper_scope is not None,
        )
        route = router.route(user_message, history, memory_context, trace, self._execute)
        nlu = route.nlu
        turn.plan = ResearchPlan.build(nlu, route.kind, self.budget) if self.budget else None
        evidence = []
        catalogue = None
        refinement = None
        if route.kind == "catalogue":
            discovery = CatalogueSearch(
                self.stage_client,
                self.searcher,
                self.literature,
                self._emit,
                self._execute,
                self.budget,
            )
            catalogue, evidence, reflection = discovery.run(user_message, nlu, trace)
        elif route.kind == "evidence":
            context = self._question_context(user_message, history, nlu, memory_context)
            refinement = self._collect(nlu, context, state.citations, trace, turn.plan)
            evidence, reflection = refinement.evidence, refinement.reflection
        else:
            reflection = route.decision

        decision = EvidenceDecision(nlu, reflection, evidence, catalogue, refinement)
        generated = self._generate(turn, decision, memory_context, profile, focus)
        return self._commit(state, turn, decision, generated)

    def _import(self, targets):
        if self.budget:
            self.budget.take_tool()
        return self.paper_importer(targets)

    def _generate(self, turn, decision, memory_context, profile, focus):
        trace, user_message, history = turn.trace, turn.question, turn.history
        nlu, reflection = decision.nlu, decision.reflection
        evidence, catalogue = decision.evidence, decision.catalogue
        generated_fallback = {
            "answer": "本轮回答生成或校验失败，请用 /trace 查看原因。",
            "citations": [],
            "citation_validation": {"valid": False, "errors": ["Generate failed"]},
            "source": "safe_fallback",
            "fallback": True,
        }
        generated: dict[str, Any] = self._execute(
            trace,
            "Generate",
            {
                "user_message": user_message,
                "nlu": nlu,
                "reflection": reflection,
                "evidence_ids": [item["chunk_id"] for item in evidence],
            },
            lambda: self.generate.run(
                user_message,
                nlu,
                reflection,
                evidence,
                history=history,
                context=self._question_context(user_message, history, nlu, memory_context),
                profile_guidance=generation_guidance(profile, user_message, focus=focus),
            ),
            generated_fallback,
        )
        if (
            self.online_enabled
            and nlu.get("request", {}).get("import_requested")
            and reflection.get("source") == "catalogue"
            and reflection["action"] == "answer"
        ):
            selected = {m["paper_id"] for m in reflection["matches"]}
            targets = [paper for paper in catalogue if paper["paper_id"] in selected]
            imported = self._execute(
                trace,
                "Import",
                {"titles": [p["title"] for p in targets]},
                lambda: self._import(targets),
                {"message": "自动导入未完成，请查看终端日志。", "status": "error"},
            )
            generated["answer"] += "\n\n" + imported["message"]
            if imported.get("status") == "error":
                trace.stages[-1].status = "error"

        return generated

    def _commit(
        self,
        state: AgentState,
        turn: WorkingMemory,
        decision: EvidenceDecision,
        generated: dict[str, Any],
    ) -> PipelineResult:
        plan = turn.plan
        trace, user_message, history = turn.trace, turn.question, turn.history
        nlu, evidence = decision.nlu, decision.evidence
        memory, memory_error = turn.memory, turn.memory_error
        token_before, usage_start = turn.token_before, turn.usage_start
        final_action = "refuse" if generated.get("fallback") else decision.reflection["action"]
        grounding = bind_answer(generated["answer"], generated.get("grounding_validation"))
        if plan:
            plan.verify(grounding)
            rejection = None
            if plan.budget.stopped_by:
                rejection = "本轮已达到执行预算，未能完成证据核验。"
                generated["fallback"] = True
            elif plan.tasks and final_action in {"answer", "partial_answer"}:
                if not any(t.verified for t in plan.tasks):
                    rejection = "现有论文原文不足以支持所问结论。"
                elif (
                    plan.gaps()
                    or generated.get("grounding_validation", {}).get("action") == "partial_answer"
                ):
                    final_action = "partial_answer"
            if rejection:
                final_action = "refuse"
                generated.update(answer=rejection, citations=[])
                grounding = bind_answer(rejection)
            if plan.gaps():
                note = "\n\n尚未获得充分支持的问题包括" + "、".join(plan.gaps()) + "。"
                generated["answer"] += note
                grounding = replace(grounding, body=grounding.body + note)
        reflection = {**decision.reflection, "action": final_action}
        memory_value = self._execute(
            trace,
            "Memory",
            {"mode": memory.mode, "citations": generated.get("citations", [])},
            lambda: self.memory_stage.commit(
                memory,
                user_message=user_message,
                nlu=nlu,
                evidence=evidence,
                citations=generated.get("citations", []),
                claims=grounding.claims,
                reflect=reflection,
                traceable_context=history,
                turn_number=state.turn_count + 1,
            ),
            memory.to_dict(),
        )
        if memory_error is not None or state.memory_recovery is not None:
            self._record_recovery(state, trace, memory_error)

        display_answer, references = render_references(
            grounding,
            evidence,
            self.config.papers_meta_path,
        )
        generated["display_answer"] = display_answer
        generated["references"] = references
        citations = list(generated.get("citations", []))
        state.semantic_state = dict(nlu)
        state.retrieval_state = decision.retrieval_state()
        state.citations = citations
        state.research_memory = memory_value
        state.memory_mode = memory.mode
        trace.message_ids = [len(state.messages) + 1, len(state.messages) + 2]
        state.messages.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": display_answer},
            ]
        )
        state.turn_count += 1
        state.total_input_tokens += max(
            0, int(getattr(self.client, "input_tokens", 0) or 0) - token_before[0]
        )
        state.total_output_tokens += max(
            0, int(getattr(self.client, "output_tokens", 0) or 0) - token_before[1]
        )
        if plan:
            trace.plan = plan.receipt()
            if plan.budget.stopped_by:
                trace.record(
                    "Budget",
                    {},
                    plan.budget.receipt(),
                    0,
                    status="degraded",
                    error=f"Reached {plan.budget.stopped_by}",
                )
        final_status = (
            "degraded"
            if any(stage.status not in {"ok", "skipped"} for stage in trace.stages)
            else "ok"
        )
        trace.finish(final_status)
        self._emit("answer_replace", text=generated["answer"])
        state.turn_traces.append(trace)
        return PipelineResult(
            answer=display_answer,
            citations=citations,
            intent=nlu["intent"],
            action=final_action,
            evidence=evidence,
            trace=trace,
            references=references,
            citation_instances=grounding.citations,
            usage=summarize_usage(self.client.usage_calls[usage_start:])
            if hasattr(self.client, "usage_calls")
            else None,
        )
