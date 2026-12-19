"""Research-paper QA orchestration with bounded degradation."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from domain.contracts import CompletionClient, EventSink, RetrievalService
from domain.errors import InvalidData
from domain.models import Citation, EvidenceChunk, ExecutionStatus, TurnResult, UserRequest
from pipeline.citations import bind_answer, render_references
from pipeline.client import NativeProviderClient
from pipeline.discovery import select_papers
from pipeline.evidence import EvidenceRefinementResult
from pipeline.generation import GenerateStage
from pipeline.memory import ResearchMemory, restore_session_memory
from pipeline.memory_stage import MemoryStage
from pipeline.profile import generation_guidance
from pipeline.prompt_context import question_context
from pipeline.refinement import EvidenceRefiner, RerankStage, RetrieveStage
from pipeline.reflection import ReflectStage
from pipeline.routing import RequestRouter, resolve_profile
from pipeline.trace import Timer, TurnTrace
from pipeline.understanding import GuardrailsStage, NLUStage
from pipeline.usage import summarize_usage
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.literature import ArxivSearch, paper_key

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
class PreparedTurn:
    trace: TurnTrace
    question: str
    history: list[dict[str, Any]]
    memory: ResearchMemory
    memory_error: str | None
    usage_start: int
    token_before: tuple[int, int]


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
    ):
        self.runtime_config = dict(config or {}) if isinstance(config, Mapping) else {}
        self.config = (
            config if isinstance(config, RetrievalConfig) else RetrievalConfig.from_mapping(config)
        )
        self.client = client
        self.online_enabled = self.runtime_config.get("online_enabled", False) is True
        self.literature = literature or ArxivSearch()
        self.paper_importer = paper_importer
        self.profile_store = None
        self.searcher = searcher if searcher is not None else HybridSearcher(self.config)
        retrieve = RetrieveStage(self.searcher)
        rerank = RerankStage(self.searcher)
        reflect = ReflectStage(client)
        self.guardrails = GuardrailsStage(client)
        self.nlu = NLUStage(client)
        self.refiner = EvidenceRefiner(
            retrieve,
            rerank,
            reflect,
            top_k=self.config.result_top_k,
            max_second_retrievals=self.config.max_second_retrievals,
        )
        self.evidence_loop = None
        self.generate = GenerateStage(client)
        self.memory_stage = MemoryStage(client)
        self.on_event = None

    def set_event_handler(self, handler: EventSink) -> None:
        """Send public progress and answer deltas to an optional UI subscriber."""
        self.on_event = handler
        self.refiner.on_event = handler
        if isinstance(self.client, NativeProviderClient):
            self.client.on_event = handler

    def _question_context(self, user_message, history, nlu, memory):
        # Active focus contains only the latest papers. The corpus registry resolves
        # older paper IDs still retained in historical facts and summaries.
        titles = {}
        if nlu.get("intent") == "follow_up" and self.config.papers_meta_path.exists():
            titles = {
                paper["paper_id"]: paper["title"]
                for line in self.config.papers_meta_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                for paper in [json.loads(line)]
            }
        return question_context(user_message, history, nlu=nlu, memory=memory, paper_titles=titles)

    def _emit(self, kind, **data):
        if self.on_event is not None:
            self.on_event({"type": kind, **data})

    @classmethod
    def with_native_provider(
        cls,
        config: Mapping[str, Any],
        *,
        searcher: Any | None = None,
    ) -> ResearchPipeline:
        """Build the production pipeline against the inherited Provider registry."""
        from pipeline.evidence_loop import LocalEvidenceLoop

        client = NativeProviderClient(config)
        pipeline = cls(config, client=client, searcher=searcher)
        pipeline.evidence_loop = LocalEvidenceLoop(pipeline.searcher, client)
        return pipeline

    def _execute(
        self,
        trace: TurnTrace,
        name: str,
        stage_input: Any,
        operation: Callable[[], T],
        fallback: T,
        **metadata: Any,
    ) -> T:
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
            error = f"{type(exc).__name__}: {exc}"
            trace.record(
                name,
                stage_input,
                fallback,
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
            output,
            timer.elapsed_ms,
            status=status,
            started_at=timer.started_at,
            ended_at=timer.ended_at,
            **metadata,
        )
        return output

    @staticmethod
    def _mark_refinement_degradation(trace: TurnTrace, start: int) -> None:
        for stage in trace.stages[start:]:
            if (
                stage.status == "ok"
                and isinstance(stage.output, Mapping)
                and stage.output.get("source") == "safe_fallback"
            ):
                stage.status = "degraded"

    @staticmethod
    def _finish_failed_refinement_trace(
        trace: TurnTrace,
        start: int,
        result: EvidenceRefinementResult,
    ) -> None:
        if not result.attempts or result.attempts[-1].status != "error":
            return
        attempt = result.attempts[-1]
        present = {
            stage.stage
            for stage in trace.stages[start:]
            if stage.meta.get("attempt") == attempt.attempt
        }
        reason = attempt.error or "evidence refinement failed"
        for name in ("Retrieve", "Rerank", "Reflect"):
            if name not in present:
                trace.skip(name, reason).meta["attempt"] = attempt.attempt

    def _refine(
        self,
        trace: TurnTrace,
        query: str,
        sparse_query: str | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> EvidenceRefinementResult:
        start = len(trace.stages)
        result = self.refiner.run(query, trace=trace, sparse_query=sparse_query, context=context)
        self._finish_failed_refinement_trace(trace, start, result)
        self._mark_refinement_degradation(trace, start)
        return result

    def execute(self, request: UserRequest, state: AgentState) -> TurnResult:
        if request.online_enabled != self.online_enabled:
            raise InvalidData("Request and pipeline online settings differ")
        return self.run(request.text, state).as_turn()

    def _catalogue(self, user_message, nlu, trace):
        source, request = nlu["effective_source"], nlu["request"]
        where = {"local": "本地论文库", "web": "arXiv", "both": "本地论文库和 arXiv"}[source]
        count = request.get("result_count")
        target = f"{count} 篇相关论文" if count else "相关论文"
        plan = f"我会先在{where}查找，按标题和摘要筛选{target}"
        plan += (
            "，再下载原文并加入论文库。" if request.get("import_requested") else "，然后列出结果。"
        )
        self._emit("acknowledgement", text=plan)
        catalogue = self._execute(
            trace,
            "Retrieve",
            {
                "query": nlu["standalone_query"],
                "excluded_titles": nlu["excluded_titles"],
                "mode": "catalogue",
                "search_source": source,
                "web_query": nlu["web_query"],
            },
            lambda: self._discover(nlu, source),
            None,
        )
        trace.skip("Rerank", "按论文目录判断相关性，不使用段落前五名筛选")
        if catalogue is not None:
            self._emit("progress", message=f"找到 {len(catalogue)} 篇候选论文，正在筛选相关性")
        reflection = self._execute(
            trace,
            "Reflect",
            {"query": nlu["standalone_query"], "catalogue": catalogue},
            lambda: select_papers(
                self.client,
                f"Original request: {user_message}\nResolved question (context): {nlu['standalone_query']}",
                catalogue,
                result_count=request.get("result_count"),
                search_source=source,
            ),
            {
                "action": "refuse",
                "sufficient": False,
                "reason": "论文查找失败。",
                "source": "safe_fallback",
            },
        )
        selected = {match["paper_id"] for match in reflection.get("matches", [])}
        if reflection.get("source") == "catalogue":
            self._emit(
                "progress",
                message=f"已选择 {len(selected)} 篇相关论文"
                if selected
                else "筛选完成，本次没有找到匹配论文",
            )
        evidence = [
            chunk
            for item in (catalogue or [])
            if item["paper_id"] in selected
            for chunk in item["introduction_chunks"]
        ]
        return catalogue, evidence, reflection

    def _collect(self, nlu, context, prior_citations, trace):
        if self.evidence_loop is not None:
            return self.evidence_loop.run(nlu, context, prior_citations, trace, self._emit)
        return self._refine(
            trace, nlu["standalone_query"], nlu.get("sparse_query_en"), context=context
        )

    def run(self, user_message: str, state: AgentState) -> PipelineResult:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        trace = TurnTrace(state.turn_count, user_message)
        user_message, profile, focus, local_answer = resolve_profile(
            user_message, self.profile_store, trace
        )
        if local_answer is not None:
            trace.finish("ok")
            state.turn_count += 1
            state.turn_traces.append(trace)
            return PipelineResult(
                local_answer, [], "meta", "answer", [], trace, usage=summarize_usage([])
            )

        history = list(state.messages)
        usage_start = len(getattr(self.client, "usage_calls", []))
        token_before = (
            int(getattr(self.client, "input_tokens", 0) or 0),
            int(getattr(self.client, "output_tokens", 0) or 0),
        )

        memory, memory_error = restore_session_memory(state.research_memory, state.memory_mode)
        turn = PreparedTurn(
            trace, user_message, history, memory, memory_error, usage_start, token_before
        )
        memory_context = memory.context()
        if focus:
            memory_context["user_declared_focus"] = focus
        router = RequestRouter(
            self.guardrails, self.nlu, self.online_enabled, self.paper_importer is not None
        )
        route = router.route(user_message, history, memory_context, trace, self._execute)
        nlu = route.nlu
        evidence = []
        catalogue = None
        refinement = None
        if route.kind == "catalogue":
            catalogue, evidence, reflection = self._catalogue(user_message, nlu, trace)
        elif route.kind == "evidence":
            context = self._question_context(user_message, history, nlu, memory_context)
            refinement = self._collect(nlu, context, state.citations, trace)
            evidence, reflection = refinement.evidence, refinement.reflection
        else:
            reflection = route.decision

        decision = EvidenceDecision(nlu, reflection, evidence, catalogue, refinement)
        generated = self._generate(turn, decision, memory_context, profile, focus)
        return self._commit(state, turn, decision, generated)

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
        self._emit("answer_replace", text=generated["answer"])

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
                lambda: self.paper_importer(targets),
                {"message": "自动导入未完成，请查看终端日志。", "status": "error"},
            )
            generated["answer"] += "\n\n" + imported["message"]
            self._emit("answer_replace", text=generated["answer"])
            if imported.get("status") == "error":
                trace.stages[-1].status = "error"

        return generated

    def _commit(
        self,
        state: AgentState,
        turn: PreparedTurn,
        decision: EvidenceDecision,
        generated: dict[str, Any],
    ) -> PipelineResult:
        trace, user_message, history = turn.trace, turn.question, turn.history
        nlu, evidence = decision.nlu, decision.evidence
        memory, memory_error = turn.memory, turn.memory_error
        token_before, usage_start = turn.token_before, turn.usage_start
        final_action = "refuse" if generated.get("fallback") else decision.reflection["action"]
        reflection = {**decision.reflection, "action": final_action}
        grounding = bind_answer(generated["answer"], generated.get("grounding_validation"))
        memory_value = self._execute(
            trace,
            "Memory",
            {"mode": memory.mode, "citations": generated.get("citations", [])},
            lambda: self.memory_stage.run(
                memory,
                user_message=user_message,
                nlu=nlu,
                evidence=evidence,
                generated=generated,
                grounding=grounding,
                reflect=reflection,
                traceable_context=history,
                turn_number=state.turn_count + 1,
            ),
            memory.to_dict(),
        )
        if memory_error is not None:
            memory_trace = trace.stages[-1]
            if memory_trace.status == "ok":
                memory_trace.status = "degraded"
            memory_trace.error = f"Invalid research memory was reset: {memory_error}"
            memory_trace.meta["recovered_from_invalid_state"] = True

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
        if memory_error is not None:
            state.unreadable_research_memory = state.research_memory
        state.research_memory = memory_value
        state.memory_mode = memory.mode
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
        final_status = (
            "degraded"
            if any(stage.status not in {"ok", "skipped"} for stage in trace.stages)
            else "ok"
        )
        trace.finish(final_status)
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

    def _discover(self, nlu, source):
        papers = []
        if source in {"local", "both"}:
            self._emit("progress", message="正在检索本地论文目录")
            papers.extend(
                {
                    **p,
                    "origin": "local",
                    "introduction_chunks": [
                        {**chunk, "origin": "local"} for chunk in p["introduction_chunks"]
                    ],
                }
                for p in self.searcher.catalogue(nlu["excluded_titles"])
            )
        if source in {"web", "both"}:
            self._emit("progress", message="正在连接 arXiv 并检索论文")
            papers.extend(self.literature.search(nlu["web_query"], nlu["excluded_titles"]))
        unique = {}
        for paper in papers:
            unique.setdefault(paper_key(paper["title"]), paper)
        return list(unique.values())
