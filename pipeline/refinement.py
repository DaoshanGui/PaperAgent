"""Retrieval and reranking stages for the legacy evidence strategy."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from domain.contracts import RetrievalService
from domain.errors import ExecutionError
from pipeline.evidence import EvidenceRefinementResult, RetrievalAttempt, _validated_records
from pipeline.reflection import ReflectStage, _reflect_refusal
from pipeline.structured import _required_string
from pipeline.trace import Timer, TurnTrace


class StageExecutionError(ExecutionError):
    """Expose retrieval-stage failures without leaking them as empty evidence."""

    def __init__(self, stage: str, cause: Exception):
        super().__init__(f"{stage} execution failed: {type(cause).__name__}: {cause}")
        self.stage = stage


@dataclass
class RetrieveStage:
    """Delegate deterministic candidate retrieval to the Phase 2 searcher."""

    searcher: RetrievalService

    def run(
        self,
        query: str,
        filters: Mapping[str, Any] | None = None,
        *,
        sparse_query: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_query = _required_string(query, "query")
        if filters is not None and not isinstance(filters, Mapping):
            raise TypeError("filters must be a mapping or None")
        normalized_filters = dict(filters) if filters is not None else None
        try:
            candidates = self.searcher.candidates(
                normalized_query,
                mode="hybrid",
                filters=normalized_filters,
                **(
                    {"sparse_query": sparse_query}
                    if sparse_query is not None and sparse_query != normalized_query
                    else {}
                ),
            )
            return _validated_records(candidates, "Retrieve")
        except Exception as exc:
            raise StageExecutionError("Retrieve", exc) from exc


@dataclass
class RerankStage:
    """Delegate candidate ordering to the Phase 2 Cross-Encoder service."""

    searcher: RetrievalService

    def run(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        normalized_query = _required_string(query, "query")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        validated_candidates = _validated_records(candidates, "Rerank input")
        candidate_ids = {item["chunk_id"] for item in validated_candidates}
        try:
            ranked = self.searcher.rerank_candidates(
                normalized_query,
                validated_candidates,
                top_k,
            )
            evidence = _validated_records(ranked, "Rerank")
            unexpected = [
                item["chunk_id"] for item in evidence if item["chunk_id"] not in candidate_ids
            ]
            if unexpected:
                raise ValueError(f"Rerank returned unknown chunk_ids: {unexpected}")
            return evidence
        except Exception as exc:
            raise StageExecutionError("Rerank", exc) from exc


def _record_refinement_trace(
    trace: TurnTrace | None,
    stage: str,
    stage_input: Any,
    stage_output: Any,
    timer: Timer,
    attempt: int,
    *,
    status: str = "ok",
    error: str | None = None,
    **metadata: Any,
) -> None:
    if trace is None:
        return
    trace.record(
        stage,
        stage_input,
        stage_output,
        timer.elapsed_ms,
        attempt=attempt,
        status=status,
        error=error,
        started_at=timer.started_at,
        ended_at=timer.ended_at,
        **metadata,
    )


@dataclass
class EvidenceRefiner:
    """Run bounded evidence refinement and optionally write StageTrace lineage."""

    retrieve: RetrieveStage
    rerank: RerankStage
    reflect: ReflectStage
    top_k: int = 5
    max_second_retrievals: int = 1
    on_event: Callable[[dict[str, Any]], None] | None = None

    def _progress(self, message):
        if self.on_event is not None:
            self.on_event({"type": "progress", "message": message})

    def __post_init__(self) -> None:
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if (
            not isinstance(self.max_second_retrievals, int)
            or isinstance(self.max_second_retrievals, bool)
            or self.max_second_retrievals < 0
        ):
            raise ValueError("max_second_retrievals must be a non-negative integer")

    def run(
        self,
        query: str,
        filters: Mapping[str, Any] | None = None,
        *,
        trace: TurnTrace | None = None,
        sparse_query: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> EvidenceRefinementResult:
        initial_query = _required_string(query, "query")
        current_query = initial_query
        current_sparse_query = sparse_query
        attempts: list[RetrievalAttempt] = []
        candidates: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        collected_candidates: dict[str, dict[str, Any]] = {}
        collected_evidence: dict[str, dict[str, Any]] = {}
        reflection = _reflect_refusal("evidence refinement did not run", "supporting evidence")

        for attempt_number in range(1, self.max_second_retrievals + 2):
            self._progress(
                "正在检索论文依据"
                if attempt_number == 1
                else f"正在补充检索（第 {attempt_number} 次）"
            )
            candidates = []
            evidence = []
            retrieve_input = {
                "query": current_query,
                "sparse_query": current_sparse_query or current_query,
                "filters": dict(filters) if filters is not None else None,
            }
            try:
                with Timer() as retrieve_timer:
                    candidates = self.retrieve.run(
                        current_query, filters, sparse_query=current_sparse_query
                    )
            except StageExecutionError as exc:
                _record_refinement_trace(
                    trace,
                    "Retrieve",
                    retrieve_input,
                    None,
                    retrieve_timer,
                    attempt_number,
                    status="error",
                    error=str(exc),
                    candidate_ids=[],
                )
                reflection = _reflect_refusal(
                    str(exc), "supporting evidence", failed_stage=exc.stage
                )
                attempts.append(
                    RetrievalAttempt(
                        attempt=attempt_number,
                        query=current_query,
                        sparse_query=current_sparse_query,
                        candidates=[],
                        evidence=[],
                        reflection=reflection,
                        status="error",
                        error=str(exc),
                    )
                )
                break
            _record_refinement_trace(
                trace,
                "Retrieve",
                retrieve_input,
                candidates,
                retrieve_timer,
                attempt_number,
                candidate_ids=[item["chunk_id"] for item in candidates],
            )

            collected_candidates.update((item["chunk_id"], item) for item in candidates)
            self._progress(f"检索到 {len(candidates)} 处候选依据，正在筛选")
            rerank_query = current_sparse_query or current_query
            rerank_input = {
                "query": rerank_query,
                "candidate_ids": [item["chunk_id"] for item in candidates],
                "top_k": self.top_k,
            }
            try:
                with Timer() as rerank_timer:
                    evidence = self.rerank.run(rerank_query, candidates, self.top_k)
            except StageExecutionError as exc:
                _record_refinement_trace(
                    trace,
                    "Rerank",
                    rerank_input,
                    None,
                    rerank_timer,
                    attempt_number,
                    status="error",
                    error=str(exc),
                    evidence_ids=[],
                )
                reflection = _reflect_refusal(
                    str(exc), "supporting evidence", failed_stage=exc.stage
                )
                attempts.append(
                    RetrievalAttempt(
                        attempt=attempt_number,
                        query=current_query,
                        sparse_query=current_sparse_query,
                        candidates=candidates,
                        evidence=[],
                        reflection=reflection,
                        status="error",
                        error=str(exc),
                    )
                )
                break
            _record_refinement_trace(
                trace,
                "Rerank",
                rerank_input,
                evidence,
                rerank_timer,
                attempt_number,
                evidence_ids=[item["chunk_id"] for item in evidence],
            )

            collected_evidence.update((item["chunk_id"], item) for item in evidence)
            self._progress(f"已筛选 {len(evidence)} 处依据，正在检查是否足够")
            reflect_input = {
                "query": initial_query,
                "retrieval_query": current_query,
                "evidence_ids": list(collected_evidence),
                "attempt": attempt_number,
                "max_second_retrievals": self.max_second_retrievals,
                "context": dict(context or {}),
            }
            try:
                with Timer() as reflect_timer:
                    reflection = self.reflect.run(
                        initial_query,
                        list(collected_evidence.values()),
                        attempt_number,
                        self.max_second_retrievals,
                        context=context,
                    )
            except (KeyError, TypeError, ValueError) as cause:
                error = StageExecutionError("Reflect", cause)
                _record_refinement_trace(
                    trace,
                    "Reflect",
                    reflect_input,
                    None,
                    reflect_timer,
                    attempt_number,
                    status="error",
                    error=str(error),
                )
                reflection = _reflect_refusal(
                    str(error),
                    "a validated evidence-sufficiency decision",
                    failed_stage="Reflect",
                )
                attempts.append(
                    RetrievalAttempt(
                        attempt=attempt_number,
                        query=current_query,
                        sparse_query=current_sparse_query,
                        candidates=candidates,
                        evidence=evidence,
                        reflection=reflection,
                        status="error",
                        error=str(error),
                    )
                )
                break
            _record_refinement_trace(
                trace,
                "Reflect",
                reflect_input,
                reflection,
                reflect_timer,
                attempt_number,
                action=reflection["action"],
                source=reflection.get("source", "unknown"),
            )
            attempts.append(
                RetrievalAttempt(
                    attempt=attempt_number,
                    query=current_query,
                    sparse_query=current_sparse_query,
                    candidates=candidates,
                    evidence=evidence,
                    reflection=reflection,
                )
            )
            if reflection["action"] != "retrieve_again":
                break
            next_query = reflection["rewritten_query"]
            current_sparse_query = reflection.get("sparse_query_en") or (
                current_sparse_query if next_query == current_query else None
            )
            current_query = next_query

        return EvidenceRefinementResult(
            initial_query=initial_query,
            final_query=current_query,
            candidates=list(collected_candidates.values()),
            evidence=list(collected_evidence.values()),
            reflection=reflection,
            attempts=attempts,
        )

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

    def collect(
        self,
        trace: TurnTrace,
        query: str,
        sparse_query: str | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> EvidenceRefinementResult:
        start = len(trace.stages)
        result = self.run(query, trace=trace, sparse_query=sparse_query, context=context)
        self._finish_failed_refinement_trace(trace, start, result)
        self._mark_refinement_degradation(trace, start)
        return result
