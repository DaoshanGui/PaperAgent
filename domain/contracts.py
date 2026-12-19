"""Structural interfaces for model, retrieval, persistence and execution adapters."""

from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypedDict

from domain.models import TurnResult, UserRequest


class CompletionClient(Protocol):
    def complete(self, stage: str, prompt: str) -> str: ...


class RetrievalService(Protocol):
    def candidates(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        filters: dict[str, Any] | None = None,
        sparse_query: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def rerank_candidates(
        self, query: str, candidates: list[dict[str, Any]], top_k: int
    ) -> list[dict[str, Any]]: ...


class SessionStore(Protocol):
    def session(self, session_id: str) -> Mapping[str, Any]: ...
    def job(self, job_id: str) -> Mapping[str, Any]: ...


class AgentEvent(TypedDict, total=False):
    type: str
    message: str
    text: str


EventSink = Callable[[AgentEvent], None]


class ExecutionTrace(Protocol):
    turn_id: str
    status: str

    def to_dict(self) -> dict[str, Any]: ...


class ResearchAgent(Protocol):
    def execute(self, request: UserRequest, state: Any) -> TurnResult: ...
