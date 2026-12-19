"""Shared evidence records used by both retrieval strategies."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class EvidenceStrategy(StrEnum):
    TOOLS = "tools"
    PLANNED = "planned"
    LEGACY = "legacy"


def _validated_records(value: Any, stage: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError(f"{stage} output must be a list")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(f"{stage} output item {index} must be an object")
        record = dict(item)
        chunk_id = record.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{stage} output item {index} requires a non-empty chunk_id")
        chunk_id = chunk_id.strip()
        if chunk_id in seen:
            raise ValueError(f"{stage} output contains duplicate chunk_id {chunk_id!r}")
        seen.add(chunk_id)
        record["chunk_id"] = chunk_id
        records.append(record)
    return records


@dataclass
class RetrievalAttempt:
    """One query-to-candidate-to-evidence lineage record."""

    attempt: int
    query: str
    candidates: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    reflection: dict[str, Any]
    status: str = "ok"
    error: str | None = None
    sparse_query: str | None = None

    @property
    def candidate_ids(self) -> list[str]:
        return [item["chunk_id"] for item in self.candidates]

    @property
    def evidence_ids(self) -> list[str]:
        return [item["chunk_id"] for item in self.evidence]

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "query": self.query,
            "sparse_query": self.sparse_query or self.query,
            "candidate_ids": self.candidate_ids,
            "evidence_ids": self.evidence_ids,
            "candidates": [dict(item) for item in self.candidates],
            "evidence": [dict(item) for item in self.evidence],
            "reflection": dict(self.reflection),
            "status": self.status,
            "error": self.error,
        }


@dataclass
class EvidenceRefinementResult:
    """Final evidence plus all bounded retrieval attempts that produced it."""

    initial_query: str
    final_query: str
    candidates: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    reflection: dict[str, Any]
    attempts: list[RetrievalAttempt]

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_query": self.initial_query,
            "final_query": self.final_query,
            "candidates": [dict(item) for item in self.candidates],
            "evidence": [dict(item) for item in self.evidence],
            "reflection": dict(self.reflection),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }
