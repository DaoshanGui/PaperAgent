"""Typed values at the boundaries of the legacy dictionary pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Self

from domain.errors import InvalidData


class ExecutionStatus(StrEnum):
    SUCCESS = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class UserRequest:
    text: str
    online_enabled: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> Self:
        question = raw.get("question")
        online = raw.get("online_enabled", False)
        if not isinstance(question, str) or not question.strip() or not isinstance(online, bool):
            raise InvalidData("Invalid research request")
        return cls(question, online)


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    document_version: str


@dataclass(frozen=True)
class SourceSpan:
    """Half-open Unicode offsets into a one-based reader page."""

    page: int
    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            not all(type(n) is int for n in (self.page, self.start, self.end))
            or self.page < 1
            or self.start < 0
            or self.end <= self.start
        ):
            raise InvalidData("Invalid page or character range")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceChunk:
    paper_id: str
    chunk_id: str
    text: str
    document_version: str = ""
    evidence_version: str = ""
    source_spans: tuple[SourceSpan, ...] = ()

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> Self:
        for key in ("paper_id", "chunk_id", "text"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise InvalidData(f"Evidence requires {key}")
        spans = tuple(SourceSpan(**s) for s in row.get("source_spans", ()))
        document = row.get("document_version", "")
        evidence = row.get("evidence_version", "")
        if not isinstance(document, str) or not isinstance(evidence, str):
            raise InvalidData("Invalid version identifier")
        if bool(document) != bool(evidence) or (spans and not document):
            raise InvalidData("Incomplete evidence version")
        return cls(row["paper_id"], row["chunk_id"], row["text"], document, evidence, spans)


@dataclass(frozen=True)
class Claim:
    id: int
    text: str
    sources: tuple[tuple[str, str], ...]
    kind: str = "paper"
    supported: bool = False
    task_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Excerpt:
    """Half-open Unicode offsets in a single indexed chunk."""

    chunk_id: str
    start: int
    end: int


@dataclass(frozen=True)
class Citation:
    """A single displayed button and the passages for this occurrence only."""

    id: int
    number: int
    paper_id: str
    chunk_ids: tuple[str, ...]
    claim: Claim
    start: int
    end: int
    excerpts: tuple[Excerpt, ...] = ()


@dataclass(frozen=True)
class GroundingResult:
    body: str
    claims: tuple[Claim, ...]
    citations: tuple[Citation, ...]


@dataclass(frozen=True)
class TurnResult:
    status: ExecutionStatus
    action: str
    intent: str
    answer: str
    evidence: tuple[EvidenceChunk, ...]
    citations: tuple[Citation, ...]
    turn_id: str
    usage: Mapping[str, Any] | None = None
