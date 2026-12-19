"""Commit verified claims to the current research memory."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from domain.contracts import CompletionClient
from domain.models import Claim, GroundingResult
from pipeline.memory import ResearchMemory, _legacy_claims
from pipeline.memory_compression import SemanticMemoryCompressor


@dataclass
class MemoryStage:
    """Update memory, then optionally compress older history with the same provider."""

    client: CompletionClient | None = None

    def run(
        self,
        memory: ResearchMemory,
        *,
        user_message: str,
        nlu: Mapping[str, Any],
        evidence: Sequence[Mapping[str, Any]],
        generated: Mapping[str, Any],
        reflect: Mapping[str, Any],
        traceable_context: Sequence[Any] = (),
        turn_number: int | None = None,
        grounding: GroundingResult | None = None,
    ) -> dict[str, Any]:
        if not isinstance(memory, ResearchMemory):
            raise TypeError("memory must be a ResearchMemory instance")
        citations = generated.get("citations", [])
        if not isinstance(citations, Sequence) or isinstance(citations, (str, bytes)):
            raise TypeError("generated citations must be a sequence")
        return self.commit(
            memory,
            user_message=user_message,
            nlu=nlu,
            evidence=evidence,
            citations=citations,
            claims=grounding.claims if grounding else _legacy_claims(generated),
            reflect=reflect,
            traceable_context=traceable_context,
            turn_number=turn_number,
        )

    def commit(
        self,
        memory: ResearchMemory,
        *,
        user_message: str,
        nlu: Mapping[str, Any],
        evidence: Sequence[Mapping[str, Any]],
        citations: Sequence[str],
        claims: Sequence[Claim],
        reflect: Mapping[str, Any],
        traceable_context: Sequence[Any] = (),
        turn_number: int | None = None,
    ) -> dict[str, Any]:
        """The production boundary receives claims, never the generated answer or draft."""
        memory.update(
            user_message=user_message,
            nlu=nlu,
            evidence=evidence,
            citations=citations,
            unresolved=reflect.get("action") in {"clarify", "refuse", "partial_answer"},
            partial_answer=reflect.get("action") == "partial_answer",
            traceable_context=traceable_context,
            claims=claims if reflect.get("action") in {"answer", "partial_answer"} else (),
            turn_number=turn_number,
        )
        SemanticMemoryCompressor(self.client).run(memory, turn_number=turn_number)
        return memory.to_dict()
