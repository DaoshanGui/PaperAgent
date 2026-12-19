"""Commit verified claims to the current research memory."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from domain.contracts import CompletionClient
from domain.models import GroundingResult
from pipeline.memory import ResearchMemory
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
        memory.update(
            user_message=user_message,
            nlu=nlu,
            evidence=evidence,
            citations=citations,
            unresolved=reflect.get("action") in {"clarify", "refuse", "partial_answer"},
            partial_answer=reflect.get("action") == "partial_answer",
            traceable_context=traceable_context,
            generated=generated,
            grounding=grounding,
            turn_number=turn_number,
        )
        SemanticMemoryCompressor(self.client).run(memory, turn_number=turn_number)
        return memory.to_dict()
