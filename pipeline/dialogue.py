"""Session focus and reference resolution. Facts and personal preferences have other owners."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


def _traceable(values: Any, source: str) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(
        dict.fromkeys(
            value.strip()
            for value in values
            if isinstance(value, str)
            and (needle := _normalize(value))
            and f" {needle} " in f" {source} "
        )
    )


def _normalize(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold()).strip()


@dataclass
class ConversationMemory:
    """Focus for a single conversation. A new search resets focus only."""

    papers: list[dict[str, Any]] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    comparison_targets: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)

    def advance(
        self,
        *,
        user_message: str,
        nlu: Mapping[str, Any],
        evidence: list[dict[str, Any]],
        cited: list[dict[str, Any]],
        prior: Mapping[str, Any],
        history: Sequence[Any],
        unresolved: bool,
    ) -> ConversationMemory:
        current = ConversationMemory() if nlu.get("intent") == "new_search" else self
        source = _normalize(
            json.dumps(
                [user_message, prior, evidence, list(history)], ensure_ascii=False, default=str
            )
        )
        current.entities = _traceable(nlu.get("resolved_references"), source) or current.entities
        current.constraints = _traceable(nlu.get("constraints"), source) or current.constraints
        current.comparison_targets = (
            _traceable(nlu.get("comparison_targets"), source) or current.comparison_targets
        )
        if cited:
            current.papers = list(
                {
                    item["paper_id"]: {"paper_id": item["paper_id"], "title": item["title"]}
                    for item in cited
                }.values()
            )
            current.citations = [item["chunk_id"] for item in cited]
        message = user_message.strip()
        if message:
            if unresolved and message not in current.unresolved_questions:
                current.unresolved_questions.append(message)
            if not unresolved:
                current.unresolved_questions = [
                    q for q in current.unresolved_questions if q != message
                ]
        return current
