"""One estimate for the conversation window and the structured context sent with it."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pipeline.memory import ResearchMemory
from pipeline.usage import estimate_text_tokens

HISTORY_MESSAGES = 6
DEFAULT_TOKENS = 4096


def tokens(value: Any) -> int:
    if not value:
        return 0
    return estimate_text_tokens(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


@dataclass(frozen=True)
class PromptView:
    history: list[dict[str, Any]]
    memory: dict[str, Any]
    usage: dict[str, int]


@dataclass(frozen=True)
class ContextBudget:
    """Select whole items. A projection never mutates or truncates stored messages or facts."""

    limit: int = DEFAULT_TOKENS

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("context_budget_tokens must be a non-negative integer")

    def select(
        self,
        messages: Sequence[dict[str, Any]],
        memory: ResearchMemory,
        *,
        query: str = "",
        focus: Mapping[str, str] | None = None,
        titles: Mapping[str, str] | None = None,
    ) -> PromptView:
        source = memory.context()
        active = source.get("active", {})
        facts = [f for f in source.get("facts", []) if f.get("kind") == "audited_claim"]
        summaries = [s for s in source.get("summary", []) if s.get("kind") == "semantic_summary"]
        selected: dict[str, Any] = {}
        if focus and tokens({"user_declared_focus": focus}) <= self.limit:
            selected["user_declared_focus"] = dict(focus)
        if source:
            empty = {**selected, "active": {}, "facts": [], "summary": []}
            if tokens(empty) <= self.limit:
                selected = empty
                for key in (
                    "papers",
                    "entities",
                    "comparison_targets",
                    "citations",
                    "constraints",
                    "unresolved_questions",
                ):
                    selected["active"][key] = active.get(key, [])
                    if tokens(selected) > self.limit:
                        del selected["active"][key]

        # Reserve room for research recall under pressure. Never splice a gap into dialogue.
        remaining = self.limit - tokens(selected)
        history_limit = remaining // 2 if (facts or summaries) else remaining
        history: list[dict[str, Any]] = []
        for message in reversed(messages[-HISTORY_MESSAGES:]):
            if tokens([message, *history]) > history_limit:
                break
            history.insert(0, message)
        history_tokens = tokens(history)
        if "facts" in selected and (facts or summaries):
            known = dict(titles or {})
            known.update({p["paper_id"]: p["title"] for p in active.get("papers", [])})
            query = query.casefold()
            terms = set(re.findall(r"\w+", query))
            current = set(active.get("citations", []))

            def priority(
                item: tuple[str, int, dict[str, Any]],
            ) -> tuple[bool, int, bool, bool, int]:
                field, i, record = item
                named = any(
                    re.search(
                        r"(?<![a-z0-9])" + re.escape(name.casefold()) + r"(?![a-z0-9])", query
                    )
                    for pid in record.get("source_paper_ids", [])
                    for name in (pid, known.get(pid))
                    if name
                )
                cited = bool(current.intersection(record.get("source_chunk_ids", [])))
                overlap = len(terms.intersection(re.findall(r"\w+", record["text"].casefold())))
                return named, overlap, cited, field == "facts", i

            candidates = [
                (key, i, row)
                for key, rows in (("facts", facts), ("summary", summaries))
                for i, row in enumerate(rows)
            ]
            # JSON list-entry costs are additive except for delimiters and rounding.
            remaining = self.limit - history_tokens - tokens(selected)
            kept: dict[str, list[int]] = {"facts": [], "summary": []}
            for key, i, item in sorted(candidates, key=priority, reverse=True):
                cost = tokens(item) + int(bool(kept[key]))
                if cost <= remaining:
                    kept[key].append(i)
                    remaining -= cost
            for key, rows in (("facts", facts), ("summary", summaries)):
                selected[key] = [rows[i] for i in sorted(kept[key])]

        memory_tokens = tokens(selected)
        # Reclaim unused space without skipping a longer intervening message.
        for message in reversed(messages[-HISTORY_MESSAGES : len(messages) - len(history)]):
            cost = tokens([message, *history])
            if cost + memory_tokens > self.limit:
                break
            history.insert(0, message)
            history_tokens = cost
        return PromptView(
            history,
            selected,
            {
                "limit": self.limit,
                "estimated_tokens": history_tokens + memory_tokens,
                "memory_tokens": memory_tokens,
                "history_tokens": history_tokens,
                "recent_messages": len(history),
                "omitted_facts": len(source.get("facts", [])) - len(selected.get("facts", [])),
                "omitted_summaries": len(source.get("summary", []))
                - len(selected.get("summary", [])),
            },
        )

    def downstream(self, context: dict[str, Any]) -> dict[str, Any]:
        """Account for added titles when expanding earlier facts for follow-up prompts."""
        if "recalled_facts" not in context:
            return context
        history = tokens(context["history"])
        facts = list(context["recalled_facts"])
        while facts:
            papers = {pid for f in facts for pid in f["source_paper_ids"]}
            recall = {
                "recalled_papers": [
                    p for p in context["recalled_papers"] if p["paper_id"] in papers
                ],
                "recalled_facts": facts,
            }
            if tokens(recall) + history <= self.limit:
                return {**context, **recall}
            facts.pop(0)
        return {
            key: value
            for key, value in context.items()
            if key not in ("recalled_papers", "recalled_facts")
        }
