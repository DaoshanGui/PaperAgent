"""Shared Web and CLI session validation and history references."""

from __future__ import annotations

from typing import Any

from pipeline.context_budget import HISTORY_MESSAGES
from pipeline.memory import session_memory_mode
from pipeline.trace import memory_diagnostics, summarize


def validate_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or any(
        not isinstance(m, dict)
        or not isinstance(m.get("role"), str)
        or not isinstance(m.get("content"), (str, list))
        for m in messages
    ):
        raise ValueError("Invalid session messages")
    return messages


def validate_state(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Invalid session state")
    state = {
        "messages": validate_messages(data.get("messages", [])),
        "memory_mode": session_memory_mode(data.get("memory_mode")),
        "research_memory": data.get("research_memory", {}),
        "unreadable_research_memory": data.get("unreadable_research_memory"),
    }
    for key in ("turn_count", "total_input_tokens", "total_output_tokens"):
        n = data.get(key, 0)
        if type(n) is not int or n < 0:
            raise ValueError(f"Invalid {key}")
        state[key] = n
    for key in ("semantic_state", "retrieval_state"):
        if not isinstance(data.get(key, {}), dict):
            raise ValueError(f"Invalid {key}")
        state[key] = data.get(key, {})
    citations = data.get("citations", [])
    if not isinstance(citations, list) or not all(isinstance(s, str) for s in citations):
        raise ValueError("Invalid citations")
    state["citations"] = citations
    return state


def compact_trace(
    trace: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    offset: int = 0,
) -> dict[str, Any]:
    """Message IDs are one-based ordinals scoped to an append-only conversation.

    Only replace historical input that can be matched exactly. An unmatched
    historical trace remains readable without inventing a link to a different turn.
    """
    result = dict(trace)
    ids = result.get("message_ids", [])
    end = ids[0] - 1 - offset if ids else None
    stages = []
    for original in result["stages"]:
        s = dict(original)
        name = s.get("stage")
        if name in ("Guardrails", "NLU") and isinstance(s.get("input"), dict):
            data = dict(s["input"])
            changed = "memory" in data
            data.pop("memory", None)
            history = data.get("history")
            if name == "NLU" and isinstance(history, list):
                if end is None and history == messages[: len(history)]:
                    end = len(history)
                if (
                    end is not None
                    and len(history) <= end <= len(messages)
                    and messages[end - len(history) : end] == history
                ):
                    data.pop("history")
                    # Early Web traces carried the entire prefix, although the
                    # NLU prompt only used its six-message tail. Preserve its range.
                    if len(history) > HISTORY_MESSAGES:
                        data["history_range"] = [offset + end - len(history) + 1, offset + end]
                    data["history_message_ids"] = list(
                        range(
                            offset + end - min(len(history), HISTORY_MESSAGES) + 1, offset + end + 1
                        )
                    )
                    changed = True
            if changed:
                s.update(input=data, input_summary=summarize(data))
        if name == "Memory" and isinstance(s.get("output"), dict) and "facts" in s["output"]:
            diagnostic = memory_diagnostics(s["output"])
            s.update(output=diagnostic, output_summary=summarize(diagnostic))
        if (
            name == "Generate"
            and isinstance(s.get("output"), dict)
            and "display_answer" in s["output"]
        ):
            output = dict(s["output"])
            if (
                end is not None
                and 0 <= end
                and end + 1 < len(messages)
                and output["display_answer"] == messages[end + 1].get("content")
            ):
                output.pop("display_answer")
                if not ids:
                    result["message_ids"] = [offset + end + 1, offset + end + 2]
                s.update(output=output, output_summary=summarize(output))
        stages.append(s)
    result["stages"] = stages
    return result


def check_links(trace: dict[str, Any], count: int) -> None:
    def checked(ids: Any, bound: int) -> list[int]:
        if (
            not isinstance(ids, list)
            or any(type(i) is not int or not 1 <= i <= bound for i in ids)
            or any(b != a + 1 for a, b in zip(ids, ids[1:]))
        ):
            raise ValueError("Invalid trace message reference")
        return ids

    ids = checked(trace.get("message_ids", []), count)
    if ids and len(ids) != 2:
        raise ValueError("Incomplete turn references")
    for stage in trace["stages"]:
        if not isinstance(stage, dict):
            raise ValueError("Invalid session stage")
        data = stage.get("input")
        if isinstance(data, dict) and "history_message_ids" in data:
            history = checked(data["history_message_ids"], ids[0] - 1 if ids else count)
            if "history_range" in data:
                bounds = data["history_range"]
                if (
                    not isinstance(bounds, list)
                    or len(bounds) != 2
                    or not history
                    or any(type(i) is not int for i in bounds)
                    or not 1 <= bounds[0] <= history[0]
                    or bounds[1] != history[-1]
                ):
                    raise ValueError("Invalid historical trace range")
            if ids and history and history[-1] != ids[0] - 1:
                raise ValueError("Trace history ends at a different turn")
