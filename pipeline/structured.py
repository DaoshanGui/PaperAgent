"""Shared JSON parsing, bounded repair and stage errors."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from domain.contracts import CompletionClient
from domain.errors import ExecutionError, InvalidData


class StageParseError(InvalidData):
    """Raised when structured model output remains invalid after one repair."""


class StageCompletionError(ExecutionError):
    """Raised when the underlying Provider fails before producing stage output."""

    def __init__(self, stage: str, attempt: int, cause: Exception):
        super().__init__(
            f"{stage} completion failed on attempt {attempt}: {type(cause).__name__}: {cause}"
        )
        self.stage = stage
        self.attempt = attempt


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from plain, fenced, or lightly wrapped model output."""
    if not isinstance(text, str):
        raise StageParseError("model output must be a string")
    candidate = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise StageParseError(str(exc)) from exc
        try:
            value = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as nested:
            raise StageParseError(str(nested)) from nested
    if not isinstance(value, dict):
        raise StageParseError("model output must be a JSON object")
    return value


def structured_completion(
    client: CompletionClient,
    stage: str,
    prompt: str,
    validator: Callable[[dict[str, Any]], dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """Complete and validate once, allowing exactly one repair request."""
    attempts: list[str] = []
    request = prompt
    last_error = "unknown validation error"
    for attempt in range(1, 3):
        try:
            raw = client.complete(stage, request)
        except Exception as exc:
            raise StageCompletionError(stage, attempt, exc) from exc
        attempts.append(raw)
        try:
            return validator(parse_json_object(raw)), attempts
        except (StageParseError, ValueError, TypeError, KeyError) as exc:
            last_error = str(exc)
            if attempt == 1:
                request = (
                    f"Your previous output was invalid: {exc}. Return ONLY a corrected JSON object.\n"
                    f"Original task:\n{prompt}\nInvalid output:\n{raw}"
                )
    raise StageParseError(f"structured output remained invalid after one repair: {last_error}")


def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise TypeError(f"{field} must be a list of non-empty strings")
    return list(dict.fromkeys(item.strip() for item in value))
