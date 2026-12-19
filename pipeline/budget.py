"""Per-request admission checks for the opt-in planning policy."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from domain.errors import ExecutionError, InvalidData
from pipeline.client import stage_system
from pipeline.prompt_context import prompt_json
from pipeline.usage import estimate_text_tokens


class BudgetExceeded(ExecutionError):
    """A limit prevented more work. The answer must not be treated as verified."""


@dataclass(frozen=True)
class Limits:
    max_tool_calls: int
    max_model_calls: int
    max_input_tokens: int
    max_seconds: int


DEFAULTS = {
    "direct": Limits(0, 6, 16000, 60),
    "catalogue": Limits(3, 8, 64000, 120),
    "simple": Limits(3, 10, 32000, 90),
    "deep": Limits(6, 14, 64000, 150),
    "compare": Limits(10, 18, 96000, 210),
    "synthesis": Limits(15, 24, 128000, 300),
}


class TurnBudget:
    """Limit admissions before execution. A provider may report more than an estimate."""

    def __init__(self, caps: Mapping[str, int], clock: Callable[[], float] = time.monotonic):
        keys = asdict(DEFAULTS["synthesis"])
        if not isinstance(caps, Mapping) or any(
            key not in keys or type(n) is not int or n < 0 for key, n in caps.items()
        ):
            raise InvalidData("agent_budget requires known limits with non-negative integer values")
        self.caps = dict(caps)
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self.started = self.clock()
        self.stopped_by: str | None = None
        self.model_calls = self.tool_calls = self.input_tokens = self.estimated_calls = 0
        self.configure("synthesis")  # Outer ceilings also cover Guardrails and NLU.

    def configure(self, kind: str) -> None:
        limits = asdict(DEFAULTS[kind])
        self.limits = Limits(**{k: min(v, self.caps.get(k, v)) for k, v in limits.items()})

    def _stop(self, key: str) -> None:
        self.stopped_by = self.stopped_by or key
        raise BudgetExceeded(self.stopped_by)

    def checkpoint(self) -> None:
        if self.stopped_by:
            raise BudgetExceeded(self.stopped_by)
        if self.clock() - self.started >= self.limits.max_seconds:
            self._stop("max_seconds")
        if self.input_tokens > self.limits.max_input_tokens:
            self._stop("max_input_tokens")

    def take_tool(self) -> None:
        self.checkpoint()
        if self.tool_calls >= self.limits.max_tool_calls:
            self._stop("max_tool_calls")
        self.tool_calls += 1

    def reserve(self, prompt: str) -> int:
        self.checkpoint()
        if self.model_calls >= self.limits.max_model_calls:
            self._stop("max_model_calls")
        estimate = estimate_text_tokens(prompt)
        if self.input_tokens + estimate > self.limits.max_input_tokens:
            self._stop("max_input_tokens")
        self.model_calls += 1
        self.input_tokens += estimate
        self.estimated_calls += 1
        return estimate

    def settle(self, estimate: int, reported: int | None) -> None:
        if reported is not None:
            self.input_tokens += reported - estimate
            self.estimated_calls -= 1
        self.checkpoint()

    def receipt(self) -> dict[str, Any]:
        return {
            **asdict(self.limits),
            "tool_calls": self.tool_calls,
            "model_calls": self.model_calls,
            "input_tokens": self.input_tokens,
            "estimated_calls": self.estimated_calls,
            "elapsed_ms": round((self.clock() - self.started) * 1000, 2),
            "stopped_by": self.stopped_by,
        }


class BudgetedClient:
    """Cover structured completions, repairs, streaming tool turns and memory with one meter."""

    def __init__(self, client: Any, budget: TurnBudget):
        self.client = client
        self.budget = budget
        self.config = getattr(client, "config", {})

    @property
    def input_tokens(self) -> int:
        return self._before()

    @property
    def output_tokens(self) -> int:
        return int(getattr(self.client, "output_tokens", 0))

    @property
    def model(self) -> str | None:
        return getattr(self.client, "model", None)

    def _before(self) -> int:
        return int(getattr(self.client, "input_tokens", 0))

    def _settle(self, before: int, estimate: int) -> None:
        delta = self._before() - before
        self.budget.settle(estimate, delta if delta > 0 else None)

    def complete(self, stage: str, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        estimate = self.budget.reserve(stage_system(stage) + prompt_json(messages) + "[]")
        before = self._before()
        try:
            result: str = self.client.complete(stage, prompt)
            return result
        finally:
            self._settle(before, estimate)

    def metered_stream(self, stage: str, **request: Any) -> Iterator[Any]:
        size = (
            request["system"]
            + prompt_json(request["messages"])
            + prompt_json(request["tool_schemas"])
        )
        estimate = self.budget.reserve(size)
        before = self._before()
        try:
            yield from self.client.metered_stream(stage, **request)
        finally:
            self._settle(before, estimate)
