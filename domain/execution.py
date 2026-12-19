"""Cooperative checkpoints for synchronous work, including nested calls."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol


class Control(Protocol):
    def check(self) -> None: ...
    def begin_commit(self, kind: str) -> None: ...


_current: ContextVar[Control | None] = ContextVar("work_control", default=None)


@contextmanager
def controlled_by(control: Control) -> Iterator[None]:
    token = _current.set(control)
    try:
        yield
    finally:
        _current.reset(token)


def checkpoint() -> None:
    if control := _current.get():
        control.check()


def begin_commit(kind: str) -> None:
    """Atomically refuse cancellation once a final publication starts."""
    if control := _current.get():
        control.begin_commit(kind)
