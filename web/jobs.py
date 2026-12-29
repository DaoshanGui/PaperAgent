"""Single-user scheduling. Chat is serial, library work has an independent queue."""

import logging
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path
from queue import PriorityQueue
from threading import Lock, RLock, Timer
from time import monotonic
from typing import Any

from domain.execution import controlled_by
from web.store import ScopeUnavailable, Store
from web.usage_center import LimitReached
from web.streaming import LiveJob

log = logging.getLogger(__name__)
DEFAULT_TIMEOUTS = {"chat": 600, "index": 3600, "import": 300, "rollback": 300}


class Stopped(Exception):
    """The terminal job status has already been recorded."""


class Job:
    def __init__(self, kind: str, job_id: str, store: Store, finish: Callable[[], None]):
        self.kind, self.id, self.store = kind, job_id, store
        self.finish = finish
        self.lock = RLock()
        self.started = self.ended = self.committing = False
        self.deadline: float | None = None
        self.timer: Timer | None = None

    def timeout(self) -> None:
        self.end("timed_out", error="任务超时，已停止。")

    def check(self) -> None:
        with self.lock:
            if self.deadline is not None and monotonic() >= self.deadline:
                self.timeout()
            if self.ended:
                raise Stopped

    def begin_commit(self, kind: str) -> None:
        with self.lock:
            self.check()
            # An online chat may import papers before its own final commit.
            if self.kind == kind:
                self.committing = True

    def start(self) -> None:
        with self.lock:
            self.check()
            self.started = True
            self.store.update_job(self.id, "running")

    def end(self, status: str, result: Any = None, error: str | None = None) -> None:
        with self.lock:
            if self.ended or (self.committing and status in ("cancelled", "timed_out")):
                return
            # The chat transaction has already persisted both state and result.
            if status != "completed" or self.kind != "chat":
                self.store.update_job(self.id, status, result=result, error=error)
            self.ended = True
            if self.timer:
                self.timer.cancel()
            self.finish()


class Scheduler:
    def __init__(
        self,
        store: Store,
        interactive: ThreadPoolExecutor,
        live: dict[str, LiveJob],
        timeouts: dict[str, float],
    ):
        self.store, self.interactive, self.live = store, interactive, live
        self.timeouts = {**DEFAULT_TIMEOUTS, **timeouts}
        if set(timeouts) - DEFAULT_TIMEOUTS.keys() or any(
            type(t) not in (int, float) or not math.isfinite(t) or t < 0
            for t in self.timeouts.values()
        ):
            raise ValueError("job_timeout_seconds must be finite and nonnegative")
        self.background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="library")
        self.queue: PriorityQueue[tuple[int, int, Callable[[], None]]] = PriorityQueue()
        self.sequence = count()
        self.active: dict[str, Job] = {}
        self.lock = Lock()

    def submit(
        self, kind: str, payload: dict[str, Any], session: str | None, execute: Callable[[str], Any]
    ) -> dict[str, Any]:
        # Serialize insertion with dispatch so FIFO also matches SQLite row order.
        with self.lock:
            key = self.store.add_job(kind, payload, session)
            live = self.live[key] = LiveJob()
            live.publish({"type": "progress", "message": "已排队，等待开始处理"})

            def finish() -> None:
                with self.lock:
                    self.live.pop(key).finish()
                    self.active.pop(key)
                if kind == "import" and not job.started:
                    Path(payload["path"]).unlink(missing_ok=True)

            job = self.active[key] = Job(kind, key, self.store, finish)
            if seconds := self.timeouts[kind]:
                job.deadline = monotonic() + seconds
                job.timer = Timer(seconds, job.timeout)
                job.timer.daemon = True
                job.timer.start()

            def run() -> None:
                try:
                    job.start()
                    with controlled_by(job):
                        result = execute(key)
                    job.check()
                    job.end("completed", result)
                except Stopped:
                    pass
                except Exception as exc:
                    log.exception("Task %s failed", key)
                    message = (
                        str(exc)
                        if isinstance(exc, (ScopeUnavailable, LimitReached)) or (kind != "chat" and isinstance(exc, ValueError))
                        else "任务执行失败，请查看启动网页服务的终端日志。"
                    )
                    job.end("error", error=message)
                finally:
                    if kind == "import":
                        Path(payload["path"]).unlink(missing_ok=True)

            if kind == "chat":
                self.interactive.submit(run)
            else:
                # Recovery may jump the queue. Keep imports and builds in submission order.
                self.queue.put((0 if kind == "rollback" else 1, next(self.sequence), run))
                self.background.submit(self._next)
        return self.store.job(key)

    def _next(self) -> None:
        _, _, run = self.queue.get()
        try:
            run()
        finally:
            self.queue.task_done()

    def stream(self, key: str) -> LiveJob | None:
        # Readers cannot observe the gap between SQLite insertion and live registration.
        with self.lock:
            return self.live.get(key)

    def cancel(self, key: str) -> dict[str, Any]:
        with self.lock:
            job = self.active.get(key)
        if job is not None:
            job.end("cancelled", error="任务已取消。")
        return self.store.job(key)
