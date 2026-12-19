"""In-memory snapshots for active jobs; reconnecting clients receive the latest state."""

import asyncio
import json
from threading import Lock
from time import monotonic
from typing import Any

from web.presentation import streaming_answer_html


class LiveJob:
    def __init__(self) -> None:
        self._lock = Lock()
        self._started = monotonic()
        self._revision = 0
        self._answer = ""
        self._answer_state = "pending"
        self._acknowledgement = ""
        self._progress: list[dict[str, Any]] = []
        self._finished = False

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            kind = event["type"]
            if self._finished or (self._answer_state == "final" and kind in {"answer_start", "answer_delta"}):
                return
            if kind == "answer_start":
                self._answer_state = "draft"
                self._answer = ""
            elif kind == "answer_delta":
                self._answer_state = "draft"
                self._answer += event["text"]
            elif kind == "answer_replace":
                self._answer_state = "final"
                self._answer = event["text"]
            elif kind == "acknowledgement":
                self._acknowledgement = event["text"]
            elif kind == "progress":
                message = event["message"]
                if self._progress and self._progress[-1]["message"] == message:
                    return
                self._progress.append({"message": message, "elapsed_ms": round((monotonic() - self._started) * 1000)})
            else:
                raise ValueError(f"Unknown live event: {kind}")
            self._revision += 1

    def finish(self) -> None:
        with self._lock:
            if self._answer_state == "draft":
                self._answer_state = "interrupted"
                self._answer = ""
            self._finished = True
            self._revision += 1

    def snapshot(self, after=-1):
        with self._lock:
            if self._revision == after:
                return None
            text = self._answer
            value = {"answer_state": self._answer_state, "revision": self._revision, "acknowledgement": self._acknowledgement,
                     "progress": list(self._progress), "finished": self._finished}
        # Render at delivery time, outside the lock, rather than once per model token.
        value["answer_html"] = streaming_answer_html(text)
        return value


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def job_events(request, live, final_job):
    revision, last_sent = -1, monotonic()
    while not await request.is_disconnected():
        value = live.snapshot(revision) if live is not None else None
        if live is None or (value and value["finished"]):
            yield sse("complete", final_job())
            return
        if value is not None:
            revision = value["revision"]
            yield sse("snapshot", value)
            last_sent = monotonic()
        elif monotonic() - last_sent > 15:
            yield ": keep-alive\n\n"
            last_sent = monotonic()
        await asyncio.sleep(0.1)
