"""One atomic transition from a session revision to the next, including the public job."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pipeline.context_budget import HISTORY_MESSAGES
from pipeline.session import check_links, compact_trace, validate_messages, validate_state
from pipeline.trace import TurnTrace
from web.snapshots import digest, encode, quarantine, restore_snapshot, save_snapshot

if TYPE_CHECKING:
    from agent import AgentState


@dataclass(frozen=True)
class SessionWindow:
    session_id: str
    revision: int
    message_count: int
    offset: int
    state: dict[str, Any]
    damaged: list[int]


def paper_scope(row: sqlite3.Row) -> list[str] | None:
    """Only SQL NULL is unrestricted. Keep damaged sessions readable but fail closed."""
    if row["paper_ids"] is None:
        return None
    try:
        values = json.loads(row["paper_ids"])
    except (TypeError, ValueError):
        return []
    if not isinstance(values, list) or not all(isinstance(i, str) and i.strip() for i in values):
        return []
    return values if len(set(values)) == len(values) else []


def read_session(db: sqlite3.Connection, row: sqlite3.Row, *, recent: bool) -> SessionWindow:
    sid, revision = row["id"], row["revision"]
    state = validate_state(json.loads(row["state"]))
    if not revision:
        # A newly created session or an older inline state awaiting its first successful save.
        return SessionWindow(sid, 0, len(state["messages"]), 0, state, [])
    count = row["message_count"]
    offset = max(0, count - HISTORY_MESSAGES) if recent else 0
    if (
        offset
        and db.execute(
            "SELECT count(*) FROM messages WHERE session_id=? AND message_id<=?", (sid, offset)
        ).fetchone()[0]
        != offset
    ):
        raise ValueError("Missing earlier session messages")
    messages: list[dict[str, Any]] = []
    for mid, raw, checksum in db.execute(
        "SELECT message_id,payload,digest FROM messages WHERE session_id=? AND message_id>? ORDER BY message_id",
        (sid, offset),
    ):
        if not isinstance(raw, str) or digest(raw) != checksum or mid != offset + len(messages) + 1:
            raise ValueError("Session message sequence or digest mismatch")
        messages.append(json.loads(raw))
    if offset + len(messages) != count:
        raise ValueError("Missing session messages")
    state["messages"] = validate_messages(messages)
    state["research_memory"], damaged = restore_snapshot(db, sid, revision, state["memory_mode"])
    if damaged:
        state["memory_recovery"] = "previous" if state["research_memory"] else "empty"
    return SessionWindow(sid, revision, count, offset, state, damaged)


def persist(
    db: sqlite3.Connection,
    saved: SessionWindow,
    state: dict[str, Any],
    *,
    title: str | None = None,
) -> None:
    sid = saved.session_id
    revision = saved.revision + 1
    data = validate_state(state)
    memory = data.pop("research_memory")
    messages = data.pop("messages")
    count = saved.offset + len(messages)
    start = saved.message_count if saved.revision else 0
    if count < start:
        raise ValueError("Cannot truncate session messages")
    # No transcript, trace history or search results in the session header.
    data.pop("retrieval_state")
    changed = db.execute(
        """UPDATE sessions SET state=?, revision=?,message_count=?,
            title=CASE WHEN title='新会话' THEN COALESCE(?,title) ELSE title END
            WHERE id=? AND revision=?""",
        (encode(data), revision, count, title, sid, saved.revision),
    )
    if changed.rowcount != 1:
        raise ValueError("Session revision has changed")
    for mid, message in enumerate(messages[start - saved.offset :], start + 1):
        raw = encode(message)
        db.execute(
            "INSERT INTO messages(session_id,message_id,payload,digest) VALUES (?,?,?,?)",
            (sid, mid, raw, digest(raw)),
        )
    quarantine(db, sid, saved.damaged)
    save_snapshot(db, sid, revision, memory, data["memory_mode"])


def save_turn(
    db: sqlite3.Connection,
    saved: SessionWindow,
    job: str,
    state: AgentState,
    trace: TurnTrace,
    public: dict[str, Any],
) -> None:
    db.execute("BEGIN IMMEDIATE")
    changed = db.execute(
        """UPDATE jobs SET status='completed', result=?
        WHERE id=? AND session_id=? AND kind='chat' AND status IN ('queued','running')""",
        (encode(public), job, saved.session_id),
    )
    if changed.rowcount != 1:
        raise ValueError("Job does not belong to this open session turn")
    count = saved.offset + len(state.messages)
    if count - saved.message_count not in (0, 2):
        raise ValueError("Expected a complete message pair")
    payload = trace.to_dict()
    if count != saved.message_count:
        if [m.get("role") for m in state.messages[-2:]] != ["user", "assistant"]:
            raise ValueError("Invalid message pair")
        payload["message_ids"] = [count - 1, count]
    compact = compact_trace(payload, state.messages, offset=saved.offset)
    check_links(compact, count)
    persist(db, saved, vars(state), title=trace.user_message[:40])
    db.execute("INSERT INTO job_traces(job_id,trace) VALUES (?,?)", (job, encode(compact)))


def check_session(db: sqlite3.Connection, row: sqlite3.Row) -> list[str]:
    sid = row["id"]
    issues: list[str] = []
    if paper_scope(row) == []:
        issues.append("invalid_paper_scope")
    try:
        saved = read_session(db, row, recent=False)
    except (TypeError, ValueError):
        return ["invalid_session_or_messages"]
    if saved.damaged:
        issues.append("invalid_memory_snapshot")
    if not saved.revision:
        from pipeline.memory import restore_session_memory

        if restore_session_memory(saved.state["research_memory"], saved.state["memory_mode"])[1]:
            issues.append("invalid_legacy_memory")
    for (revision,) in db.execute(
        "SELECT revision FROM memory_snapshots WHERE session_id=?", (sid,)
    ):
        if (
            revision > saved.revision
            or restore_snapshot(db, sid, revision, saved.state["memory_mode"])[1]
        ):
            issues.append(f"invalid_snapshot:{revision}")
    for key, raw in db.execute(
        "SELECT fact_key,payload FROM research_facts WHERE session_id=?", (sid,)
    ):
        if not isinstance(raw, str) or digest(raw) != key:
            issues.append("invalid_fact")
    for job, raw in db.execute(
        """SELECT j.id,t.trace FROM jobs j LEFT JOIN job_traces t ON j.id=t.job_id
            WHERE j.kind='chat' AND j.status='completed' AND j.session_id=?""",
        (sid,),
    ):
        try:
            value = json.loads(raw)
            TurnTrace.from_dict(value)
            check_links(value, saved.message_count)
        except (KeyError, TypeError, ValueError, AttributeError):
            issues.append(f"invalid_trace:{job}")
    return issues
