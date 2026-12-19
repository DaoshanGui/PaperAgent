"""Content-addressed paper facts and the two most recent readable session snapshots."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from pipeline.memory import ResearchMemory


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def save_snapshot(db: sqlite3.Connection, sid: str, revision: int, value: Any, mode: str) -> None:
    data: dict[str, Any] = {}
    if value:
        memory = ResearchMemory.from_dict(value, mode).to_dict()
        memory.pop("budget", None)  # Derived from the reconstructed archive.
        refs: list[dict[str, Any]] = []
        records = {}
        for original in memory.pop("facts"):
            fact = dict(original)
            if fact.get("kind") != "audited_claim":
                refs.append({"legacy": fact})
                continue
            ref = {}
            if "last_used_turn" in fact:
                ref["last_used_turn"] = fact.pop("last_used_turn")
            raw = encode(fact)
            key = digest(raw)
            records[key] = raw
            refs.append({**ref, "key": key})
        db.executemany(
            "INSERT OR IGNORE INTO research_facts(session_id,fact_key,payload) VALUES (?,?,?)",
            ((sid, key, raw) for key, raw in records.items()),
        )
        data = {"memory": memory, "facts": refs}
    payload = encode(data)
    db.execute(
        "INSERT INTO memory_snapshots(session_id,revision,payload,digest) VALUES (?,?,?,?)",
        (sid, revision, payload, digest(payload)),
    )
    db.execute(
        """DELETE FROM memory_snapshots WHERE session_id=? AND revision NOT IN
            (SELECT revision FROM memory_snapshots WHERE session_id=? ORDER BY revision DESC LIMIT 2)""",
        (sid, sid),
    )


def _unpack(db: sqlite3.Connection, sid: str, raw: str, expected: str, mode: str) -> dict[str, Any]:
    if not isinstance(raw, str) or digest(raw) != expected:
        raise ValueError("Bad snapshot checksum")
    value = json.loads(raw)
    if value == {}:
        return {}
    facts = []
    # Use batched lookups so historical, already compressed facts stay out of the prompt.
    refs = value["facts"]
    for start in range(0, len(refs), 400):
        batch = refs[start : start + 400]
        keys = [ref["key"] for ref in batch if "key" in ref]
        sql = (
            "SELECT fact_key,payload FROM research_facts WHERE session_id=? AND fact_key IN ("
            + ",".join("?" for _ in keys)
            + ")"
        )
        rows = dict(db.execute(sql, [sid, *keys])) if keys else {}
        for ref in batch:
            if "legacy" in ref:
                facts.append(ref["legacy"])
                continue
            payload = rows[ref["key"]]
            if not isinstance(payload, str) or digest(payload) != ref["key"]:
                raise ValueError("Bad research fact checksum")
            fact = json.loads(payload)
            if "last_used_turn" in ref:
                fact["last_used_turn"] = ref["last_used_turn"]
            facts.append(fact)
    return ResearchMemory.from_dict({**value["memory"], "facts": facts}, mode).to_dict()


def restore_snapshot(
    db: sqlite3.Connection,
    sid: str,
    revision: int,
    mode: str,
) -> tuple[dict[str, Any], list[int]]:
    bad: list[int] = []
    for row in db.execute(
        "SELECT revision,payload,digest FROM memory_snapshots WHERE session_id=? AND revision<=? ORDER BY revision DESC",
        (sid, revision),
    ):
        version, raw, expected = row
        if version != revision and not bad:
            bad.append(revision)
        try:
            return _unpack(db, sid, raw, expected, mode), bad
        except (ValueError, TypeError, KeyError, AttributeError):
            bad.append(version)
    return {}, bad or [revision]


def quarantine(db: sqlite3.Connection, sid: str, revisions: list[int]) -> None:
    """Quarantine only on successful writes. Opening a session never changes the evidence."""
    for revision in revisions:
        db.execute(
            """INSERT INTO damaged_snapshots(session_id,revision,payload,digest)
          SELECT session_id,revision,payload,digest FROM memory_snapshots WHERE session_id=? AND revision=?""",
            (sid, revision),
        )
        db.execute(
            "DELETE FROM memory_snapshots WHERE session_id=? AND revision=?", (sid, revision)
        )
    if revisions:
        for key, payload in db.execute(
            "SELECT fact_key,payload FROM research_facts WHERE session_id=?", (sid,)
        ).fetchall():
            if not isinstance(payload, str) or digest(payload) != key:
                db.execute(
                    "INSERT INTO damaged_facts(session_id,fact_key,payload) VALUES (?,?,?)",
                    (sid, key, payload),
                )
                db.execute(
                    "DELETE FROM research_facts WHERE session_id=? AND fact_key=?", (sid, key)
                )
