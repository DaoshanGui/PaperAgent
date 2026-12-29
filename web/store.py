"""SQLite persistence. Model state stays private; jobs store reader-facing results."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from domain.execution import checkpoint
from pipeline.profile import LABELS, MAX_LENGTH, ProfileInputError
from web import session_store
from web import extensions
from web.migrations import migrate


class ScopeUnavailable(ValueError):
    """The session's saved selection can no longer be used for research."""


def _header(row):
    result = {"id": row["id"], "title": row["title"]}
    ids = session_store.paper_scope(row)
    if ids is not None:
        result["paper_ids"] = ids
    return result


class ProfileChanged(ValueError):
    """An editor saved against an older version of this field."""


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


class Store:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "workspace.sqlite3"
        with self.connect() as db:
            migrate(db)
            extensions.install(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def recover_jobs(self):
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET status='error', error=? WHERE status IN ('queued','running')",
                ("服务已重启，本次任务未完成。请重新提交。",),
            )

    def setting(self, key):
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def sessions(self):
        with self.connect() as db:
            return [
                {
                    **_header(r),
                    "created_at": r["created_at"],
                    **{key: True for key in ("pinned", "archived") if r[key]},
                }
                for r in db.execute(
                    """SELECT s.id,title,created_at,paper_ids,pinned,archived FROM sessions s
                    LEFT JOIN session_flags f ON s.id=f.session_id
                    ORDER BY coalesce(pinned,0) DESC,created_at DESC,s.rowid DESC"""
                )
            ]

    @staticmethod
    def _profile(db):
        fields = {row["field"]: dict(row) for row in db.execute("SELECT * FROM profile_fields")}
        setting = db.execute("SELECT value FROM settings WHERE key='reading_hints'").fetchone()
        return {"fields": fields, "reading_hints": setting is None or setting[0] == "on"}

    def profile(self):
        with self.connect() as db:
            return self._profile(db)

    def update_profile(self, changes, *, expected=None):
        """Apply one user message atomically, or one edit against its displayed revision."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            checkpoint()
            for change in changes:
                if change.field not in LABELS:
                    raise ValueError("未知的档案字段。")
                row = db.execute(
                    "SELECT value,revision FROM profile_fields WHERE field=?", (change.field,)
                ).fetchone()
                if (
                    expected is not None
                    and (row["revision"] if row else None) != expected[change.field]
                ):
                    raise ProfileChanged("这项记忆刚被修改。请核对最新内容，再保存你的改动。")
                value = change.value.strip()
                if change.append and row:
                    if value in row["value"].splitlines():
                        continue
                    value = row["value"] + "\n" + value
                if row and row["value"] == value:
                    continue
                if len(value) > MAX_LENGTH:
                    raise ProfileInputError(
                        f"每项长期记忆最多 {MAX_LENGTH} 个字符，请在「个人档案」中精简后保存。"
                    )
                db.execute("DELETE FROM profile_fields WHERE field=?", (change.field,))
                if value:
                    db.execute(
                        "INSERT INTO profile_fields(field,value,quote,revision) VALUES (?,?,?,?)",
                        (change.field, value, change.quote, uuid4().hex),
                    )
            return self._profile(db)

    def set_reading_hints(self, enabled):
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO settings(key,value) VALUES ('reading_hints',?)",
                ("on" if enabled else "off",),
            )
            return self._profile(db)

    def create_session(self, paper_ids=None):
        session = {"id": uuid4().hex, "title": "新会话"}
        if paper_ids is not None:
            session["paper_ids"] = paper_ids
        with self.connect() as db:
            db.execute(
                "INSERT INTO sessions(id,title,paper_ids) VALUES (?,?,?)",
                (
                    session["id"],
                    session["title"],
                    dumps(paper_ids) if paper_ids is not None else None,
                ),
            )
        return session

    @staticmethod
    def _row(db, session_id):
        row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise KeyError(session_id)
        return row

    def session(self, session_id):
        """Compatibility export. The model and Web metrics use load_session instead."""
        with self.connect() as db:
            db.execute("BEGIN")
            row = self._row(db, session_id)
            value = dict(row)
            if row["revision"]:
                value["state"] = dumps(session_store.read_session(db, row, recent=False).state)
            return value

    def load_session(self, session_id):
        with self.connect() as db:
            db.execute("BEGIN")
            return session_store.read_session(db, self._row(db, session_id), recent=True)

    def session_header(self, session_id):
        with self.connect() as db:
            row = self._row(db, session_id)
            return _header(row)

    def save_turn(self, saved, job, state, trace, public):
        with self.connect() as db:
            session_store.save_turn(db, saved, job, state, trace, public)

    def check_session(self, session_id):
        with self.connect() as db:
            db.execute("BEGIN")
            return session_store.check_session(db, self._row(db, session_id))

    def add_job(self, kind, payload, session_id=None):
        job_id = uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO jobs(id,kind,session_id,input) VALUES (?,?,?,?)",
                (job_id, kind, session_id, dumps(payload)),
            )
        return job_id

    def job(self, job_id: str) -> dict[str, Any]:
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self.public_job(row)

    @staticmethod
    def public_job(row):
        result = json.loads(row["result"]) if row["result"] else None
        if isinstance(result, dict) and "citations" not in result:
            # Legacy jobs stored merged paper locations, with no per-button ownership.
            for ref in result.get("references", []):
                ref["precision"] = "paper"
        return {
            "id": row["id"],
            "kind": row["kind"],
            "session_id": row["session_id"],
            "status": row["status"],
            "created_at": row["created_at"],
            "question": json.loads(row["input"]).get("question", ""),
            "online_enabled": json.loads(row["input"]).get("online_enabled", False),
            "result": result,
            "error": row["error"],
        }

    def usage_totals(self, session_id):
        with self.connect() as db:
            row = db.execute(
                """
                SELECT coalesce(sum(json_extract(result,'$.usage.call_count')),0) AS call_count,
                       coalesce(sum(json_extract(result,'$.usage.call_count')
                                   - json_extract(result,'$.usage.reported_calls')),0) AS unreported_calls,
                       count(*) - count(json_extract(result,'$.usage.call_count')) AS untracked_turns
                FROM jobs WHERE session_id=? AND status IN ('completed','error')
            """,
                (session_id,),
            ).fetchone()
            return dict(row)

    def jobs(self, session_id=None, *, after=None, before=None, limit=None):
        with self.connect() as db:
            if session_id:
                cursor = 0
                if after or before:
                    match = db.execute(
                        "SELECT rowid FROM jobs WHERE session_id=? AND id=?",
                        (session_id, after or before),
                    ).fetchone()
                    if not match:
                        raise KeyError(after or before)
                    cursor = match[0]
                op = "<" if before else ">"
                suffix = f" DESC LIMIT {int(limit)}" if limit else ""
                rows = db.execute(
                    f"SELECT * FROM jobs WHERE session_id=? AND rowid{op}? ORDER BY rowid{suffix}",
                    (session_id, cursor),
                )
                if limit:
                    rows = reversed(rows.fetchall())
            else:
                rows = db.execute(
                    """SELECT * FROM jobs WHERE kind!='chat' AND (
                           status IN ('queued','running') OR rowid IN (
                             SELECT rowid FROM jobs WHERE kind!='chat' ORDER BY rowid DESC LIMIT 20
                           )
                       ) ORDER BY rowid DESC"""
                )
            return [self.public_job(row) for row in rows]

    def update_job(self, job_id, status, *, result=None, error=None):
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET status=?,result=?,error=? WHERE id=?",
                (status, dumps(result) if result is not None else None, error, job_id),
            )
