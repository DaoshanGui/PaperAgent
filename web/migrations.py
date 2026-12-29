"""Versioned workspace schema. All DDL and data conversion share a single transaction."""

from __future__ import annotations

import json
import sqlite3

from pipeline.memory import restore_session_memory
from pipeline.session import compact_trace
from web.session_store import persist, read_session
from web.snapshots import encode

VERSION = 4

INITIAL = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, session_id TEXT,
    status TEXT NOT NULL DEFAULT 'queued', input TEXT NOT NULL,
    result TEXT, error TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS job_traces (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    trace TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY, metadata TEXT NOT NULL,
    original TEXT, text TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS paper_notes (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id),
    anchors TEXT NOT NULL, claim TEXT NOT NULL, comment TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_by_paper ON paper_notes(paper_id);
CREATE TABLE IF NOT EXISTS note_sources (
    note_id TEXT PRIMARY KEY REFERENCES paper_notes(id) ON DELETE CASCADE,
    job_id TEXT NOT NULL, citation_id INTEGER NOT NULL,
    document_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS profile_fields (
    field TEXT PRIMARY KEY, value TEXT NOT NULL, quote TEXT NOT NULL,
    revision TEXT NOT NULL UNIQUE,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE IF NOT EXISTS reading_links (
    revision TEXT NOT NULL REFERENCES profile_fields(revision) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, start INTEGER NOT NULL, digest TEXT NOT NULL,
    model TEXT NOT NULL, result TEXT NOT NULL,
    PRIMARY KEY(revision,paper_id,page,start,digest,model)
);
"""

NORMALIZED = """
ALTER TABLE sessions ADD COLUMN revision INTEGER NOT NULL DEFAULT 0;
ALTER TABLE sessions ADD COLUMN message_count INTEGER NOT NULL DEFAULT 0;
CREATE TABLE messages (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    message_id INTEGER NOT NULL CHECK(message_id > 0), payload TEXT NOT NULL, digest TEXT NOT NULL,
    PRIMARY KEY(session_id,message_id)
);
CREATE TABLE research_facts (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    fact_key TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(session_id,fact_key)
);
CREATE TABLE memory_snapshots (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL,
    PRIMARY KEY(session_id,revision)
);
CREATE TABLE damaged_snapshots (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE damaged_facts (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    fact_key TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_by_session ON jobs(session_id);
"""

ORGANIZATION = """
ALTER TABLE sessions ADD COLUMN paper_ids TEXT;
CREATE TABLE paper_organization (
    paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    category TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    favorite INTEGER NOT NULL DEFAULT 0 CHECK(favorite IN (0,1))
);
"""


NOTE_LABELS = """
CREATE TABLE note_labels (
    note_id TEXT PRIMARY KEY REFERENCES paper_notes(id) ON DELETE CASCADE,
    topic TEXT NOT NULL DEFAULT '',
    color TEXT NOT NULL DEFAULT 'green' CHECK(color IN ('green','yellow','blue','pink','purple'))
);
"""


def statements(db: sqlite3.Connection, script: str) -> None:
    # sqlite3.executescript implicitly commits pending transactions.
    for statement in script.split(";"):
        if statement.strip():
            db.execute(statement)


def upgrade_sessions(db: sqlite3.Connection) -> None:
    statements(db, NORMALIZED)
    for row in db.execute("SELECT * FROM sessions"):
        try:
            saved = read_session(db, row, recent=False)
        except (ValueError, TypeError):
            continue  # Preserve malformed sessions verbatim for diagnosis.
        state = saved.state
        memory, error = restore_session_memory(state["research_memory"], state["memory_mode"])
        if error:
            continue  # The normal recovery path will isolate this value on the next successful turn.
        if state["research_memory"]:
            state["research_memory"] = memory.to_dict()
        persist(db, saved, state)
        for job, raw in db.execute(
            """SELECT t.job_id,t.trace FROM job_traces t JOIN jobs j
                                       ON j.id=t.job_id WHERE j.session_id=?""",
            (row["id"],),
        ):
            try:
                compact = compact_trace(json.loads(raw), state["messages"])
            except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                continue
            db.execute("UPDATE job_traces SET trace=? WHERE job_id=?", (encode(compact), job))


def migrate(db: sqlite3.Connection) -> None:
    if db.execute("PRAGMA user_version").fetchone()[0] > VERSION:
        raise ValueError("Unsupported workspace version")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("BEGIN IMMEDIATE")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > VERSION:
        raise ValueError("Unsupported workspace version")
    if version < 1:
        statements(db, INITIAL)
        db.execute("PRAGMA user_version=1")
    if version < 2:
        upgrade_sessions(db)
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Workspace migration found invalid foreign keys")
        db.execute("PRAGMA user_version=2")
    if version < 3:
        statements(db, ORGANIZATION)
        db.execute("PRAGMA user_version=3")
    if version < 4:
        statements(db, NOTE_LABELS)
        db.execute("PRAGMA user_version=4")
