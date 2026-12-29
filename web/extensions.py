"""Additive workspace features kept separate from the transcript schema."""

import sqlite3

from web import local_search


def install(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS session_flags(
        session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
        pinned INTEGER DEFAULT 0, archived INTEGER DEFAULT 0)""")
    local_search.install(db)
