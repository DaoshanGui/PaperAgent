"""Additive workspace features kept separate from the transcript schema."""

import sqlite3

from web import local_search


def install(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS session_flags(
        session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
        pinned INTEGER DEFAULT 0, archived INTEGER DEFAULT 0)""")
    db.execute("""CREATE TABLE IF NOT EXISTS catalog(
        paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
        reading TEXT NOT NULL DEFAULT '未读', series TEXT NOT NULL DEFAULT '',
        edition TEXT NOT NULL DEFAULT '', removed INTEGER NOT NULL DEFAULT 0,
        pending INTEGER NOT NULL DEFAULT 0, revision INTEGER NOT NULL DEFAULT 0)""")
    db.execute("""CREATE TABLE IF NOT EXISTS figure_notes(
        id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
        version TEXT NOT NULL, page INTEGER NOT NULL, x REAL, y REAL, width REAL, height REAL,
        caption TEXT NOT NULL)""")
    db.execute("CREATE INDEX IF NOT EXISTS figures_by_paper ON figure_notes(paper_id)")
    local_search.install(db)
