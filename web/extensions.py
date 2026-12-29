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
    db.execute("""CREATE TABLE IF NOT EXISTS projects(
        id TEXT PRIMARY KEY,title TEXT NOT NULL, goal TEXT NOT NULL, tasks TEXT NOT NULL,
        revision INTEGER NOT NULL DEFAULT 1, archived INTEGER NOT NULL DEFAULT 0)""")
    for name, target in (
        ("papers", "papers"),
        ("sessions", "sessions"),
        ("notes", "paper_notes"),
        ("figures", "figure_notes"),
    ):
        db.execute(f"""CREATE TABLE IF NOT EXISTS project_{name}(
            project TEXT REFERENCES projects(id) ON DELETE CASCADE,
            resource TEXT REFERENCES {target}(id) ON DELETE CASCADE,
            PRIMARY KEY(project,resource))""")
    db.execute("""CREATE TABLE IF NOT EXISTS matrices(
        project TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
        dimensions TEXT NOT NULL, cells TEXT NOT NULL, revision INTEGER NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS api_calls(
        id TEXT PRIMARY KEY, day TEXT NOT NULL, job TEXT, session TEXT, paper TEXT,
        stage TEXT, model TEXT, status TEXT, input INTEGER, output INTEGER,
        reserve_input INTEGER, reserve_output INTEGER, input_rate TEXT, output_rate TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS calls_by_day ON api_calls(day)")
    db.execute("CREATE INDEX IF NOT EXISTS calls_by_job ON api_calls(job)")
    local_search.install(db)
