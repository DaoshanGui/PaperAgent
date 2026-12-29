"""Derived trigram index. Short strings and older SQLite keep literal matching."""

import json
import sqlite3

from web.search_text import fold


def install(db: sqlite3.Connection) -> None:
    try:
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS local_search USING fts5("
            "kind UNINDEXED, owner UNINDEXED, body, tokenize='trigram')"
        )
        db.execute("SELECT rowid FROM local_search LIMIT 0")
    except sqlite3.OperationalError as error:
        if not any(key in str(error) for key in ("tokenizer", "module", "fts5")):
            raise
        return
    initial = not db.execute("SELECT 1 FROM sqlite_master WHERE name='search_dirty'").fetchone()
    db.execute("CREATE TABLE IF NOT EXISTS search_dirty(kind, owner, PRIMARY KEY(kind,owner))")
    sources = (
        ("papers", "papers", "id"),
        ("jobs", "turns", "id"),
        ("paper_notes", "notes", "id"),
        ("note_labels", "notes", "note_id"),
    )
    for table, kind, key in sources:
        if initial:
            db.execute(f"INSERT OR IGNORE INTO search_dirty SELECT ?,{key} FROM {table}", (kind,))
        for op, ref in (("INSERT", "new"), ("UPDATE", "new"), ("DELETE", "old")):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS search_{table}_{op} AFTER {op} ON {table}
                BEGIN INSERT INTO search_dirty VALUES('{kind}',{ref}.{key}) ON CONFLICT DO NOTHING; END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS search_titles AFTER UPDATE OF metadata ON papers
        BEGIN INSERT INTO search_dirty SELECT 'notes',id FROM paper_notes
        WHERE paper_id=new.id ON CONFLICT DO NOTHING; END""")


def _refresh(db: sqlite3.Connection, kind: str) -> None:
    from web.search import AnswerText

    dirty = "SELECT owner FROM search_dirty WHERE kind=?"
    if not db.execute(dirty + " LIMIT 1", (kind,)).fetchone():
        return
    db.execute(f"DELETE FROM local_search WHERE kind=? AND owner IN ({dirty})", (kind, kind))
    sql = {
        "papers": "SELECT id,text FROM papers WHERE id",
        "notes": """SELECT n.id, coalesce(json_extract(p.metadata,'$.title'),p.id),
            n.claim,n.comment,l.topic,n.anchors FROM paper_notes n JOIN papers p ON p.id=n.paper_id
            LEFT JOIN note_labels l ON l.note_id=n.id WHERE n.id""",
        "turns": """SELECT id,json_extract(input,'$.question'),json_extract(result,'$.answer_html')
            FROM jobs WHERE kind='chat' AND status='completed' AND json_valid(input)
            AND json_valid(result) AND id""",
    }[kind]

    def entries():
        for owner, *parts in db.execute(f"{sql} IN ({dirty})", (kind,)):
            if kind == "turns":
                answer = AnswerText()
                answer.feed(str(parts.pop() or ""))
                answer.close()
                parts.append("".join(answer.parts))
            elif kind == "notes":
                parts.extend([a["quote"] for a in json.loads(parts.pop())])
            yield kind, owner, fold("\n".join(str(part or "") for part in parts))

    db.executemany("INSERT INTO local_search VALUES(?,?,?)", entries())
    db.execute("DELETE FROM search_dirty WHERE kind=?", (kind,))


def candidates(db: sqlite3.Connection, kind: str, terms: list[str]) -> tuple[str, list[str]]:
    phrases = ['"' + t.replace('"', '""') + '"' for t in terms if len(t) >= 3 and "\0" not in t]
    if (
        not phrases
        or not db.execute("SELECT 1 FROM sqlite_master WHERE name='search_dirty'").fetchone()
    ):
        return "1", []
    try:
        _refresh(db, kind)
        db.execute("SELECT rowid FROM local_search LIMIT 0")
    except sqlite3.OperationalError as error:
        if "module" not in str(error) and "tokenizer" not in str(error):
            raise
        return "1", []
    key = {"papers": "id", "turns": "j.id", "notes": "n.id"}[kind]
    return (
        key + " IN (SELECT owner FROM local_search WHERE kind=? AND local_search MATCH ?)",
        [kind, " AND ".join(phrases)],
    )
