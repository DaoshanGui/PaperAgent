"""Check an existing workspace without running migrations or printing private content."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from web.migrations import VERSION
from web.session_store import check_session


def inspect_workspace(root: Path) -> dict[str, Any]:
    path = (root / "workspace.sqlite3").resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        problems: list[str] = []
        summary: dict[str, Any] = {"version": version, "issues": problems}
        if version != VERSION:
            problems.append("unsupported_workspace_version")
            return summary
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            problems.append("sqlite_check_failed")
        if db.execute("PRAGMA foreign_key_check").fetchone():
            problems.append("invalid_foreign_key")
        if db.execute("""SELECT 1 FROM jobs j LEFT JOIN sessions s ON j.session_id=s.id
                         WHERE j.kind='chat' AND s.id IS NULL""").fetchone():
            problems.append("orphan_chat")
        for table in (
            "sessions",
            "messages",
            "research_facts",
            "memory_snapshots",
            "damaged_snapshots",
            "damaged_facts",
            "job_traces",
        ):
            summary[table] = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for row in db.execute("SELECT * FROM sessions ORDER BY id"):
            problems.extend(f"{row['id']}:{issue}" for issue in check_session(db, row))
        return summary
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".paperagent"))
    args = parser.parse_args()
    try:
        result = inspect_workspace(args.data_dir)
    except sqlite3.Error:
        parser.error("Cannot read the workspace database or its schema")
    print(json.dumps(result, indent=2))
    return int(bool(result["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
