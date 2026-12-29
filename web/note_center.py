"""Workspace note queries. List and download share a filter and a SQLite snapshot."""

import json
import sqlite3
import unicodedata
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from web.note_export import export_document
from web.presentation import public_url
from web.store import Store


class NoteFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q: str = Field(default="", max_length=300)
    paper_id: str | None = Field(default=None, min_length=1)
    category: str | None = None  # An empty category selects uncategorized papers.
    tag: str | None = Field(default=None, min_length=1)
    favorite: bool = False
    source: Literal["all", "citation", "highlight"] = "all"
    annotated: bool | None = None
    sort: Literal["newest", "oldest", "paper"] = "newest"


class NotePage(NoteFilters):
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=50)


class NoteExport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filters: NoteFilters = Field(default_factory=NoteFilters)
    format: Literal["markdown", "json"] = "markdown"
    note_ids: list[Annotated[str, Field(min_length=1)]] | None = Field(default=None, min_length=1)
    expected_count: int | None = Field(default=None, ge=1)

    @field_validator("note_ids")
    @classmethod
    def distinct_ids(cls, ids: list[str] | None) -> list[str]:
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Select one or more distinct notes")
        return ids


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _papers(db: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    # The filter menu is independent of pagination and contains only papers with notes.
    rows = db.execute(
        """SELECT p.id, p.metadata, p.original, o.category, o.tags, o.favorite, count(*) AS total
           FROM paper_notes n JOIN papers p ON p.id=n.paper_id
           LEFT JOIN paper_organization o ON o.paper_id=p.id GROUP BY p.id"""
    )
    papers = {}
    for row in rows:
        meta = json.loads(row["metadata"])
        papers[row["id"]] = {
            "id": row["id"],
            "title": meta.get("title") or row["id"],
            "source": public_url(
                meta.get("source_url") or meta.get("source") or meta.get("pdf_url")
            ),
            "category": row["category"] or "",
            "tags": json.loads(row["tags"] or "[]"),
            "favorite": bool(row["favorite"]),
            "has_original": bool(row["original"] and Path(row["original"]).is_file()),
            "count": row["total"],
        }
    return papers


def _paper_matches(paper: dict[str, Any], query: NoteFilters) -> bool:
    return (
        (not query.favorite or paper["favorite"])
        and (query.category is None or _fold(query.category) == _fold(paper["category"]))
        and (query.tag is None or _fold(query.tag) in {_fold(tag) for tag in paper["tags"]})
    )


class NoteQuery:
    def __init__(self, db: sqlite3.Connection, filters: NoteFilters, ids: list[str] | None = None):
        self.db = db
        self.papers = _papers(db)
        conditions: list[str] = []
        self.args: list[Any] = []
        if filters.paper_id is not None:
            conditions.append("n.paper_id=?")
            self.args.append(filters.paper_id)
        if filters.favorite or filters.category is not None or filters.tag is not None:
            allowed = {pid for pid, p in self.papers.items() if _paper_matches(p, filters)}
            db.create_function("paper_selected", 1, allowed.__contains__)
            conditions.append("paper_selected(n.paper_id)")
        if filters.source != "all":
            conditions.append(
                "s.note_id IS NOT NULL" if filters.source == "citation" else "s.note_id IS NULL"
            )
        if filters.annotated is not None:
            conditions.append("n.comment != ''" if filters.annotated else "n.comment = ''")
        if ids is not None:
            conditions.append("n.id IN (SELECT value FROM json_each(?))")
            self.args.append(json.dumps(ids))

        terms = _fold(filters.q).split()
        if terms or filters.sort == "paper":
            titles = {pid: _fold(p["title"]) for pid, p in self.papers.items()}

        if terms:

            def matches(pid: str, claim: str, comment: str, anchors: str) -> bool:
                # Match literal text, including punctuation, across all pages of a note.
                fields = [titles[pid], _fold(claim), _fold(comment)]
                fields.extend(_fold(a["quote"]) for a in json.loads(anchors))
                text = "\n".join(fields)
                return all(term in text for term in terms)

            db.create_function("matches_note", 4, matches)
            conditions.append("matches_note(n.paper_id,n.claim,n.comment,n.anchors)")

        self.source = "FROM paper_notes n LEFT JOIN note_sources s ON s.note_id=n.id"
        if conditions:
            self.source += " WHERE " + " AND ".join(conditions)
        self.order = "n.rowid DESC" if filters.sort == "newest" else "n.rowid ASC"
        if filters.sort == "paper":
            db.create_function("paper_title", 1, titles.__getitem__)
            self.order = (
                "paper_title(n.paper_id), n.paper_id, json_extract(n.anchors,'$[0].page'), "
                "json_extract(n.anchors,'$[0].start'), n.rowid"
            )

    def count(self) -> int:
        return int(self.db.execute("SELECT count(*) " + self.source, self.args).fetchone()[0])

    def items(self, limit: int = -1, offset: int = 0) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT n.id,n.paper_id,n.claim,n.comment,n.anchors,s.note_id IS NOT NULL AS cited "
            + self.source
            + " ORDER BY "
            + self.order
            + " LIMIT ? OFFSET ?",
            [*self.args, limit, offset],
        )
        return [
            {
                "id": row["id"],
                "paper_id": row["paper_id"],
                "source": "citation" if row["cited"] else "highlight",
                "anchors": json.loads(row["anchors"]),
                "claim": row["claim"],
                "comment": row["comment"],
            }
            for row in rows
        ]


def note_center_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api/notes")

    @router.get("")
    def list_notes(query: Annotated[NotePage, Query()]) -> dict[str, Any]:
        with store.connect() as db:
            db.execute("BEGIN")
            notes = NoteQuery(db, query)
            total = notes.count()
            pages = max(1, (total + query.page_size - 1) // query.page_size)
            page = min(query.page, pages)
            return {
                "items": notes.items(query.page_size, (page - 1) * query.page_size),
                "total": total,
                "page": page,
                "pages": pages,
                "papers": list(notes.papers.values()),
            }

    @router.post("/export")
    def download(body: NoteExport) -> Response:
        with store.connect() as db:
            db.execute("BEGIN")
            notes = NoteQuery(db, body.filters, body.note_ids)
            rows = notes.items()
        if (body.note_ids and len(rows) != len(body.note_ids)) or (
            body.expected_count is not None and len(rows) != body.expected_count
        ):
            raise HTTPException(409, "笔记或筛选结果已变化，请刷新后重新选择。")
        if not rows:
            raise HTTPException(404, "没有可导出的笔记。")
        return export_document(notes.papers, rows, body.format)

    return router
