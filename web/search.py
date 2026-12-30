"""Local search over imported text, completed public turns and saved notes."""

import json
import sqlite3
from collections.abc import Iterator
from html.parser import HTMLParser
from itertools import islice
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, field_validator

from web.local_search import candidates
from web.note_center import NoteFilters, NoteQuery
from web.search_text import fold, original_offset
from web.store import Store


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid")

    q: str = Field(min_length=1, max_length=300)
    kind: Literal["all", "papers", "turns", "notes"] = "all"
    offset: int = Field(default=0, ge=0, le=100000000)
    limit: int = Field(default=5, ge=1, le=30)

    @field_validator("q")
    @classmethod
    def nonblank(cls, q: str) -> str:
        if not q.strip():
            raise ValueError("请输入搜索内容。")
        return q.strip()


class AnswerText(HTMLParser):
    """Extract visible text, never the href, citation IDs or other HTML attributes."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden = True
        elif tag == "br":
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden = False
        elif tag in {"p", "li", "td", "pre", "div", "h1", "h2", "h3", "blockquote"}:
            self.parts.append(" ")


def excerpt(text: str, terms: list[str]) -> str:
    compact = " ".join(text.split())
    folded = fold(compact)
    # Prefer the complete phrase; the individual words can also occur apart.
    index = folded.find(" ".join(terms))
    if index == -1:
        index = next((pos for term in terms if (pos := folded.find(term)) >= 0), 0)
    start = max(0, original_offset(compact, folded, index) - 42)
    end = min(len(compact), start + 145)
    return ("…" if start else "") + compact[start:end] + ("…" if end < len(compact) else "")


def papers(db: sqlite3.Connection, terms: list[str]) -> Iterator[dict[str, Any]]:
    # Searching the imported text also covers papers not yet in the vector index.
    where, args = candidates(db, "papers", terms)
    for row in db.execute(
        "SELECT id,metadata,text FROM papers WHERE id NOT IN (SELECT paper_id FROM catalog WHERE removed) AND "
        + where
        + " ORDER BY rowid DESC",
        args,
    ):
        body = fold(row["text"])
        if all(t in body for t in terms):
            title = json.loads(row["metadata"]).get("title") or row["id"]
            yield {"paper_id": row["id"], "title": title, "snippet": excerpt(row["text"], terms)}


def turns(db: sqlite3.Connection, terms: list[str]) -> Iterator[dict[str, Any]]:
    where, args = candidates(db, "turns", terms)
    rows = db.execute(
        f"""SELECT j.id, j.session_id, s.title, json_extract(j.input,'$.question') AS question,
                  json_extract(j.result,'$.answer_html') AS answer
           FROM jobs j JOIN sessions s ON s.id=j.session_id
           WHERE j.kind='chat' AND j.status='completed'
             AND json_valid(j.input) AND json_valid(j.result)
           AND {where} ORDER BY j.rowid DESC""",
        args,
    )
    for row in rows:
        question = str(row["question"] or "")
        answer = AnswerText()
        answer.feed(str(row["answer"] or ""))
        answer.close()
        body = "".join(answer.parts)
        combined = fold(question + "\n" + body)
        if all(t in combined for t in terms):
            question_text = fold(question)
            in_question = all(t in question_text for t in terms)
            yield {
                "session_id": row["session_id"],
                "job_id": row["id"],
                "title": question[:120] or row["title"],
                "field": "question" if in_question else "answer",
                "snippet": excerpt(question if in_question else body, terms),
            }


def notes(db: sqlite3.Connection, query: Search, terms: list[str]) -> Iterator[dict[str, Any]]:
    selection = NoteQuery(db, NoteFilters(q=query.q))
    for position, note in enumerate(selection.items(query.limit + 1, query.offset), query.offset):
        text = "\n".join([note["comment"], note["claim"], *(a["quote"] for a in note["anchors"])])
        paper = selection.papers[note["paper_id"]]
        yield {
            "note_id": note["id"],
            "paper_id": note["paper_id"],
            "position": position,
            "can_locate": bool(paper["has_original"] and note["anchors"]),
            "title": paper["title"],
            "topic": note["topic"],
            "color": note["color"],
            "snippet": excerpt(text, terms),
        }


def search_router(store: Store) -> APIRouter:
    router = APIRouter()

    @router.post("/api/search")
    def search(query: Search) -> dict[str, Any]:
        terms = fold(query.q).split()
        result = {}
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for kind, factory in (("papers", papers), ("turns", turns), ("notes", None)):
                if query.kind not in ("all", kind):
                    continue
                if factory is None:
                    rows = list(notes(db, query, terms))
                else:
                    rows = list(
                        islice(factory(db, terms), query.offset, query.offset + query.limit + 1)
                    )
                result[kind] = {"items": rows[: query.limit], "more": len(rows) > query.limit}
        return result

    return router
