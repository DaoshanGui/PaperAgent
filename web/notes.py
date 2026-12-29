"""Paper-scoped notes anchored to Unicode character offsets in the original pages."""

import json
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from domain.contracts import SessionStore
from web.documents import DocumentProcessor


class NoteCitation(BaseModel):
    job_id: str = Field(min_length=1, max_length=100)
    citation_id: int = Field(ge=1)


class Anchor(BaseModel):
    page: int = Field(ge=1)
    start: int = Field(ge=0)
    quote: str = Field(min_length=1, max_length=12000)


class NoteText(BaseModel):
    claim: str = Field(default="", max_length=12000)
    comment: str = Field(default="", max_length=12000)


class NoteEdit(NoteText):
    expected: NoteText | None = None


class NewNote(NoteText):
    citation: NoteCitation | None = None
    anchors: list[Anchor] = Field(min_length=1, max_length=32)


def resolve_citation(store: SessionStore, paper_id: str, version: str, note: NewNote) -> str:
    """Bind saved excerpts to the exact source ranges of the selected answer button."""
    source = note.citation
    if source is None:
        return note.claim.strip()
    job = store.job(source.job_id)
    result = job.get("result") or {}
    cited = next(
        (
            item
            for item in result.get("citations", [])
            if item["id"] == source.citation_id and item["paper_id"] == paper_id
        ),
        None,
    )
    if not cited or cited["precision"] != "span":
        raise HTTPException(422, "这条引用没有可核实的原文位置。")
    if version != cited["document_version"]:
        raise HTTPException(409, "原文版本已变化，请重新选择摘录。")
    ranges = [
        {"page": a.page, "start": a.start, "end": a.start + len(a.quote)} for a in note.anchors
    ]
    if ranges != cited["locations"]:
        raise HTTPException(422, "摘录与这条引用的原文位置不一致。")
    return note.claim.strip() or cited["claim"]


def recent_notes(store):
    """A bounded preview of the latest anchored notes for the home view."""
    with store.connect() as db:
        rows = db.execute(
            "SELECT id,paper_id,comment,claim,anchors FROM paper_notes "
            "WHERE json_array_length(anchors)>0 ORDER BY rowid DESC LIMIT 3"
        )
        items = []
        for row in rows:
            anchors = json.loads(row["anchors"])
            first = anchors[0]
            text = row["comment"] or row["claim"] or first["quote"]
            items.append({
                "id": row["id"],
                "paper_id": row["paper_id"],
                "page": first["page"],
                "text": text[:120],
            })
        return items


def notes_router(library, store):
    router = APIRouter(prefix="/api/papers/{paper_id}/notes")

    @router.get("")
    def list_notes(paper_id: str):
        library.paper(paper_id)
        with store.connect() as db:
            rows = db.execute(
                "SELECT n.id,n.anchors,n.claim,n.comment,s.job_id,s.citation_id,s.document_version "
                "FROM paper_notes n LEFT JOIN note_sources s ON s.note_id=n.id "
                "WHERE n.paper_id=? ORDER BY n.rowid DESC",
                (paper_id,),
            )
            notes = []
            for row in rows:
                item = {
                    "id": row["id"],
                    "claim": row["claim"],
                    "comment": row["comment"],
                    "anchors": json.loads(row["anchors"]),
                }
                if row["job_id"]:
                    item["citation"] = {"job_id": row["job_id"], "citation_id": row["citation_id"]}
                    item["document_version"] = row["document_version"]
                notes.append(item)
            return notes

    @router.post("", status_code=201)
    def add_note(paper_id: str, note: NewNote):
        row = library.paper(paper_id)
        version = DocumentProcessor.identity(row).document_version if note.citation else ""
        claim = resolve_citation(store, paper_id, version, note)
        try:
            pages = {
                n: DocumentProcessor.pages(row, page_number=n)[0]["text"]
                for n in {a.page for a in note.anchors}
            }
        except KeyError as exc:
            raise HTTPException(422, "摘录页码无效，请重新选择。") from exc
        for anchor in note.anchors:
            source = pages.get(anchor.page, "")
            if (
                not anchor.quote.strip()
                or source[anchor.start : anchor.start + len(anchor.quote)] != anchor.quote
            ):
                raise HTTPException(422, "摘录与该页原文不一致，请重新选择。")
        note_id = uuid4().hex
        anchors = json.dumps([a.model_dump() for a in note.anchors], ensure_ascii=False)
        with store.connect() as db:
            db.execute(
                "INSERT INTO paper_notes(id,paper_id,anchors,claim,comment) VALUES (?,?,?,?,?)",
                (note_id, paper_id, anchors, claim, note.comment.strip()),
            )
            if note.citation:
                db.execute(
                    "INSERT INTO note_sources(note_id,job_id,citation_id,document_version) "
                    "VALUES (?,?,?,?)",
                    (note_id, note.citation.job_id, note.citation.citation_id, version),
                )
        return {"id": note_id}

    def current(db, paper_id: str, note_id: str, expected: NoteText | None):
        # The reader and the center can edit the same note from separate tabs.
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT claim,comment FROM paper_notes WHERE paper_id=? AND id=?",
            (paper_id, note_id),
        ).fetchone()
        if row is None:
            raise KeyError(note_id)
        if expected and (row["claim"], row["comment"]) != (expected.claim, expected.comment):
            raise HTTPException(409, "笔记已在其他页面修改，请重新打开并核对。")

    @router.patch("/{note_id}")
    def edit_note(paper_id: str, note_id: str, note: NoteEdit):
        with store.connect() as db:
            current(db, paper_id, note_id, note.expected)
            db.execute(
                "UPDATE paper_notes SET claim=?, comment=? WHERE paper_id=? AND id=?",
                (note.claim.strip(), note.comment.strip(), paper_id, note_id),
            )
        return {"id": note_id}

    @router.delete("/{note_id}")
    def delete_note(paper_id: str, note_id: str, expected: NoteText | None = None):
        with store.connect() as db:
            current(db, paper_id, note_id, expected)
            db.execute("DELETE FROM paper_notes WHERE paper_id=? AND id=?", (paper_id, note_id))
        return {"deleted": True}

    return router
