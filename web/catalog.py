"""User metadata, immutable editions and reversible library changes."""

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from corpus.pdf_text import PDF_LOCK
from web.search_text import fold


class Form(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Metadata(Form):
    title: str = Field(min_length=1, max_length=800)
    authors: str = Field(max_length=5000, default="")
    published: str = Field(max_length=60, default="")
    venue: str = Field(max_length=400, default="")
    doi: str = Field(max_length=256, default="")
    series: str = Field(max_length=160, default="")
    edition: str = Field(max_length=80, default="")
    revision: int = Field(ge=0)


class Batch(Form):
    ids: list[str] = Field(min_length=1, max_length=2000)
    reading: Literal["未读", "在读", "已读"] | None = None
    removed: bool | None = None
    category: str | None = Field(default=None, max_length=48)
    favorite: bool | None = None


class ReferenceFile(Form):
    text: str = Field(min_length=1, max_length=1_000_000)


def pdf_fields(path: Path) -> dict:
    if path.suffix.lower() != ".pdf":
        return {}
    import pymupdf

    with PDF_LOCK, pymupdf.open(path) as doc:
        fields = doc.metadata or {}
    title = (fields.get("title") or "").strip()
    authors = (fields.get("author") or "").strip()
    result = {}
    if title and title.lower() not in {"untitled", "unknown"}:
        result["title"] = title[:800]
    if authors:
        result["authors"] = [a.strip() for a in authors.split(";") if a.strip()]
    return result


def _bib_entries(text):
    # Balanced braces preserve nested LaTeX capitalization. Never evaluate macros.
    start = re.compile(r"@\w+\s*[{(][^,{}()]*,")
    field = re.compile(r"([\w-]+)\s*=\s*")
    pos = 0
    while entry := start.search(text, pos):
        pos = entry.end()
        record = {}
        while pos < len(text):
            while pos < len(text) and text[pos] in ", \r\n\t":
                pos += 1
            key = field.match(text, pos)
            if not key or key.end() >= len(text):
                break
            pos = key.end()
            start_char = text[pos]
            if start_char in '{"':
                depth = 1
                pos += 1
                begin = pos
                while pos < len(text) and depth:
                    c = text[pos]
                    if c == "\\":
                        pos += 2
                        continue
                    if start_char == '"':
                        depth -= int(c == '"')
                    else:
                        depth += int(c == "{") - int(c == "}")
                    pos += 1
                if depth:
                    raise HTTPException(422, "参考文献字段不完整。")
                value = text[begin : pos - 1]
            else:
                begin = pos
                while pos < len(text) and text[pos] not in ",})":
                    pos += 1
                value = text[begin:pos]
            record[key[1].lower()] = " ".join(value.replace("{", "").replace("}", "").split())
        yield record


def references(text):
    if re.search(r"^TY  -", text, re.M):
        fields = {
            "TI": "title",
            "T1": "title",
            "AU": "author",
            "A1": "author",
            "PY": "year",
            "Y1": "year",
            "JO": "journal",
            "T2": "journal",
            "JF": "journal",
            "DO": "doi",
        }
        entries = []
        for item in re.split(r"^ER  -", text, flags=re.M):
            record = {}
            for tag, val in re.findall(r"^(\w\w)  -[ \t]*(.*)$", item, re.M):
                if tag in fields:
                    name = fields[tag]
                    if name == "author" and name in record:
                        val = record[name] + " and " + val
                    record[name] = val.strip()
            entries.append(record)
    else:
        entries = _bib_entries(text)
    result = []
    for r in entries:
        if r.get("title"):
            result.append(
                dict(
                    title=r["title"],
                    authors=re.sub(r"\s+and\s+", "; ", r.get("author", "")),
                    published=r.get("year", "").split("/")[0],
                    venue=r.get("journal") or r.get("booktitle", ""),
                    doi=r.get("doi", ""),
                )
            )
    if not result:
        raise HTTPException(422, "请检查 BibTeX 或 RIS 文件中的标题。")
    return result


def catalog(db: sqlite3.Connection) -> list[dict]:
    result = []
    identities = defaultdict(set)
    groups = defaultdict(list)
    for row in db.execute("""SELECT p.id,p.metadata,c.* FROM papers p
                         LEFT JOIN catalog c ON c.paper_id=p.id ORDER BY p.rowid DESC"""):
        pid = row["id"]
        m = json.loads(row["metadata"])
        authors = m.get("authors") or []
        title = m.get("title") or pid
        doi = str(m.get("doi") or "").strip()
        series = row["series"] or ""
        item = dict(
            id=pid,
            title=title,
            authors="; ".join(authors) if isinstance(authors, list) else authors,
            doi=doi,
            published=m.get("published") or "",
            venue=m.get("venue") or "",
            series=series,
            edition=row["edition"] or "",
            reading=row["reading"] or "未读",
            revision=row["revision"] or 0,
            removed=bool(row["removed"]),
        )
        result.append(item)
        if not item["removed"]:
            key = re.sub(r"[^\w]+", "", fold(title))
            if key:
                identities["title:" + key].add(pid)
            if doi:
                identities["doi:" + re.sub("^https?://(dx[.])?doi.org/", "", fold(doi))].add(pid)
            if series:
                groups[fold(series)].append(pid)
    matches = defaultdict(set)
    for group in identities.values():
        if len(group) > 1:
            for key in group:
                matches[key].update(group - {key})
    for item in result:
        item["similar"] = sorted(matches[item["id"]])
        item["versions"] = groups.get(fold(item["series"]), [])
    return result


def catalog_router(library):
    router = APIRouter(prefix="/api/catalog")

    @router.get("")
    def listing():
        with library.store.connect() as db:
            return catalog(db)

    @router.post("/parse")
    def parse(body: ReferenceFile):
        return references(body.text)

    @router.post("/batch")
    def batch(body: Batch):
        changes = body.model_dump(exclude_none=True)
        ids = changes.pop("ids")
        if not changes or len(ids) != len(set(ids)):
            raise HTTPException(422, "请选择不同的论文和批量操作。")
        with library._writer, library.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for pid in ids:
                if not db.execute("SELECT 1 FROM papers WHERE id=?", (pid,)).fetchone():
                    raise KeyError(pid)
                db.execute("INSERT OR IGNORE INTO catalog(paper_id) VALUES(?)", (pid,))
                for key in ("removed", "reading"):
                    if key in changes:
                        db.execute(
                            f"UPDATE catalog SET {key}=? WHERE paper_id=?", (changes[key], pid)
                        )
                for key in ("category", "favorite"):
                    if key in changes:
                        db.execute(
                            "INSERT OR IGNORE INTO paper_organization(paper_id) VALUES(?)", (pid,)
                        )
                        db.execute(
                            f"UPDATE paper_organization SET {key}=? WHERE paper_id=?",
                            (changes[key], pid),
                        )
            return {"updated": len(ids)}

    @router.put("/{paper_id}")
    def revise(paper_id: str, body: Metadata):
        with library._writer, library.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT metadata FROM papers WHERE id=?", (paper_id,)).fetchone()
            if not row:
                raise KeyError(paper_id)
            db.execute("INSERT OR IGNORE INTO catalog(paper_id) VALUES(?)", (paper_id,))
            m = json.loads(row[0])
            authors = [a.strip() for a in re.split("[;；]", body.authors) if a.strip()]
            diff = {
                k: v
                for k, v in dict(
                    title=body.title,
                    authors=authors,
                    published=body.published,
                    venue=body.venue,
                    doi=body.doi,
                ).items()
                if (m.get(k) or ([] if k == "authors" else "")) != v
            }
            if not db.execute(
                """UPDATE catalog SET series=?,edition=?,revision=revision+1,
                  pending=max(pending,?) WHERE paper_id=? AND revision=? AND removed=0""",
                (body.series, body.edition, int(bool(diff)), paper_id, body.revision),
            ).rowcount:
                raise HTTPException(409, "书目信息已变化，请重新打开。")
            if diff:
                m.update(diff)
                m["catalog_revision"] = body.revision + 1
                db.execute(
                    "UPDATE papers SET metadata=?,indexed=0 WHERE id=?",
                    (json.dumps(m, ensure_ascii=False), paper_id),
                )
        return {"reindex": bool(diff)}

    return router
