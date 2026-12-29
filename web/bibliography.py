"""Portable bibliography from stored public metadata only. No metadata lookups online."""

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from retrieval.literature import arxiv_id
from web.presentation import public_url


def _line(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _link(value: Any) -> str:
    try:
        source = str(public_url(value))
        parsed = urlsplit(source)
        if parsed.hostname and parsed.username is None and not re.search(r'[\s<>"\\]', source):
            return source
    except ValueError:
        pass
    return ""


def metadata_for(db: sqlite3.Connection, ids: list[str]) -> dict[str, dict[str, Any]]:
    rows = db.execute(
        "SELECT id,metadata FROM papers WHERE id IN (SELECT value FROM json_each(?))",
        (json.dumps(ids),),
    )
    return {row["id"]: json.loads(row["metadata"]) for row in rows}


@dataclass(frozen=True)
class Reference:
    title: str
    authors: list[str]
    published: str
    venue: str
    source: str
    doi: str
    eprint: str
    kind: str
    key: str

    @property
    def citation(self) -> str:
        fields = ["、".join(self.authors), self.title, self.venue, self.published]
        if self.doi and self.doi not in self.source:
            fields.append("doi:" + self.doi)
        if self.source:
            fields.append(self.source)
        return ". ".join(
            field.rstrip(".") if field != self.source else field for field in fields if field
        )


def reference(pid: str, meta: dict[str, Any], saved: dict[str, Any]) -> Reference:
    def field(name: str) -> str:
        return _line(saved.get(name)) or _line(meta.get(name))

    authors = meta.get("authors", [])
    if isinstance(authors, str):
        authors = [authors]
    names = [name for a in authors if (name := _line(a))] if isinstance(authors, list) else []
    source = next(
        (
            url
            for item in (
                saved.get("source"),
                meta.get("source_url"),
                meta.get("source"),
                meta.get("pdf_url"),
            )
            if (url := _link(item))
        ),
        "",
    )
    try:
        eprint = arxiv_id(field("arxiv_id") or source)
    except ValueError:
        eprint = ""
    doi = field("doi")
    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        doi = ""
    title = field("title")
    slug = "".join(re.findall("[A-Za-z0-9]+", title))[:18] or "Paper"
    suffix = hashlib.sha256(pid.encode()).hexdigest()[:12]
    return Reference(
        title,
        names,
        field("published"),
        field("venue"),
        source,
        doi,
        eprint,
        field("publication_type"),
        f"{slug}-{suffix}",
    )


_TEX = {c: "\\" + c for c in "{}%$_&#"}
_TEX.update({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"})


def _tex(text: str) -> str:
    return "".join(_TEX.get(c, c) for c in text)


def bibtex(refs: list[Reference]) -> str:
    entries = []
    for ref in refs:
        kind, venue = "misc", "howpublished"
        if ref.venue and ref.kind == "conference":
            kind, venue = "inproceedings", "booktitle"
        elif ref.venue and ref.kind == "journal":
            kind, venue = "article", "journal"
        fields = {
            "title": "{" + _tex(ref.title) + "}" if ref.title else "",
            "author": " and ".join(_tex(name) for name in ref.authors),
            venue: _tex(ref.venue),
        }
        if year := re.match(r"[12]\d{3}\b", ref.published):
            fields["year"] = year[0]
        if ref.eprint:
            fields.update(eprint=ref.eprint, archivePrefix="arXiv")
        fields.update(doi=_tex(ref.doi), url=_tex(ref.source))
        content = ",\n".join(f"  {name} = {{{v}}}" for name, v in fields.items() if v)
        entries.append(f"@{kind}{{{ref.key},\n{content}\n}}\n")
    return "\n".join(entries)
