"""On-demand evidence preview and local, portable research exports."""

import csv
from io import StringIO
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from web.bibliography import Reference, bibtex, metadata_for, reference
from web.documents import DocumentStore
from web.evidence import Comparison, Entry, Paper, cited_references, comparison
from web.note_export import markdown_literal
from web.store import Store


class Export(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["markdown", "bibtex", "csv"]


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_ids: list[str] = Field(min_length=1)


def _download(content: str, mime: str, filename: str) -> Response:
    return Response(
        content,
        media_type=mime,
        headers={
            "Content-Disposition": f'attachment; filename="PaperAgent-{filename}"',
            "Cache-Control": "no-store",
        },
    )


def _bibliography(refs: list[Reference]) -> Response:
    if not refs:
        raise HTTPException(422, "没有可导出的参考文献。")
    return _download(bibtex(refs), "application/x-bibtex", "references.bib")


def _status(entry: Entry) -> str:
    if entry.verified is None:
        status = "无核验记录"
    else:
        status = "已核验" if entry.verified else "未通过核验"
    return status + (" · " + entry.joint if entry.joint else "")


def _title(paper: Paper) -> str:
    return (f"[{paper.number}] " if paper.number else "") + paper.ref.title


def _markdown(data: Comparison) -> str:
    lines = [
        "# 论文证据对照",
        "",
        "## 问题",
        "",
        markdown_literal(data.question),
        "",
        "## 回答",
        "",
        data.markdown or markdown_literal(data.answer),
        "",
        "## 证据对照",
        "",
        "| 论文 | 回答中的结论 | 核验 | 来源位置 |",
        "|---|---|---|---|",
    ]
    quotes = []
    refs = []

    def cell(text: str) -> str:
        return markdown_literal(" ".join(text.splitlines()))

    for paper in data.papers:
        title = cell(_title(paper))
        if paper.number:
            refs.append(f"{paper.number}. {cell(paper.ref.citation)}")
        if not paper.entries and (paper.number or not any(paper.gaps)):
            lines.append(f"| {title} | {paper.notice} | — | — |")
        for entry in paper.entries:
            pages = dict.fromkeys(str(p.page) for p in entry.passages)
            location = "第 " + "、".join(pages) + " 页" if pages else entry.notice
            lines.append(
                f"| {title} | {cell(entry.claim) or '—'} | {cell(_status(entry))} | {location} |"
            )
            if entry.passages:
                quotes.extend([f"### {title}", "", markdown_literal(entry.claim), ""])
                for p in entry.passages:
                    quotes.extend([f"第 {p.page} 页", ""])
                    quotes.extend("> " + line for line in markdown_literal(p.quote).split("\n"))
                    quotes.append("")
        for gap in paper.gaps:
            if gap:
                lines.append(f"| {title} | {cell(gap)} | 尚缺证据 | — |")
    if quotes:
        lines.extend(["", "## 原文依据", "", *quotes])
    if refs:
        lines.extend(["", "## 参考文献", "", *refs])
    return "\n".join(lines) + "\n"


def _csv(data: Comparison) -> str:
    output = StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL)
    writer.writerow(["论文", "回答中的结论或待核对问题", "核验", "页码", "原文依据", "引用"])

    def row(*fields: str) -> None:
        # Quoting a CSV cell alone does not stop spreadsheets from running a formula.
        writer.writerow(
            [
                "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
                for value in fields
            ]
        )

    for paper in data.papers:
        title = _title(paper)
        cite = paper.ref.citation if paper.number else ""
        if not paper.entries and (paper.number or not any(paper.gaps)):
            row(title, "", paper.notice, "", "", cite)
        for entry in paper.entries:
            if not entry.passages:
                row(title, entry.claim, _status(entry), "", entry.notice, cite)
            for p in entry.passages:
                row(title, entry.claim, _status(entry), str(p.page), p.quote, cite)
        for gap in paper.gaps:
            if gap:
                row(title, gap, "尚缺证据", "", "", "")
    return "\ufeff" + output.getvalue()


def research_router(store: Store, documents: DocumentStore) -> APIRouter:
    router = APIRouter()

    @router.get("/api/jobs/{job_id}/evidence", response_model=None)
    def preview(job_id: str) -> dict[str, object]:
        data = comparison(store, documents, job_id)
        return {
            "papers": [
                {
                    "number": p.number,
                    "title": p.ref.title,
                    "outside_task": p.outside_task,
                    "citation": p.ref.citation,
                    "notice": p.notice if not p.entries else "",
                    "entries": p.entries,
                    "gaps": [g for g in p.gaps if g],
                }
                for p in data.papers
            ]
        }

    @router.post("/api/jobs/{job_id}/evidence/export")
    def export(job_id: str, options: Export) -> Response:
        if options.format == "bibtex":
            return _bibliography(cited_references(store, job_id))
        data = comparison(store, documents, job_id)
        if options.format == "csv":
            return _download(_csv(data), "text/csv", "evidence.csv")
        return _download(_markdown(data), "text/markdown", "evidence.md")

    @router.post("/api/papers/bibtex")
    def selected(selection: Selection) -> Response:
        ids = list(dict.fromkeys(selection.paper_ids))
        with store.connect() as db:
            metadata = metadata_for(db, ids)
        if len(metadata) != len(ids):
            raise HTTPException(409, "所选论文已变化，请刷新论文库后重试。")
        return _bibliography([reference(pid, metadata[pid], {}) for pid in ids])

    return router
