"""Resolve project evidence from saved, visible sources on every read and export."""

import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from web.evidence import comparison
from web.projects import project
from web.reader import read_page, _version
from web.matrix_export import export


class Update(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    revision: int = Field(ge=0)
    project_revision: int = Field(ge=1)
    dimension: str = Field(min_length=1, max_length=80)
    operation: Literal["add", "rename", "remove", "write"]
    name: str = Field(default="", max_length=80)
    paper: str = ""
    memo: str = Field(default="", max_length=3000)
    sources: list[str] = Field(default_factory=list, max_length=30)


def _answers(db, library, key, selected):
    jobs = db.execute(
        """SELECT j.id,j.session_id,j.result FROM jobs j JOIN project_sessions s
        ON j.session_id=s.resource WHERE s.project=? AND j.status='completed' AND j.kind='chat'
        AND json_valid(j.result) AND json_array_length(j.result,'$.citations')>0""",
        (key,),
    )
    for job, sid, raw in jobs:
        try:
            data = comparison(library.store, library.documents, job)
        except (KeyError, HTTPException, ValueError):
            continue
        citations = json.loads(raw)["citations"]
        for paper in data.papers:
            for entry in paper.entries:
                if not entry.passages:
                    continue
                original = next(c for c in citations if c["id"] == entry.citation_id)
                pid = original["paper_id"]
                if pid not in selected:
                    continue
                title = "引用" if entry.verified is True else "待核验引用"
                yield dict(
                    id=f"turn:{job}:{entry.citation_id}",
                    paper=pid,
                    kind=title,
                    claim=entry.claim,
                    question=data.question,
                    session=sid,
                    job=job,
                    version=original["document_version"],
                    locations=original["locations"],
                    excerpts=[{"page": p.page, "quote": p.quote} for p in entry.passages],
                )


def _annotations(db, docs, key, selected):
    rows = db.execute(
        """SELECT n.*,s.document_version FROM paper_notes n JOIN project_notes pn
        ON n.id=pn.resource LEFT JOIN note_sources s ON s.note_id=n.id WHERE pn.project=?""",
        (key,),
    )
    for row in rows:
        pid = row["paper_id"]
        if pid not in selected:
            continue
        try:
            v = _version(Path(docs.reader_source(pid)["original"]), row["document_version"] or None)
            anchors = json.loads(row["anchors"])
            locations = []
            for a in anchors:
                start = a["start"]
                end = start + len(a["quote"])
                page = read_page(docs, pid, a["page"], v, layout=False)
                if start < 0 or page["text"][start:end] != a["quote"]:
                    break
                locations.append(dict(page=a["page"], start=start, end=end))
            if not anchors or len(locations) != len(anchors):
                continue
        except (KeyError, OSError, HTTPException, ValueError, IndexError):
            continue
        yield dict(
            id="note:" + row["id"],
            paper=pid,
            kind="笔记",
            claim=row["comment"] or row["claim"],
            version=v,
            locations=locations,
            excerpts=anchors,
        )
    for row in db.execute(
        """SELECT f.* FROM figure_notes f JOIN project_figures pf
                       ON f.id=pf.resource WHERE pf.project=?""",
        (key,),
    ):
        pid = row["paper_id"]
        if pid not in selected:
            continue
        try:
            version = _version(Path(docs.reader_source(pid)["original"]), row["version"])
        except (KeyError, OSError, HTTPException):
            continue
        yield dict(
            id="figure:" + row["id"],
            paper=pid,
            kind="图表笔记",
            claim=row["caption"],
            version=version,
            locations=[],
            page=row["page"],
            excerpts=[],
            region=dict(row),
        )


def snapshot(db, library, key):
    p = project(db, key)
    rows = db.execute(
        """SELECT p.id,coalesce(json_extract(p.metadata,'$.title'),p.id) title,
         coalesce(c.removed,0) removed FROM project_papers r JOIN papers p ON r.resource=p.id
         LEFT JOIN catalog c ON c.paper_id=p.id WHERE r.project=? ORDER BY r.rowid""",
        (key,),
    )
    papers = [dict(r) for r in rows]
    selected = {r["id"] for r in papers if not r["removed"]}
    items = list(_answers(db, library, key, selected))
    items.extend(_annotations(db, library.documents, key, selected))
    lookup = {i["id"]: i for i in items}
    stored = db.execute("SELECT * FROM matrices WHERE project=?", (key,)).fetchone()
    cells = json.loads(stored["cells"]) if stored else {}
    dimensions = (
        json.loads(stored["dimensions"]) if stored else ["研究方法", "评估指标", "主要结论"]
    )
    visible = {}
    for pid in p["papers"]:
        visible[pid] = {}
        for dim, cell in cells.get(pid, {}).items():
            current = [
                uid for uid in cell["sources"] if uid in lookup and lookup[uid]["paper"] == pid
            ]
            visible[pid][dim] = {
                **cell,
                "sources": current,
                "stale": len(current) != len(cell["sources"]),
            }
    return dict(
        title=p["title"],
        papers=papers,
        dimensions=dimensions,
        cells=visible,
        sources=lookup,
        revision=stored["revision"] if stored else 0,
        project_revision=p["revision"],
    ), cells


def change(data, cells, body):
    if (body.revision, body.project_revision) != (data["revision"], data["project_revision"]):
        raise HTTPException(409, "项目或矩阵已变化，请重新打开。")
    name = body.dimension
    dims = data["dimensions"]
    if body.operation == "add":
        if name in dims or len(dims) >= 50:
            raise HTTPException(422, "维度重复或已达 50 列。")
        dims.append(name)
        return
    if name not in dims:
        raise HTTPException(422, "维度不存在。")
    if body.operation == "remove":
        dims.remove(name)
        for row in cells.values():
            row.pop(name, None)
    elif body.operation == "rename":
        if not body.name or body.name in dims:
            raise HTTPException(422, "请输入新的维度名称。")
        dims[dims.index(name)] = body.name
        for row in cells.values():
            if name in row:
                row[body.name] = row.pop(name)
    else:
        pid = body.paper
        if (
            pid not in data["cells"]
            or len(body.sources) != len(set(body.sources))
            or any(data["sources"].get(uid, {}).get("paper") != pid for uid in body.sources)
        ):
            raise HTTPException(409, "来源不属于该论文、已移除或原文已变化。")
        cells.setdefault(pid, {})[name] = dict(memo=body.memo, sources=body.sources)


def matrix_router(library):
    router = APIRouter(prefix="/api/projects/{key}/matrix")

    @router.get("")
    def get(key: str):
        with library.store.connect() as db:
            db.execute("BEGIN")
            return snapshot(db, library, key)[0]

    @router.put("")
    def update(key: str, body: Update):
        with library.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            data, cells = snapshot(db, library, key)
            change(data, cells, body)
            db.execute(
                "INSERT OR REPLACE INTO matrices VALUES(?,?,?,?)",
                (key, json.dumps(data["dimensions"]), json.dumps(cells), body.revision + 1),
            )
        return {"revision": body.revision + 1}

    @router.post("/export/{fmt}")
    def download(key: str, fmt: Literal["md", "csv", "xlsx"]):
        return export(get(key), fmt)

    return router
