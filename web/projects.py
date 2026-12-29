"""Research projects link resources without moving or rewriting their contents."""

import json
from uuid import uuid4
from typing import Annotated
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

KINDS = ("papers", "sessions", "notes", "figures")
Ids = list[Annotated[str, Field(min_length=1, max_length=300)]]


class Task(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=500)
    done: bool = False


class Project(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    title: str = Field(min_length=1, max_length=120)
    goal: str = Field(default="", max_length=5000)
    tasks: list[Task] = Field(default_factory=list, max_length=300)
    papers: Ids = Field(default_factory=list, max_length=2000)
    sessions: Ids = Field(default_factory=list, max_length=2000)
    notes: Ids = Field(default_factory=list, max_length=10000)
    figures: Ids = Field(default_factory=list, max_length=10000)
    archived: bool = False
    revision: int = Field(ge=0, default=0)


def project(db, key):
    row = db.execute("SELECT * FROM projects WHERE id=?", (key,)).fetchone()
    if not row:
        raise KeyError(key)
    data = {**dict(row), "tasks": json.loads(row["tasks"]), "archived": bool(row["archived"])}
    for name in KINDS:
        data[name] = [
            r[0]
            for r in db.execute(
                f"SELECT resource FROM project_{name} WHERE project=? ORDER BY rowid", (key,)
            )
        ]
    return data


def store_project(db, body, key=None):
    db.execute("BEGIN IMMEDIATE")
    for name, source, column in (
        ("papers", "papers", "id"),
        ("sessions", "sessions", "id"),
        ("notes", "paper_notes", "id"),
        ("figures", "figure_notes", "id"),
    ):
        ids = getattr(body, name)
        if not ids:
            continue
        count = db.execute(
            f"SELECT count(*) FROM {source} WHERE {column} IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        ).fetchone()[0]
        if count != len(ids):
            raise HTTPException(409, "项目资源重复或已删除，请刷新后再试。")
    values = (
        body.title,
        body.goal,
        json.dumps([t.model_dump() for t in body.tasks], ensure_ascii=False),
        body.archived,
    )
    if key:
        if not db.execute(
            """UPDATE projects SET title=?,goal=?,tasks=?,archived=?,revision=revision+1
                    WHERE id=? AND revision=?""",
            (*values, key, body.revision),
        ).rowcount:
            raise HTTPException(409, "项目已被修改，请重新打开。")
    else:
        key = uuid4().hex
        db.execute(
            "INSERT INTO projects(title,goal,tasks,archived,id) VALUES(?,?,?,?,?)", (*values, key)
        )
    for name in KINDS:
        db.execute(f"DELETE FROM project_{name} WHERE project=?", (key,))
        db.executemany(
            f"INSERT INTO project_{name} VALUES(?,?)", ((key, i) for i in getattr(body, name))
        )
    return project(db, key)


def project_router(library):
    router = APIRouter(prefix="/api/projects")

    @router.get("")
    def listing():
        with library.store.connect() as db:
            db.execute("BEGIN")
            return [
                project(db, r[0])
                for r in db.execute("SELECT id FROM projects ORDER BY archived,rowid DESC")
            ]

    @router.post("", status_code=201)
    def create(body: Project):
        with library.store.connect() as db:
            return store_project(db, body)

    @router.put("/{key}")
    def edit(key: str, body: Project):
        with library.store.connect() as db:
            return store_project(db, body, key)

    @router.get("/resources")
    def resources():
        with library.store.connect() as db:
            db.execute("BEGIN")
            return {
                name: [dict(row) for row in db.execute(sql)]
                for name, sql in {
                    "notes": """SELECT id,paper_id,substr(coalesce(nullif(comment,''),nullif(claim,''),
                      json_extract(anchors,'$[0].quote')),1,150) title FROM paper_notes ORDER BY rowid DESC""",
                    "figures": """SELECT id,paper_id,page,version,substr(caption,1,150) title
                          FROM figure_notes ORDER BY rowid DESC""",
                    "papers": """SELECT p.id,coalesce(json_extract(p.metadata,'$.title'),p.id) title,
                          coalesce(c.removed,0) removed FROM papers p LEFT JOIN catalog c
                          ON p.id=c.paper_id ORDER BY p.rowid DESC""",
                    "sessions": "SELECT id,title FROM sessions ORDER BY rowid DESC",
                }.items()
            }

    @router.post("/{key}/session", status_code=201)
    def start(key: str, revision: int):
        with library.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            saved = project(db, key)
            if saved["archived"] or saved["revision"] != revision:
                raise HTTPException(409, "项目已归档或有变动。")
            ids = saved["papers"]
            if not ids:
                raise HTTPException(422, "请先关联论文。")
            library.indexes.require_scope(ids)
            sid = uuid4().hex
            db.execute(
                "INSERT INTO sessions(id,title,paper_ids) VALUES(?,?,?)",
                (sid, saved["title"], json.dumps(ids)),
            )
            db.execute("INSERT INTO project_sessions VALUES(?,?)", (key, sid))
            db.execute("UPDATE projects SET revision=revision+1 WHERE id=?", (key,))
            return {"id": sid, "paper_ids": ids}

    return router
