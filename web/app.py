"""Single-user HTTP API. Independent interactive and library workers."""

import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent import AgentState
from config import has_api_key
from domain.execution import begin_commit, checkpoint
from domain.models import UserRequest
from pipeline.context_budget import DEFAULT_TOKENS
from pipeline.orchestrator import ResearchPipeline
from pipeline.profile import parse_profile_turn
from research_cli import corpus_payload
from retrieval.config import RetrievalConfig
from retrieval.manifest import index_status
from retrieval.literature import ArxivSearch
from web.citation_views import public_citations
from web.documents import DocumentProcessor
from web.evidence import unmatched_names
from web.jobs import Scheduler, Stopped
from web.library import Library
from web.library_sources import UPLOAD_SUFFIXES
from web.note_center import note_center_router
from web.notes import notes_router, recent_notes
from web.presentation import answer_html, readable_trace, session_metrics
from web.profile import profile_router
from web.reader import reader_router
from web.research import research_router
from web.matrix import matrix_router
from web.usage_center import Usage, usage_router
from web.backup import Backups, backup_router
from web.projects import project_router
from web.catalog import catalog_router
from web.search import search_router
from web.store import ScopeUnavailable, Store
from web.streaming import job_events

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class SessionEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=120)
    pinned: bool
    archived: bool


class SessionOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    paper_ids: list[Annotated[str, Field(min_length=1)]] | None = Field(default=None, min_length=1)

    @field_validator("paper_ids")
    @classmethod
    def distinct_papers(cls, ids):
        if ids is None or len(set(ids)) != len(ids) or any(not item.strip() for item in ids):
            raise ValueError("请选择有效且不重复的论文。")
        return ids


class OrganizationEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    category: str = Field(default="", max_length=48)
    tags: list[Annotated[str, Field(min_length=1, max_length=32)]] = Field(
        default_factory=list, max_length=20
    )
    favorite: bool = False

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, tags):
        result = {}
        for tag in tags:
            if any(char in tag for char in ",，、\n\r"):
                raise ValueError("请分开提交每个标签。")
            result.setdefault(tag.casefold(), tag)
        return list(result.values())


class Question(SessionOptions):
    question: str = Field(min_length=1, max_length=12000)
    online_enabled: bool = Field(default=False, strict=True)


class Workspace:
    def __init__(self, config, data_dir, *, pipeline_factory=None, index_builder=None):
        self.config, self.root = config, Path(data_dir).resolve()
        self.store = Store(self.root)
        # Browsers can open different workspaces on the same localhost port.
        with self.store.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO settings(key,value) VALUES ('workspace_id',?)",
                (uuid4().hex,),
            )
        self.workspace_id = self.store.setting("workspace_id")
        self.usage = Usage(self.store, config.get("model") or "未配置")
        retrieval = RetrievalConfig.from_mapping(config)
        if self.store.setting("detached") == "yes":
            retrieval = replace(retrieval, corpus_dir=self.root / "local-corpus")
        self.library = Library(self.store, self.root, retrieval)
        self.library.bootstrap()
        self.pipeline_factory = pipeline_factory or ResearchPipeline.build
        self.index_builder = index_builder or self.library.rebuild
        self.literature = ArxivSearch()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paperagent")
        self.live_jobs = {}
        self.store.recover_jobs()
        self.scheduler = Scheduler(
            self.store, self.executor, self.live_jobs, config.get("job_timeout_seconds", {})
        )

    def submit(self, kind, payload, session_id=None):
        def execute(job_id):
            if kind == "chat":
                request = UserRequest.from_mapping(payload)
                with self.library.indexes.reader() as config:
                    return self.chat(job_id, session_id, request, config)
            if kind == "import":
                return self.library.import_file(Path(payload["path"]), payload["filename"])
            if kind == "rollback":
                return self.library.rollback()
            return self.index_builder()

        return self.scheduler.submit(kind, payload, session_id, execute)

    def import_papers(self, papers, *, on_event=None):
        def progress(message):
            checkpoint()
            if on_event is not None:
                on_event({"type": "progress", "message": message})

        reports, pending_index, failed = [], {}, False
        added = 0
        for number, paper in enumerate(papers, 1):
            checkpoint()
            if paper.get("origin") != "web":
                reports.append(f"《{paper['title']}》：已在本地论文库中。")
                progress(reports[-1])
                continue
            existing = self.library.find_arxiv(paper["arxiv_id"])
            if existing and existing["original"]:
                if not existing["indexed"]:
                    pending_index[existing["id"]] = paper["title"]
                reports.append(f"《{paper['title']}》：已在论文库中，未重复下载。")
                progress(reports[-1])
                continue
            try:
                with TemporaryDirectory(prefix="paperagent-download-", dir=self.root) as temporary:
                    path = Path(temporary) / "paper.pdf"
                    progress(f"正在下载第 {number}/{len(papers)} 篇论文：{paper['title']}")
                    self.literature.download(paper["arxiv_id"], path)
                    progress(f"正在解析并加入论文库：{paper['title']}")
                    metadata = {k: v for k, v in paper.items() if k != "introduction_chunks"}
                    if existing:
                        metadata["paper_id"] = existing["id"]
                    saved = self.library.import_file(
                        path, paper["title"] + ".pdf", metadata=metadata
                    )
                pending_index[saved["paper_id"]] = paper["title"]
                added += 1
                progress(f"已加入 {added} 篇论文，已处理 {number}/{len(papers)} 篇")
                reports.append(f"《{paper['title']}》：原始 PDF 已保存到论文库。")
            except Stopped:
                raise
            except Exception:
                logger.exception("Could not import arXiv paper %s", paper["arxiv_id"])
                failed = True
                reports.append(f"《{paper['title']}》：下载或导入失败，未完成入库。")
                progress(reports[-1])
        if pending_index:
            try:
                progress("正在更新检索索引")
                self.index_builder()
                missing = [
                    title
                    for pid, title in pending_index.items()
                    if not self.library.paper(pid)["indexed"]
                ]
                if missing:
                    failed = True
                    reports.append(
                        "索引已更新，以下论文未加入检索，原文已保留。" + "、".join(missing)
                    )
                else:
                    reports.append("检索索引已更新，新导入论文可以用于后续问答。")
            except Stopped:
                raise
            except Exception:
                logger.exception("Index update after online import failed")
                failed = True
                reports.append("原文已保存，但索引更新失败。请在论文库点击“更新检索索引”重试。")
            progress(reports[-1])
        return {
            "message": "导入结果：\n\n"
            + "\n\n".join(f"{i}. {text}" for i, text in enumerate(reports, 1)),
            "status": "error" if failed else "ok",
        }

    def chat(self, job_id, session_id, request, config):
        question = request.text
        saved = self.store.load_session(session_id)
        state = AgentState(**saved.state)
        runtime = {
            **self.config,
            "cache_search": True,
            "retrieval": asdict(config),
            "online_enabled": request.online_enabled,
        }
        ids = self.store.session_header(session_id).get("paper_ids")
        if ids is not None:
            self.library.indexes.require_scope(ids, pinned=config)
            runtime.update(paper_scope=ids, online_enabled=False)
        local = parse_profile_turn(question).local_only
        if not local:
            self.usage.admit()
        pipeline = self.pipeline_factory(self.usage.configure(runtime))
        meter = self.usage.attach(getattr(pipeline, "client", None), job_id, session_id)
        pipeline.profile_store = self.store
        pipeline.literature = self.literature
        live = self.live_jobs.get(job_id)

        def publish(event):
            checkpoint()
            live.publish(event)

        checkpoint()
        pipeline.set_event_handler(publish)
        if ids is None:
            pipeline.paper_importer = lambda papers: self.import_papers(papers, on_event=publish)
        result = pipeline.run(question, state)
        if meter.denied:
            raise meter.denied
        checkpoint()
        display_answer = result.answer
        for stage in result.trace.stages:
            if stage.status in {"error", "degraded"}:
                output = stage.output if isinstance(stage.output, dict) else {}
                logger.warning(
                    "%s / %s: %s",
                    result.trace.turn_id,
                    stage.stage,
                    stage.error
                    or output.get("generation_error")
                    or output.get("reason")
                    or "stage incomplete",
                )
                limited = result.trace.plan and result.trace.plan["budget"]["stopped_by"]
                if not limited and stage.stage in {"Reflect", "Generate"}:
                    display_answer = (
                        "这轮回答未能完成。请展开下方“查看回答过程”，查看失败步骤和原因。"
                    )
        references, citations = public_citations(result, self.library)
        coverage = []
        if not result.trace.plan and result.action in ("answer", "partial_answer"):
            coverage = unmatched_names(
                result.trace.to_dict(), question, {r["paper_id"]: r for r in references}
            )
        if ids is not None:
            allowed = set(ids)
            if any(
                row["paper_id"] not in allowed
                for row in (*result.evidence, *references, *citations)
            ):
                raise ScopeUnavailable("引用超出了所选论文范围，本轮未保存，请重新提问。")
        public = {
            "answer_html": answer_html(display_answer, references, result.citation_instances),
            "references": references,
            "citations": citations,
            "action": result.action,
            "trace": readable_trace(result.trace),
            "usage": result.usage,
        }
        if coverage:
            public["coverage_warning"] = (
                "本轮未匹配到以下对象的引用，请核对后再使用结论。" + "、".join(coverage)
            )
        publish({"type": "progress", "message": "正在保存回答和引用"})
        begin_commit("chat")
        self.store.save_turn(saved, job_id, state, result.trace, public)


def create_app(config, data_dir, *, pipeline_factory=None, index_builder=None):
    workspace = Workspace(
        config, data_dir, pipeline_factory=pipeline_factory, index_builder=index_builder
    )

    backups = Backups(workspace)

    @asynccontextmanager
    async def lifespan(app):
        backups.start()
        try:
            yield
        finally:
            backups.close()
            workspace.executor.shutdown(wait=True)
            workspace.scheduler.background.shutdown(wait=True)

    app = FastAPI(title="PaperAgent", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.workspace = workspace
    app.include_router(backup_router(backups))
    app.include_router(matrix_router(workspace.library))
    app.include_router(usage_router(workspace.usage))
    app.include_router(project_router(workspace.library))
    app.include_router(catalog_router(workspace.library))
    app.include_router(reader_router(workspace.library.documents))
    app.include_router(research_router(workspace.store, workspace.library.documents))
    app.include_router(notes_router(workspace.library, workspace.store))
    app.include_router(note_center_router(workspace.store))
    app.include_router(search_router(workspace.store))
    app.include_router(
        profile_router(workspace, model_ready=pipeline_factory is not None or has_api_key(config))
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        # A different website must not spend the user's API balance or upload files.
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("x-paperagent") != "workspace" or (
                origin and urlsplit(origin).netloc != request.headers.get("host")
            ):
                return JSONResponse(
                    {"detail": "请从本地 PaperAgent 页面提交请求。"}, status_code=403
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'"
        )
        return response

    @app.exception_handler(ScopeUnavailable)
    async def unavailable(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(KeyError)
    async def not_found(request, exc):
        return JSONResponse({"detail": "没有找到这条记录。"}, status_code=404)

    @app.get("/api/status")
    def status():
        with workspace.library.indexes.reader() as current:
            health = corpus_payload({"retrieval": asdict(current)})
            count = health["paper_count"]
            if current.excluded_paper_ids and health["index_ready"]:
                available = index_status(current)["paper_ids"]
                count = len(set(available).difference(current.excluded_paper_ids))
        status = "stale" if workspace.library.indexes.stale else health["status"]
        if status == "stale" and not any(
            present for key, present in health["index_files"].items() if key != "manifest"
        ):
            status = "missing"
        return {
            "workspace_id": workspace.workspace_id,
            "model": workspace.usage.model,
            "usage_mode": workspace.usage.current().mode,
            "api_key_ready": has_api_key(config),
            "can_rollback": bool(workspace.store.setting("previous_index")),
            "corpus_status": status,
            "paper_count": count
            if health["index_ready"]
            else 0,
        }

    @app.get("/api/notes/recent")
    def latest_notes():
        return recent_notes(workspace.store)

    @app.get("/api/sessions")
    def sessions():
        return workspace.store.sessions()

    @app.post("/api/sessions", status_code=201)
    def new_session(body: SessionOptions | None = None):
        ids = body.paper_ids if body else None
        if ids is not None:
            workspace.library.indexes.require_scope(ids)
        return workspace.store.create_session(ids)

    @app.patch("/api/sessions/{session_id}")
    def edit_session(session_id: str, body: SessionEdit):
        with workspace.store.connect() as db:
            if not db.execute(
                "UPDATE sessions SET title=? WHERE id=?", (body.title, session_id)
            ).rowcount:
                raise KeyError(session_id)
            db.execute(
                "INSERT OR REPLACE INTO session_flags VALUES(?,?,?)",
                (session_id, body.pinned, body.archived),
            )
        return {"id": session_id}

    @app.get("/api/sessions/{session_id}")
    def session(
        session_id: str,
        after: str | None = None,
        before: str | None = None,
        limit: int | None = Query(None, ge=1, le=100),
    ):
        if (after is not None and (before or limit)) or (before and not limit):
            raise HTTPException(422, "翻页参数冲突。")
        row = workspace.store.session_header(session_id)
        turns = workspace.store.jobs(
            session_id, after=after, before=before, limit=limit + 1 if limit else None
        )
        paging = {"older": len(turns) > limit} if limit else {}
        if limit:
            turns = turns[-limit:]
        try:
            state = workspace.store.load_session(session_id).state
        except (TypeError, ValueError):
            state = {"memory_recovery": "blocked"}
        context_limit = workspace.config.get("context_budget_tokens", DEFAULT_TOKENS)
        metrics = session_metrics(state, turns, context_limit)
        if after is not None or limit:
            metrics["usage"].update(workspace.store.usage_totals(session_id))
        return {**row, **paging, "turns": turns, "metrics": metrics}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str):
        workspace.store.session_header(session_id)
        with workspace.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM jobs WHERE session_id=? AND status IN ('queued','running')",
                (session_id,),
            ).fetchone():
                raise HTTPException(409, "请等待本轮回答完成后再删除会话。")
            db.execute("DELETE FROM jobs WHERE session_id=?", (session_id,))
            db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        return {"deleted": True}

    @app.post("/api/sessions/{session_id}/messages", status_code=202)
    def message(session_id: str, body: Question):
        try:
            workspace.store.load_session(session_id)
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                409, "会话记录不完整。已保留原数据，请检查会话或新建会话。"
            ) from exc
        ids = workspace.store.session_header(session_id).get("paper_ids")
        if body.paper_ids is not None and body.paper_ids != ids:
            raise HTTPException(409, "当前会话的论文范围已固定，请重新选择论文并新建会话。")
        if ids is not None:
            if body.online_enabled:
                raise HTTPException(409, "限定论文会话只查所选原文，无法同时联网。")
            workspace.library.indexes.require_scope(ids)
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "请输入问题。")
        if (
            not has_api_key(config)
            and pipeline_factory is None
            and not parse_profile_turn(question).local_only
        ):
            raise HTTPException(409, "请在项目 .env 中填写 API 密钥，然后重新启动网页服务。")
        if not parse_profile_turn(question).local_only:
            workspace.usage.admit()
        return workspace.submit(
            "chat", {"question": question, "online_enabled": body.online_enabled}, session_id
        )

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        return workspace.store.job(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job = workspace.scheduler.cancel(job_id)
        if job["status"] in ("queued", "running"):
            raise HTTPException(409, "任务正在提交结果，无法取消。")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def events(job_id: str, request: Request, brief: bool = False):
        job = workspace.store.job(job_id)
        live = (
            workspace.scheduler.stream(job_id) if job["status"] in {"queued", "running"} else None
        )

        def final():
            done = workspace.store.job(job_id)
            return {"id": job_id, "status": done["status"]} if brief else done

        return StreamingResponse(
            job_events(request, live, final),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.get("/api/library/jobs")
    def library_jobs():
        return workspace.store.jobs()

    @app.get("/api/papers")
    def papers():
        return workspace.library.papers()

    @app.patch("/api/papers/{paper_id}/organization")
    def organize(paper_id: str, body: OrganizationEdit):
        changes = body.model_dump(exclude_unset=True)
        if not changes:
            raise HTTPException(422, "请选择要修改的分类、标签或收藏。")
        return workspace.library.documents.organize(paper_id, changes)

    @app.get("/api/papers/{paper_id}/reader")
    def reader(paper_id: str):
        row = workspace.library.paper(paper_id)
        return {
            "pages": DocumentProcessor.pages(row, layout=True),
            "document_version": DocumentProcessor.identity(row).document_version,
        }

    @app.get("/api/papers/{paper_id}/original")
    def original(paper_id: str):
        paper = workspace.library.paper(paper_id)
        if not paper["original"] or not Path(paper["original"]).is_file():
            raise HTTPException(404, "这篇论文尚未保存原文，请使用来源链接。")
        path = Path(paper["original"])
        if path.suffix == ".pdf":
            return FileResponse(
                path,
                media_type="application/pdf",
                filename=f"{paper_id}.pdf",
                content_disposition_type="inline",
            )
        return PlainTextResponse(path.read_text(encoding="utf-8"))

    @app.post("/api/papers", status_code=202)
    async def upload(file: UploadFile):
        filename = file.filename or ""
        suffix = Path(filename).suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            await file.close()
            raise HTTPException(422, "支持 PDF、Markdown（.md）和 TXT 文件。")
        temporary = workspace.root / ("upload-" + uuid4().hex + suffix)
        try:
            size = 0
            with temporary.open("wb") as output:
                while data := await file.read(1024 * 1024):
                    size += len(data)
                    if size > 50 * 1024 * 1024:
                        raise HTTPException(413, "单个文件不能超过 50 MB。")
                    output.write(data)
            return workspace.submit("import", {"path": str(temporary), "filename": filename})
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

    @app.post("/api/library/index/rollback", status_code=202)
    def rollback():
        return workspace.submit("rollback", {})

    @app.post("/api/library/index", status_code=202)
    def rebuild():
        return workspace.submit("index", {})

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    return app
