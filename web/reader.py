"""Version-bound reader API. Loading the manifest never builds text layers."""

from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from typing import Any

from fastapi import APIRouter, HTTPException, Response

from pydantic import BaseModel, Field

from corpus.pdf_text import PDF_LOCK
from retrieval.provenance import document_version
from web.documents import DocumentProcessor, DocumentStore
from web.search_text import fold, page_matches


class Figure(BaseModel):
    version: str = Field(min_length=1, max_length=128)
    page: int = Field(ge=1)
    x: float = Field(ge=0, lt=1)
    y: float = Field(ge=0, lt=1)
    width: float = Field(ge=0.005, le=1)
    height: float = Field(ge=0.005, le=1)
    caption: str = Field(min_length=1, max_length=2000)


class FindText(BaseModel):
    q: str = Field(min_length=1, max_length=300)
    version: str = Field(min_length=1, max_length=128)


@lru_cache(maxsize=64)
def _digest(path: Path, stamp: tuple[int, ...]) -> str:
    return document_version(path, "")


def _version(path: Path, expected: str | None = None) -> str:
    info = path.stat()
    version = _digest(
        path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    )
    if expected is not None and version != expected:
        raise HTTPException(409, "原文已变化，请重新打开文档。")
    return version


def read_page(
    documents: DocumentStore, paper_id: str, number: int, version: str, *, layout: bool
) -> dict[str, Any]:
    row = documents.reader_source(paper_id)
    path = Path(row["original"])
    _version(path, version)
    data = DocumentProcessor.pages(row, layout=layout, page_number=number)[0]
    _version(path, version)
    return data


def reader_router(documents: DocumentStore) -> APIRouter:
    router = APIRouter(prefix="/api/papers/{paper_id}")

    @router.get("/reader/manifest")
    def manifest(paper_id: str):
        path = Path(documents.reader_source(paper_id)["original"])
        version = _version(path)
        pages = [{"page": 1}]
        outline = []
        if path.suffix == ".pdf":
            import pymupdf

            with PDF_LOCK, pymupdf.open(path) as pdf:
                outline = [
                    {"level": level, "title": title, "page": n}
                    for level, title, n in pdf.get_toc()
                    if 1 <= n <= len(pdf)
                ]
                pages = []
                for page in pdf:
                    rect = page.rect
                    pages.append(
                        {"page": page.number + 1, "width": rect.width, "height": rect.height}
                    )
        _version(path, version)
        return {
            "document_version": version,
            "page_count": len(pages),
            "pages": pages,
            **({"outline": outline} if outline else {}),
        }

    @router.get("/figures")
    def figures(paper_id: str):
        with documents.store.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM figure_notes WHERE paper_id=? ORDER BY rowid DESC", (paper_id,)
                )
            ]

    @router.post("/figures", status_code=201)
    def add_region(paper_id: str, body: Figure):
        if (
            body.x + body.width > 1.0000001
            or body.y + body.height > 1.0000001
            or not body.caption.strip()
        ):
            raise HTTPException(422, "请框选页内图表并填写笔记。")
        path = Path(documents.reader_source(paper_id)["original"])
        _version(path, body.version)
        if path.suffix.lower() != ".pdf":
            raise HTTPException(422, "仅 PDF 支持图表笔记。")
        import pymupdf

        with PDF_LOCK, pymupdf.open(path) as pdf:
            if body.page > len(pdf):
                raise HTTPException(422, "页码超出范围。")
        uid = uuid4().hex
        with documents.store.connect() as db:
            _version(path, body.version)
            db.execute(
                "INSERT INTO figure_notes VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    uid,
                    paper_id,
                    body.version,
                    body.page,
                    body.x,
                    body.y,
                    body.width,
                    body.height,
                    body.caption.strip(),
                ),
            )
        return {"id": uid}

    @router.delete("/figures/{uid}")
    def remove_region(paper_id: str, uid: str):
        with documents.store.connect() as db:
            if not db.execute(
                "DELETE FROM figure_notes WHERE paper_id=? AND id=?", (paper_id, uid)
            ).rowcount:
                raise KeyError(uid)
        return {"id": uid}

    @router.post("/reader/find")
    def find(paper_id: str, query: FindText):
        terms = fold(query.q).split()
        if not terms:
            raise HTTPException(422, "请输入搜索内容。")
        row = documents.reader_source(paper_id)
        path = Path(row["original"])
        _version(path, query.version)
        pages = DocumentProcessor.pages(row)
        _version(path, query.version)
        matches = page_matches(pages, terms, 201)
        partial = False
        if not matches and len(terms) > 1:
            # The finder accepts words in separate passages. Never report a partial
            # match if a term is actually missing from this version of the paper.
            remaining = set(terms)
            for page in pages:
                text = fold(page["text"])
                remaining = {term for term in remaining if term not in text}
                if not remaining:
                    matches = page_matches(pages, terms[:1], 201)
                    partial = True
                    break
        return {"locations": matches[:200], "more": len(matches) > 200, "first_term": partial}

    @router.get("/reader/pages/{number}")
    def page(paper_id: str, number: int, version: str):
        return read_page(documents, paper_id, number, version, layout=True)

    @router.get("/reader/preview/{number}")
    def preview(paper_id: str, number: int, version: str, start: int, end: int):
        # Offsets count Unicode code points. A single text page can be an entire book.
        text = read_page(documents, paper_id, number, version, layout=False)["text"]
        if not 0 <= start < end <= len(text):
            raise HTTPException(422, "引用位置超出原文范围。")
        return {"text": text[start : min(end, start + 240)], "truncated": end - start > 240}

    @router.get("/pages/{number}.png")
    def image(paper_id: str, number: int, version: str | None = None):
        row = documents.reader_source(paper_id)
        path = Path(row["original"])
        current = _version(path, version)
        data = DocumentProcessor.page_image(row, number)
        _version(path, current)
        return Response(data, media_type="image/png")

    return router
