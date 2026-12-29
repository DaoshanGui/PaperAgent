"""Version-bound reader API. Loading the manifest never builds text layers."""

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

from corpus.pdf_text import PDF_LOCK
from retrieval.provenance import document_version
from web.documents import DocumentProcessor, DocumentStore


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


def reader_router(documents: DocumentStore) -> APIRouter:
    router = APIRouter(prefix="/api/papers/{paper_id}")

    @router.get("/reader/manifest")
    def manifest(paper_id: str):
        path = Path(documents.reader_source(paper_id)["original"])
        version = _version(path)
        pages = [{"page": 1}]
        if path.suffix == ".pdf":
            import pymupdf

            with PDF_LOCK, pymupdf.open(path) as pdf:
                pages = []
                for page in pdf:
                    rect = page.rect
                    pages.append(
                        {"page": page.number + 1, "width": rect.width, "height": rect.height}
                    )
        _version(path, version)
        return {"document_version": version, "page_count": len(pages), "pages": pages}

    def read_page(paper_id: str, number: int, version: str, *, layout: bool):
        row = documents.reader_source(paper_id)
        path = Path(row["original"])
        _version(path, version)
        data = DocumentProcessor.pages(row, layout=layout, page_number=number)[0]
        _version(path, version)
        return data

    @router.get("/reader/pages/{number}")
    def page(paper_id: str, number: int, version: str):
        return read_page(paper_id, number, version, layout=True)

    @router.get("/reader/preview/{number}")
    def preview(paper_id: str, number: int, version: str, start: int, end: int):
        # Offsets count Unicode code points. A single text page can be an entire book.
        text = read_page(paper_id, number, version, layout=False)["text"]
        if not 0 <= start < end <= len(text):
            raise HTTPException(422, "引用位置超出原文范围。")
        return {"text": text[start:min(end, start + 240)], "truncated": end - start > 240}

    @router.get("/pages/{number}.png")
    def image(paper_id: str, number: int, version: str | None = None):
        row = documents.reader_source(paper_id)
        path = Path(row["original"])
        current = _version(path, version)
        data = DocumentProcessor.page_image(row, number)
        _version(path, current)
        return Response(data, media_type="image/png")

    return router
