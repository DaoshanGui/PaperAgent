"""Original-file persistence and conversion to the reader's Unicode coordinate system."""

import hashlib
import json
import re
from pathlib import Path
from sqlite3 import Row
from typing import Any

from corpus.pdf_text import PDF_LOCK, _order_page_text, extract_text_from_pdf
from domain.execution import begin_commit, checkpoint
from domain.models import EvidenceChunk, Paper
from retrieval.corpus import load_local_corpus
from retrieval.literature import arxiv_id
from retrieval.provenance import document_version, verify_version
from web.presentation import public_url
from web.catalog import pdf_fields
from web.store import Store, dumps


class DocumentProcessor:
    @staticmethod
    def parse(path: Path, filename: str) -> tuple[str, str]:
        if path.suffix == ".pdf":
            text = extract_text_from_pdf(path)
            title = Path(filename).stem
        else:
            report = load_local_corpus(path)
            if report.errors:
                raise ValueError("无法读取文档，请确认文件为 UTF-8 编码的 Markdown 或 TXT。")
            text = report.documents[0]["text"] if report.documents else ""
            title = Path(filename).stem
            if path.suffix == ".md" and report.documents:
                heading = report.documents[0]["title"]
                if heading != path.stem:
                    title = heading
        if not text.strip():
            raise ValueError("文档中没有可提取的文字。扫描版 PDF 请先进行 OCR。")
        return title, text

    @staticmethod
    def identity(row: Row) -> Paper:
        original = Path(row["original"]) if row["original"] else None
        version = document_version(original, row["text"])
        return Paper(row["id"], json.loads(row["metadata"]).get("title") or row["id"], version)

    @staticmethod
    def locations(evidence: list[dict[str, Any]], version: str) -> list[dict[str, int]]:
        if not version:
            return []
        locations = []
        for item in evidence:
            try:
                verify_version(item)
                chunk = EvidenceChunk.from_mapping(item)
            except (KeyError, ValueError, TypeError):
                return []
            if chunk.document_version != version or not chunk.source_spans:
                return []
            for span in chunk.source_spans:
                if span.to_dict() not in locations:
                    locations.append(span.to_dict())
        return locations

    @classmethod
    def index_record(cls, row: Row) -> dict[str, Any]:
        checkpoint()
        meta = json.loads(row["metadata"])
        paper = cls.identity(row)
        if (
            row["original"]
            and meta.get("pdf_sha256")
            and meta["pdf_sha256"] != paper.document_version
        ):
            raise ValueError(f"《{paper.title}》原始文件发生变化，请核对原文。")
        pages = [p["text"] for p in cls.pages(row)] if row["original"] else []
        return {
            **meta,
            "paper_id": paper.paper_id,
            "text": row["text"],
            "_document_version": paper.document_version,
            "_reader_pages": pages,
        }

    @staticmethod
    def pages(
        row: Row, *, layout: bool = False, page_number: int | None = None
    ) -> list[dict[str, Any]]:
        if not row["original"]:
            raise KeyError(row["id"])
        path = Path(row["original"])
        if path.suffix == ".pdf":
            import pymupdf

            with PDF_LOCK, pymupdf.open(path) as document:
                if page_number is not None and not 1 <= page_number <= len(document):
                    raise KeyError(page_number)
                pages = document if page_number is None else [document[page_number - 1]]
                if layout:
                    from web.pdf_reader import page_layout

                    return [page_layout(page) for page in pages]
                return [{"page": page.number + 1, "text": _order_page_text(page)} for page in pages]
        if page_number not in (None, 1):
            raise KeyError(page_number)
        return [{"page": 1, "text": path.read_text(encoding="utf-8")}]

    @staticmethod
    def page_image(row: Row, number: int) -> bytes:
        import pymupdf

        if not row["original"] or Path(row["original"]).suffix != ".pdf":
            raise KeyError(row["id"])
        with PDF_LOCK, pymupdf.open(row["original"]) as document:
            if not 1 <= number <= len(document):
                raise KeyError(number)
            return bytes(
                document[number - 1]
                .get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                .tobytes("png")
            )


class DocumentStore:
    def __init__(self, store: Store, root: Path) -> None:
        self.store = store
        self.root = root
        (root / "originals").mkdir(exist_ok=True)

    def papers(self) -> list[dict[str, Any]]:
        with self.store.connect() as db:
            rows = db.execute(
                """SELECT p.id, p.metadata, p.original, p.indexed,
                          trim(p.text, char(9,10,13,32)) != '' AS has_text,
                          o.category, o.tags, o.favorite,c.reading,c.edition
                   FROM papers p LEFT JOIN paper_organization o ON p.id=o.paper_id
                   LEFT JOIN catalog c ON c.paper_id=p.id WHERE coalesce(c.removed,0)=0
                   ORDER BY p.rowid DESC"""
            ).fetchall()
        return [
            {
                **self.public_paper(row),
                **self._organization(row),
                "reading": row["reading"] or "未读",
                "edition": row["edition"] or "",
            }
            for row in rows
        ]

    @staticmethod
    def _organization(row: Row) -> dict[str, Any]:
        return {
            "category": row["category"] or "",
            "tags": json.loads(row["tags"] or "[]"),
            "favorite": bool(row["favorite"]),
        }

    def organize(self, paper_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        # A favorite toggle and an open editor may be saved in either order.
        # Keep personal fields out of paper metadata and index snapshots.
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM papers WHERE id=?", (paper_id,)).fetchone():
                raise KeyError(paper_id)
            db.execute("INSERT OR IGNORE INTO paper_organization(paper_id) VALUES (?)", (paper_id,))
            row = db.execute(
                "SELECT * FROM paper_organization WHERE paper_id=?", (paper_id,)
            ).fetchone()
            data = {**self._organization(row), **changes}
            db.execute(
                "UPDATE paper_organization SET category=?, tags=?, favorite=? WHERE paper_id=?",
                (data["category"], dumps(data["tags"]), data["favorite"], paper_id),
            )
        return {"id": paper_id, **data}

    def reader_source(self, paper_id: str) -> Row:
        """Fetch just the original file reference, independent of full extracted text."""
        with self.store.connect() as db:
            row: Row | None = db.execute(
                "SELECT id, original FROM papers WHERE id=?", (paper_id,)
            ).fetchone()
        if row is None or not row["original"] or not Path(row["original"]).is_file():
            raise KeyError(paper_id)
        return row

    def paper(self, paper_id: str) -> Row:
        with self.store.connect() as db:
            row: Row | None = db.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
        if row is None:
            raise KeyError(paper_id)
        return row

    @staticmethod
    def public_paper(row: Row) -> dict[str, Any]:
        meta = json.loads(row["metadata"])
        has_text = bool(row["has_text"]) if "has_text" in row.keys() else bool(row["text"].strip())
        return {
            "id": row["id"],
            "title": meta.get("title", row["id"]),
            "authors": meta.get("authors", []),
            "published": meta.get("published", ""),
            "venue": meta.get("venue", ""),
            "source": public_url(
                meta.get("source_url") or meta.get("source") or meta.get("pdf_url")
            ),
            "format": Path(row["original"]).suffix[1:] if row["original"] else "",
            "has_original": bool(row["original"]),
            "has_text": has_text,
            "document_status": "parsed"
            if has_text
            else "empty"
            if row["original"]
            else "missing_source",
            "indexed": bool(row["indexed"]),
        }

    def find_arxiv(self, identifier: str) -> Row | None:
        identity = re.sub(r"v\d+$", "", arxiv_id(identifier))
        with self.store.connect() as db:
            rows: list[Row] = db.execute("SELECT * FROM papers").fetchall()
        for row in rows:
            meta = json.loads(row["metadata"])
            source = meta.get("arxiv_id") or meta.get("source_url") or meta.get("source", "")
            try:
                if re.sub(r"v\d+$", "", arxiv_id(source)) == identity:
                    return row
            except ValueError:
                continue
        return None

    def import_file(
        self, path: Path, filename: str, *, metadata: dict[str, Any] | None = None
    ) -> dict[str, str]:
        checkpoint()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pid = metadata["paper_id"] if metadata else "upload-" + digest[:24]
        with self.store.connect() as db:
            exists = db.execute(
                "SELECT id,original,metadata FROM papers WHERE id IN (?,?) OR json_extract(metadata,'$.pdf_sha256')=?",
                (pid, "upload-" + digest[:24], digest),
            ).fetchone()
        if exists and exists["original"] and Path(exists["original"]).is_file():
            if document_version(Path(exists["original"]), "") != digest:
                raise ValueError("同一论文标识对应不同版本的原文，已保留现有文档。")
            begin_commit("import")
            if metadata:
                enriched = {
                    **json.loads(exists["metadata"]),
                    **metadata,
                    "paper_id": exists["id"],
                    "pdf_sha256": digest,
                }
                with self.store.connect() as db:
                    db.execute(
                        "UPDATE papers SET metadata=? WHERE id=?", (dumps(enriched), exists["id"])
                    )
            path.unlink()
            return {"paper_id": exists["id"], "message": "这份文档已在论文库中。"}
        title, text = DocumentProcessor.parse(path, filename)
        inferred = pdf_fields(path) if not metadata else {}
        destination = self.root / "originals" / (pid + path.suffix)
        begin_commit("import")
        path.replace(destination)
        meta = {
            "paper_id": pid,
            "title": title,
            "source": f"local:{pid}",
            **inferred,
            **(metadata or {}),
            "pdf_sha256": digest,
        }
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO papers(id,metadata,original,text) VALUES (?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata,original=excluded.original,text=excluded.text,indexed=0",
                (pid, dumps(meta), str(destination), text),
            )
        return {"paper_id": pid, "message": "原文已保存。点击“更新检索索引”后可用于问答。"}
