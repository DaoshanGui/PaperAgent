"""Original documents and atomic publication of newly built search indexes."""

import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from corpus.indexing import NoUsableTextError, build_indexes
from corpus.pdf_text import _order_page_text, extract_text_from_pdf
from retrieval.config import RetrievalConfig
from retrieval.corpus import load_local_corpus
from retrieval.literature import arxiv_id
from retrieval.manifest import index_status
from web.library_sources import sync_sources
from web.presentation import public_url
from web.store import dumps


def _snapshot_rows(db):
    return db.execute("SELECT id, metadata, text FROM papers ORDER BY rowid").fetchall()


def _index_report(rows, covered, chunk_count):
    skipped = [
        {
            "paper_id": row["id"],
            "title": json.loads(row["metadata"]).get("title") or row["id"],
            "reason": "no_chunks" if row["text"].strip() else "missing_text",
        }
        for row in rows if row["id"] not in covered
    ]
    message = f"索引更新完成，现可检索 {len(covered)} 篇文档。"
    if skipped:
        examples = "、".join(f"《{p['title']}》" for p in skipped[:3])
        count = f"等 {len(skipped)} 篇" if len(skipped) > 3 else ""
        message += f"{examples}{count}未加入检索，请检查正文是否缺失、重复或过短。"
    return {
        "message": message,
        "paper_count": len(covered),
        "chunk_count": chunk_count,
        "skipped_count": len(skipped),
        "skipped_papers": skipped,
    }


class Library:
    def __init__(self, store, root: Path, config: RetrievalConfig):
        self.store, self.root, self.base_config = store, root, config
        (root / "originals").mkdir(exist_ok=True)
        (root / "indexes").mkdir(exist_ok=True)

    @property
    def config(self):
        active = self.store.setting("active_index")
        return replace(self.base_config, corpus_dir=Path(active)) if active else self.base_config

    @staticmethod
    def _set_coverage(db, paper_ids):
        rows = db.execute("SELECT id, indexed FROM papers").fetchall()
        db.executemany("UPDATE papers SET indexed=? WHERE id=?", (
            (int(row["id"] in paper_ids), row["id"])
            for row in rows if bool(row["indexed"]) != (row["id"] in paper_ids)
        ))

    def bootstrap(self):
        """Reconcile local sources with the actual active index on every startup."""
        indexed = set(index_status(self.config)["paper_ids"])
        with self.store.connect() as db:
            sync_sources(db, self.base_config, self.root / "originals", indexed)
            self._set_coverage(db, indexed)

    def papers(self):
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM papers ORDER BY rowid DESC").fetchall()
        return [self.public_paper(row) for row in rows]

    def paper(self, paper_id):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
        if row is None:
            raise KeyError(paper_id)
        return row

    @staticmethod
    def public_paper(row):
        meta = json.loads(row["metadata"])
        return {"id": row["id"], "title": meta.get("title", row["id"]),
                "authors": meta.get("authors", []), "published": meta.get("published", ""),
                "venue": meta.get("venue", ""),
                "source": public_url(meta.get("source_url") or meta.get("source") or meta.get("pdf_url")),
                "format": Path(row["original"]).suffix[1:] if row["original"] else "",
                "has_original": bool(row["original"]), "has_text": bool(row["text"].strip()),
                "indexed": bool(row["indexed"])}

    def find_arxiv(self, identifier):
        identity = re.sub(r'v\d+$', '', arxiv_id(identifier))
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM papers").fetchall()
        for row in rows:
            meta = json.loads(row["metadata"])
            source = meta.get("arxiv_id") or meta.get("source_url") or meta.get("source", "")
            try:
                if re.sub(r'v\d+$', '', arxiv_id(source)) == identity:
                    return row
            except ValueError:
                continue
        return None

    def import_file(self, path: Path, filename: str, *, metadata=None):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pid = metadata["paper_id"] if metadata else "upload-" + digest[:24]
        with self.store.connect() as db:
            exists = db.execute("SELECT id,original,metadata FROM papers WHERE id IN (?,?) OR json_extract(metadata,'$.pdf_sha256')=?",
                                (pid, "upload-" + digest[:24], digest)).fetchone()
        if exists and exists["original"]:
            if metadata:
                enriched = {**json.loads(exists["metadata"]), **metadata, "paper_id": exists["id"], "pdf_sha256": digest}
                with self.store.connect() as db:
                    db.execute("UPDATE papers SET metadata=? WHERE id=?", (dumps(enriched), exists["id"]))
            path.unlink()
            return {"paper_id": exists["id"], "message": "这份文档已在论文库中。"}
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
        destination = self.root / "originals" / (pid + path.suffix)
        path.replace(destination)
        meta = {"paper_id": pid, "title": title, "source": f"local:{pid}",
                **(metadata or {}), "pdf_sha256": digest}
        with self.store.connect() as db:
            db.execute("INSERT INTO papers(id,metadata,original,text) VALUES (?,?,?,?) "
                       "ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata,original=excluded.original,text=excluded.text,indexed=0",
                       (pid, dumps(meta), str(destination), text))
        return {"paper_id": pid, "message": "原文已保存。点击“更新检索索引”后可用于问答。"}

    def reader_pages(self, paper_id, *, layout=False, page_number=None):
        row = self.paper(paper_id)
        if not row["original"]:
            raise KeyError(paper_id)
        path = Path(row["original"])
        if path.suffix == ".pdf":
            import pymupdf
            with pymupdf.open(path) as document:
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

    def page_image(self, paper_id, number):
        import pymupdf

        row = self.paper(paper_id)
        if not row["original"] or Path(row["original"]).suffix != ".pdf":
            raise KeyError(paper_id)
        with pymupdf.open(row["original"]) as document:
            if not 1 <= number <= len(document):
                raise KeyError(number)
            return document[number - 1].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes("png")

    def reference_locations(self, paper_id, evidence):
        """Return offsets into original page text, never expose retrieval chunks."""
        def indexed(text):
            chars, offsets = [], []
            for index, char in enumerate(text):
                for normalized in unicodedata.normalize("NFKC", char).casefold():
                    if normalized.isalnum():
                        chars.append(normalized)
                        offsets.append(index)
            return "".join(chars), offsets

        locations = []
        pages = self.reader_pages(paper_id)
        for item in evidence:
            for sentence in re.split(r"(?<=[.!?。！？])\s+", item["text"]):
                needle, _ = indexed(sentence)
                if len(needle) < 25:
                    continue
                for page in pages:
                    haystack, offsets = indexed(page["text"])
                    start = haystack.find(needle)
                    if start < 0:
                        continue
                    location = {"page": page["page"], "start": offsets[start],
                                "end": offsets[start + len(needle) - 1] + 1}
                    if location not in locations:
                        locations.append(location)
                    break
        return locations

    def reference_pages(self, paper_id, evidence):
        """Locate exact text spans in originals; omit page links when unmatched."""
        row = self.paper(paper_id)
        if not row["original"] or Path(row["original"]).suffix != ".pdf":
            return []
        import pymupdf

        def normalize(text):
            text = unicodedata.normalize("NFKC", text)
            text = re.sub(r"([A-Za-z])-\s*\n([A-Za-z])", r"\1\2", text)
            return re.sub(r"\s+", "", text).casefold()

        snippets = []
        for item in evidence:
            text = normalize(item["text"])
            if len(text) >= 100:
                snippets.extend(text[start:start + 100] for start in (0, max(0, len(text)//2 - 50), len(text)-100))
        with pymupdf.open(row["original"]) as document:
            pages = []
            for page in document:
                text = normalize(_order_page_text(page))
                if any(snippet in text for snippet in snippets):
                    pages.append(page.number + 1)
            return pages

    def _publish(self, directory, previous, rows, covered):
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute("SELECT value FROM settings WHERE key='active_index'").fetchone()
            if (active[0] if active else None) != previous or _snapshot_rows(db) != rows:
                raise ValueError("构建期间论文库发生变化，请重新更新索引。")
            db.execute("INSERT OR REPLACE INTO settings VALUES ('active_index',?)", (str(directory),))
            self._set_coverage(db, covered)

    def rebuild(self):
        """Only publish a verified snapshot built from the current library contents."""
        previous = self.store.setting("active_index")
        with self.store.connect() as db:
            # Downloads may have completed while the web application was running.
            sync_sources(db, self.base_config, self.root / "originals", set())
            rows = _snapshot_rows(db)
        if not rows:
            raise ValueError("请先导入文档。")
        documents = [
            {**json.loads(row["metadata"]), "paper_id": row["id"], "text": row["text"]}
            for row in rows if row["text"].strip()
        ]
        if not documents:
            raise ValueError("论文库缺少可检索的正文，请先下载或导入文档。")

        directory = self.root / "indexes" / uuid4().hex
        directory.mkdir()
        config = replace(self.base_config, corpus_dir=directory)
        source = directory / "documents.jsonl"
        try:
            source.write_text("\n".join(map(dumps, documents)), encoding="utf-8")
            try:
                build_indexes(config, source=source)
            except NoUsableTextError as exc:
                raise ValueError("没有生成可检索的段落，请检查正文是否过短或仅包含附录、参考文献。") from exc
            source.unlink()
            health = index_status(config)
            covered = set(health["paper_ids"])
            if not health["ready"] or not covered:
                raise ValueError("新索引不完整或校验失败，已保留原索引。")
            if not covered.issubset(doc["paper_id"] for doc in documents):
                raise ValueError("新索引包含不属于本次构建的论文，已保留原索引。")
            report = _index_report(rows, covered, health["manifest"]["chunk_count"])
            self._publish(directory, previous, rows, covered)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        # Cleanup cannot roll back the pointer once the transaction has committed.
        if previous and Path(previous).parent == directory.parent:
            shutil.rmtree(previous, ignore_errors=True)
        return report
