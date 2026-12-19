"""Compatibility facade for the workspace's documents, reader and search indexes."""

import re
import unicodedata
from pathlib import Path
from threading import RLock

from corpus.indexing import build_indexes
from corpus.pdf_text import PDF_LOCK, _order_page_text
from domain.execution import checkpoint
from retrieval.config import RetrievalConfig
from web.documents import DocumentProcessor, DocumentStore
from web.index_manager import IndexManager


class Library:
    def __init__(self, store, root: Path, config: RetrievalConfig):
        self.store, self.root = store, root
        # Online imports can also arrive from the interactive worker.
        self._writer = RLock()
        self.documents = DocumentStore(store, root)
        self.indexes = IndexManager(store, root, config)

    @property
    def base_config(self):
        return self.indexes.base_config

    @base_config.setter
    def base_config(self, value):
        self.indexes.base_config = value

    @property
    def config(self):
        return self.indexes.config

    def bootstrap(self):
        self.indexes.bootstrap()

    def rebuild(self):
        with self._writer:
            return self.indexes.rebuild(build_indexes)

    def rollback(self):
        with self._writer:
            checkpoint()
            return self.indexes.rollback()

    def paper(self, paper_id):
        return self.documents.paper(paper_id)

    def papers(self):
        papers = self.documents.papers()
        for paper in papers:
            pid = paper["id"]
            if pid in self.indexes.stale:
                paper["index_status"] = "stale"
            elif paper["indexed"]:
                paper["index_status"] = "ready"
            elif pid in self.indexes.skipped or not paper["has_text"]:
                paper["index_status"] = "skipped"
            else:
                paper["index_status"] = "pending"
        return papers

    public_paper = staticmethod(DocumentStore.public_paper)

    def find_arxiv(self, identifier):
        return self.documents.find_arxiv(identifier)

    def import_file(self, path, filename, *, metadata=None):
        with self._writer:
            return self.documents.import_file(path, filename, metadata=metadata)

    def reader_pages(self, paper_id, *, layout=False, page_number=None):
        return DocumentProcessor.pages(self.paper(paper_id), layout=layout, page_number=page_number)

    def page_image(self, paper_id, number):
        return DocumentProcessor.page_image(self.paper(paper_id), number)

    def reference_locations(self, paper_id, evidence):
        """Return offsets into original page text, never expose retrieval chunks."""
        evidence = list(evidence)
        if any("document_version" in item for item in evidence):
            row = self.paper(paper_id)
            if not row["original"] or any(item.get("paper_id") != paper_id for item in evidence):
                return []
            try:
                version = DocumentProcessor.identity(row).document_version
            except OSError:
                return []
            return DocumentProcessor.locations(evidence, version)

        # Retain the text-only Python API for old callers without indexed offsets.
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
                    location = {
                        "page": page["page"],
                        "start": offsets[start],
                        "end": offsets[start + len(needle) - 1] + 1,
                    }
                    if location not in locations:
                        locations.append(location)
                    break
        return locations

    def reference_pages(self, paper_id, evidence):
        """Locate exact text spans in originals; omit page links when unmatched."""
        evidence = list(evidence)
        if any("document_version" in item for item in evidence):
            return sorted({r["page"] for r in self.reference_locations(paper_id, evidence)})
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
                snippets.extend(
                    text[start : start + 100]
                    for start in (0, max(0, len(text) // 2 - 50), len(text) - 100)
                )
        with PDF_LOCK, pymupdf.open(row["original"]) as document:
            pages = []
            for page in document:
                text = normalize(_order_page_text(page))
                if any(snippet in text for snippet in snippets):
                    pages.append(page.number + 1)
            return pages
