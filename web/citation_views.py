"""Resolve evidence against this workspace without sending private chunk IDs to the browser."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from domain.models import Citation, EvidenceChunk
from pipeline.citations import CITATION_PATTERN
from pipeline.orchestrator import PipelineResult
from retrieval.provenance import excerpt_locations
from web.documents import DocumentProcessor
from web.library import Library
from web.presentation import public_url


def claim_text(text: str) -> str:
    return re.sub(r"[ \t]+(?=[。！？.,;!?])", "", CITATION_PATTERN.sub("", text)).strip()


def public_citations(
    result: PipelineResult, library: Library
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    references = []
    versions: dict[int, str] = {}
    evidence = {(e["paper_id"], e["chunk_id"]): e for e in result.evidence}
    for ref in result.references:
        paper_id = ref["paper_id"]
        try:
            if paper_id.startswith("arxiv-"):
                row = library.find_arxiv(ref["source"])
                if row is None:
                    raise KeyError(paper_id)
                paper_id = row["id"]
            row = library.paper(paper_id)
            has_original = bool(row["original"])
            if has_original:
                versions[ref["number"]] = DocumentProcessor.identity(row).document_version
        except (KeyError, OSError, ValueError):
            has_original = False
        references.append(
            {
                "number": ref["number"],
                "paper_id": paper_id,
                "title": ref["title"],
                "source": public_url(ref.get("source")),
                "published": ref.get("published", ""),
                "venue": ref.get("venue", ""),
                "has_original": has_original,
                "pages": [],
                "locations": [],
                "precision": "paper",
            }
        )

    instances = []

    @lru_cache(maxsize=32)
    def page_text(paper_id: str, page: int) -> str:
        row = library.paper(paper_id)
        return str(DocumentProcessor.pages(row, page_number=page)[0]["text"])

    def refine(citation: Citation, paper_id: str) -> list[dict[str, int]]:
        result = []
        for excerpt in citation.excerpts:
            chunk = EvidenceChunk.from_mapping(evidence[citation.paper_id, excerpt.chunk_id])
            pages = {s.page: page_text(paper_id, s.page) for s in chunk.source_spans}
            spans = excerpt_locations(chunk, pages, excerpt.start, excerpt.end)
            if not spans:
                return []
            for span in spans:
                if span.to_dict() not in result:
                    result.append(span.to_dict())
        return result

    for citation in result.citation_instances:
        ref = references[citation.number - 1]
        version = versions.get(citation.number, "")
        cited = [evidence[(citation.paper_id, cid)] for cid in citation.chunk_ids]
        locations = DocumentProcessor.locations(cited, version)
        if locations and citation.excerpts:
            try:
                locations = refine(citation, ref["paper_id"]) or locations
            except (KeyError, OSError, IndexError, ValueError):
                locations = []
        instances.append(
            {
                "id": citation.id,
                "number": citation.number,
                "paper_id": ref["paper_id"],
                "claim": claim_text(citation.claim.text),
                "claim_id": citation.claim.id,
                "precision": "span" if locations else "paper",
                "document_version": version if locations else "",
                "locations": locations,
            }
        )
    return references, instances
