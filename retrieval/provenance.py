"""Versioned Unicode ranges for normalized chunks, independent of ranking scores."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

from domain.models import EvidenceChunk, SourceSpan


@dataclass(frozen=True)
class Piece:
    text: str
    section: str
    ranges: tuple[tuple[int, int], ...]

    def merge(self, tail: Piece) -> Piece:
        """Coalesce overlapping windows but never bridge an excluded section."""
        ranges = list(self.ranges)
        for start, end in tail.ranges:
            left, right = ranges[-1]
            if start <= right:
                ranges[-1] = left, max(right, end)
            else:
                ranges.append((start, end))
        return Piece(f"{self.text} {tail.text}".strip(), self.section, tuple(ranges))


def document_version(original: Path | None, text: str) -> str:
    if original is not None:
        with original.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    return hashlib.sha256(text.encode()).hexdigest()


def evidence_version(document: str, chunk_id: str, text: str, spans: Sequence[SourceSpan]) -> str:
    payload = [document, chunk_id, text, [span.to_dict() for span in spans]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verify_version(row: Mapping[str, Any]) -> None:
    if not {"document_version", "evidence_version", "source_spans"}.intersection(row):
        return  # Pre-versioning index
    chunk = EvidenceChunk.from_mapping(row)
    if not chunk.document_version or chunk.evidence_version != evidence_version(
        chunk.document_version, chunk.chunk_id, chunk.text, chunk.source_spans
    ):
        raise ValueError("Evidence version does not match the passage or source locations")


class SourceMap:
    """Project a whole document once. A mismatch disables precise links for that paper."""

    def __init__(self, pages: Sequence[str], normalized: str):
        symbols: list[str] = []
        positions: list[tuple[int, int, int]] = []
        for number, page in enumerate(pages, 1):
            if number > 1:
                symbols.append("\n")
                positions.append((number, 0, 0))
            i = 0
            while i < len(page):
                start = i
                i += 1
                while i < len(page) and unicodedata.combining(page[i]):
                    i += 1
                for char in unicodedata.normalize("NFKC", page[start:i]).replace("\x00", ""):
                    symbols.append(char)
                    positions.append((number, start, i))
        joined = "".join(symbols)
        hyphens = {m.start() for m in re.finditer(r"(?<=[A-Za-z])-\n(?=[A-Za-z])", joined)}
        indices = [i for i, c in enumerate(symbols) if not c.isspace() and i not in hyphens]
        self.positions = (
            [positions[i] for i in indices]
            if "".join(symbols[i] for i in indices) == "".join(normalized.split())
            else []
        )

    def spans(self, piece: Piece) -> list[SourceSpan]:
        result = []
        for start, end in piece.ranges:
            for page, points in groupby(self.positions[start:end], key=lambda x: x[0]):
                group = list(points)
                result.append(SourceSpan(page, group[0][1], group[-1][2]))
        return result


def excerpt_locations(
    chunk: EvidenceChunk, pages: Mapping[int, str], start: int, end: int
) -> list[SourceSpan]:
    """Refine an already version-checked span, never search the file for a repeated quote."""
    if not 0 <= start < end <= len(chunk.text):
        return []
    spans = chunk.source_spans
    if any(s.page not in pages or s.end > len(pages[s.page]) for s in spans):
        return []
    slices = [pages[s.page][s.start:s.end] for s in spans]
    mapping = SourceMap(slices, chunk.text)
    left = len("".join(chunk.text[:start].split()))
    right = left + len("".join(chunk.text[start:end].split()))
    projected = mapping.spans(Piece("", "", ((left, right),)))
    result = []
    for span in projected:
        base = spans[span.page - 1]
        result.append(SourceSpan(base.page, base.start + span.start, base.start + span.end))
    return result
