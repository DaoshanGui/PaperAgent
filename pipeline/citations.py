"""Render verified chunk references as paper-level numbers for readers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from domain.models import Citation, Claim, Excerpt, GroundingResult

CITATION_PATTERN = re.compile(r"\[[ \t]*([^\[\]/\s]+)[ \t]*/[ \t]*([^\[\]/\s]+)[ \t]*\]")


_GROUP = re.compile(CITATION_PATTERN.pattern + r"(?:[ \t]*" + CITATION_PATTERN.pattern + r")*")


def _claims(answer: str, audit: Mapping[str, Any]) -> list[tuple[int, int, Claim]]:
    """Resolve ordered audit units using original text, never model-supplied locations."""
    records = audit.get("claims")
    if (
        audit.get("valid") is not True
        or audit.get("all_claims_covered") is not True
        or audit.get("action") not in ("answer", "partial_answer")
        or not isinstance(records, list)
    ):
        return []
    result: list[tuple[int, int, Claim]] = []
    cursor = 0
    for record in records:
        if not isinstance(record, Mapping):
            continue
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        start = answer.find(text, cursor)
        if start < 0:
            continue
        cursor = start + len(text)
        # Keep a compound assertion intact unless punctuation separates cited statements.
        groups = list(_GROUP.finditer(text))
        left = 0
        for index, group in enumerate(groups):
            boundary = re.match(r"\s*[.。！？!?；;]+", text[group.end() :])
            if index == len(groups) - 1:
                right = len(text)
            elif boundary:
                right = group.end() + boundary.end()
            else:
                continue
            part = text[left:right].strip()
            sources = tuple(dict.fromkeys(CITATION_PATTERN.findall(part)))
            claim = Claim(
                len(result) + 1,
                part,
                sources,
                record.get("kind", "paper"),
                record.get("supported") is True,
                tuple(record["task_ids"]) if isinstance(record.get("task_ids"), list) else None,
            )
            result.append((start + left, start + right, claim))
            left = right
    return result


def bind_answer(answer: str, audit: object = None) -> GroundingResult:
    """Keep one bibliography number per paper and one identity per clickable occurrence."""
    regions = _claims(answer, audit) if isinstance(audit, Mapping) else []
    ranges = audit.get("source_ranges", []) if regions and isinstance(audit, Mapping) else []
    if ranges and [(r["paper_id"], r["chunk_id"]) for r in ranges] != CITATION_PATTERN.findall(
        answer
    ):
        raise ValueError("Source ranges do not match the audited answer")
    index = 0
    citations: list[Citation] = []
    numbers: dict[str, int] = {}
    cursor = 0
    body = ""
    for group in _GROUP.finditer(answer):
        body += answer[cursor : group.start()]
        cursor = group.end()
        by_paper: dict[str, list[str]] = {}
        excerpts: dict[str, list[Excerpt]] = {}
        for paper, chunk in CITATION_PATTERN.findall(group[0]):
            if chunk not in by_paper.setdefault(paper, []):
                by_paper[paper].append(chunk)
            if ranges:
                item = ranges[index]
                excerpts.setdefault(paper, []).append(Excerpt(chunk, item["start"], item["end"]))
                index += 1
        claim = next(
            (c for start, end, c in regions if start <= group.start() and group.end() <= end),
            Claim(0, "", (), kind="unverified"),
        )
        for paper, chunks in by_paper.items():
            number = numbers.setdefault(paper, len(numbers) + 1)
            start = len(body)
            body += f"[{number}]"
            citations.append(
                Citation(
                    len(citations) + 1,
                    number,
                    paper,
                    tuple(chunks),
                    claim,
                    start,
                    len(body),
                    tuple(excerpts.get(paper, [])),
                )
            )
    return GroundingResult(
        body + answer[cursor:], tuple(c for _, _, c in regions), tuple(citations)
    )


def format_references(
    answer: str,
    evidence: list[dict[str, Any]],
    metadata_path: Path,
) -> tuple[str, list[dict[str, Any]]]:
    return render_references(bind_answer(answer), evidence, metadata_path)


def render_references(
    grounding: GroundingResult,
    evidence: list[dict[str, Any]],
    metadata_path: Path,
) -> tuple[str, list[dict[str, Any]]]:
    body = grounding.body
    pairs = list(
        dict.fromkeys((c.paper_id, cid) for c in grounding.citations for cid in c.chunk_ids)
    )
    if not pairs:
        return body, []
    by_pair = {(item["paper_id"], item["chunk_id"]): item for item in evidence}
    metadata = {}
    if metadata_path.exists():
        metadata = {
            item["paper_id"]: item
            for line in metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for item in [json.loads(line)]
        }
    references: dict[str, dict[str, Any]] = {}
    for paper, chunk in pairs:
        item = by_pair[(paper, chunk)]
        if paper in references:
            references[paper]["chunk_ids"].append(chunk)
            continue
        meta = metadata.get(paper, {})
        # A custom corpus can reuse an ID; enrich only when the source matches.
        if not item.get("source") or item["source"] not in {
            meta.get("source_url"),
            meta.get("pdf_url"),
        }:
            meta = {}
        references[paper] = {
            "number": len(references) + 1,
            "paper_id": paper,
            "chunk_ids": [chunk],
            "title": item.get("title") or meta.get("title") or paper,
            "source": meta.get("source_url") or item.get("source", ""),
            "venue": meta.get("venue") or item.get("venue", ""),
            "published": meta.get("published") or item.get("published", ""),
        }

    lines = []
    for ref in references.values():
        details = "；".join(
            str(ref[k]) for k in ("title", "venue", "published", "source") if ref[k]
        )
        lines.append(f"[{ref['number']}] {details}")
    return body.rstrip() + "\n\n参考文献\n" + "\n".join(lines), list(references.values())
