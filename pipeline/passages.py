"""Join overlapping reads without losing the identity or offsets of the original chunks."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from retrieval.provenance import verify_version

Row = Mapping[str, Any]
Read = tuple[str, dict[str, Any]]
_ABSTRACT = {"abstract", "摘要"}
_OPENING = _ABSTRACT | {"introduction", "引言"}
_OVERVIEW = re.compile(
    r"贡献|概述|摘要|核心思想|主要内容|\b(?:contribut\w*|abstract|overview|summari[sz]\w*)\b", re.I
)
_OVERVIEW_ONLY = re.compile(
    r"(?:(?:核心|主要)?贡献|概述|核心思想|主要内容|(?:main |key |core )?contributions?|overview)[?？]?",
    re.I,
)
_END = re.compile(r"""[。！？!?]|[.](?=\s|$)|\n\s*\n""")
_CLOSED = re.compile(r"""[。！？.!?]["'”’）)]*$""")


def context_anchor(rows: Sequence[Row]) -> str | None:
    """Fill one hole between high-ranking hits, then prefer an unfinished boundary."""
    indexed = [row for row in rows if type(row.get("chunk_index")) is int]
    positions = {row["chunk_index"] for row in indexed}

    def gaps(row: Row) -> int:
        i = row["chunk_index"]
        return sum(i + d not in positions and i + 2 * d in positions for d in (-1, 1))

    if indexed:
        anchor = max(indexed, key=gaps)
        if gaps(anchor):
            return str(anchor["chunk_id"])
    # A clipped body passage is more likely to need context than a synopsis.
    for row in sorted(indexed[:2], key=lambda r: r["section"].casefold() in _ABSTRACT):
        i, text = row["chunk_index"], row["text"].strip()
        if (i + 1 not in positions and not _CLOSED.search(text)) or (
            i > 0 and i - 1 not in positions and text[:1].islower()
        ):
            return str(row["chunk_id"])
    return None


def supplement(rows: Sequence[Row], search: Row, abstract: Row | None) -> Read | None:
    """Choose one complementary read without using titles or text from other papers."""
    if not rows:
        return None
    if abstract:
        first = abstract["chunk_index"]
        if _OVERVIEW.search(search["query"]):
            # "Abstract" can recur in a survey or in an appendix.
            if not any(
                r["section"] == abstract["section"] and r["chunk_index"] in (first, first + 1)
                for r in rows
            ):
                return "retrieve_chunk", {"chunk_id": abstract["chunk_id"], "context": 0}
        elif not any(r["section"].casefold() in _OPENING for r in rows):
            # Combine a detail from the body with the authors' own summary.
            filters = {**search["filters"], "sections": [abstract["section"]]}
            return "search_papers", {**search, "filters": filters, "top_k": 2}
    anchor = context_anchor(rows)
    if anchor:
        return "retrieve_chunk", {"chunk_id": anchor, "context": 1}
    return None


def plan_supplement(
    rows: Sequence[Row], search: Row, paper: Sequence[Row], *, allow_overview_stop: bool
) -> tuple[Read | None, str | None]:
    """Use catalogue metadata and already read text only. A stop never verifies a claim."""
    abstracts = [r for r in paper if r["section"].casefold() in _ABSTRACT]
    first = min(
        (r for r in abstracts if type(r.get("chunk_index")) is int),
        key=lambda r: r["chunk_index"],
        default=None,
    )
    request = supplement(rows, search, first)
    if not request:
        return None, None
    if not paper or len({r.get("document_version") for r in (*paper, *rows)}) != 1:
        return request, None
    name, args = request
    if name == "search_papers":
        # Ranking cannot change the choice when the entire section is one chunk.
        if first and len(abstracts) == 1:
            return (
                "retrieve_chunk",
                {"chunk_id": first["chunk_id"], "context": 0},
            ), "read_single_abstract"
        return request, None
    if not args["context"] or any(type(r.get("chunk_index")) is not int for r in paper):
        return request, None

    read = {r["chunk_id"]: r for r in rows}
    anchor = read[args["chunk_id"]]
    i = anchor["chunk_index"]
    if not any(r["chunk_id"] == anchor["chunk_id"] and r["chunk_index"] == i for r in paper):
        return request, None
    unseen = [r for r in paper if abs(r["chunk_index"] - i) <= 1 and r["chunk_id"] not in read]
    if not unseen:
        return None, "skip_no_new_neighbor"
    if (
        not allow_overview_stop
        or not first
        or not _OVERVIEW_ONLY.fullmatch(search["query"].strip())
    ):
        return request, None
    # Keep bridges, abstract continuations and explicit contribution lists,
    # even if the opening already contains a summary.
    opening = read.get(first["chunk_id"])
    positions = {r.get("chunk_index") for r in rows}
    if (
        opening
        and any(_CLOSED.search(opening["text"][a:b]) for a, b in _sentences(opening["text"]))
        and not _OVERVIEW.search(anchor["text"])
        and sum(r["section"].casefold() in _OPENING for r in rows) >= 2
        and all(r["section"].casefold() not in _ABSTRACT for r in unseen)
        and not any(2 * r["chunk_index"] - i in positions for r in unseen)
    ):
        return None, "skip_overview_neighbors"
    return request, None


def _overlap(left: Row, right: Row) -> int:
    if any(
        left.get(key) != right.get(key)
        for key in ("paper_id", "document_version", "source", "section")
    ):
        return 0
    if (
        type(left.get("chunk_index")) is not int
        or type(right.get("chunk_index")) is not int
        or right["chunk_index"] != left["chunk_index"] + 1
    ):
        return 0
    if left.get("source_spans") and right.get("source_spans"):
        last, first = left["source_spans"][-1], right["source_spans"][0]
        if (last["page"], last["end"]) <= (first["page"], first["start"]):
            return 0
    # Old indexes have no page map. Never infer continuity just from consecutive IDs.
    a: str = left["text"]
    b: str = right["text"]
    n = min(len(a), len(b)) - 1
    if n < 16:
        return 0
    start = a.find(b[:16], len(a) - n)
    overlap = 0
    while start >= 0:
        if b.startswith(a[start:]):
            if overlap:
                return 0  # Repeating text gives multiple possible boundaries.
            overlap = len(a) - start
        start = a.find(b[:16], start + 1)
    return overlap


@dataclass(frozen=True)
class Passage:
    text: str
    # Start positions of the original, unmodified chunks within the joined passage.
    parts: list[tuple[int, Row]]

    def sources(self, start: int, end: int) -> list[dict[str, Any]]:
        """Cover a sentence with the fewest actual reads. Never count an overlap twice."""
        cursor = start
        result = []
        while cursor < end:
            # Prefer the earliest source for a sentence fully contained in two windows.
            candidates = [(i, r) for i, r in self.parts if i <= cursor < i + len(r["text"])]
            i, row = max(candidates, key=lambda item: min(end, item[0] + len(item[1]["text"])))
            stop = min(end, i + len(row["text"]))
            result.append(
                dict(
                    paper_id=row["paper_id"],
                    chunk_id=row["chunk_id"],
                    start=cursor - i,
                    end=stop - i,
                )
            )
            cursor = stop
        return result


def assemble(rows: Sequence[Row], tasks: Mapping[str, Any]) -> list[Passage]:
    """Consecutive windows of the same task can share text. Preserve group relevance order."""
    groups: dict[tuple[Any, ...], list[tuple[int, Row]]] = {}
    for rank, row in enumerate(rows):
        verify_version(row)
        owners = tuple(tid for tid, t in tasks.items() if row["chunk_id"] in t["ids"])
        groups.setdefault((row["paper_id"], owners), []).append((rank, row))
    result = []
    for group in groups.values():
        group.sort(key=lambda pair: pair[1].get("chunk_index", 0))
        parts: list[tuple[int, Row]] = []
        text = ""
        priority = len(rows)
        for rank, row in group:
            overlap = _overlap(parts[-1][1], row) if parts else 0
            if not overlap and parts:
                result.append((priority, Passage(text, parts)))
                parts, text, priority = [], "", len(rows)
            parts.append((len(text) - overlap, row))
            priority = min(priority, rank)
            text += row["text"][overlap:]
        result.append((priority, Passage(text, parts)))
    return [p for _, p in sorted(result, key=lambda entry: entry[0])]


def _sentences(text: str) -> list[tuple[int, int]]:
    result = []
    left = 0
    for right in [m.end() for m in _END.finditer(text)] + [len(text)]:
        part = text[left:right]
        if part.strip():
            result.append((right - len(part.lstrip()), left + len(part.rstrip())))
        left = right
    return result


def reading_view(rows: Sequence[Row], tasks: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Show an overlapping sentence once, with all chunks needed to support it."""
    output = []
    for passage in assemble(rows, tasks):
        first = passage.parts[0][1]
        labels = {key: first[key] for key in ("paper_id", "title", "section")}
        if len(passage.parts) == 1:
            output.append(dict(**labels, chunk_id=first["chunk_id"], text=passage.text))
            continue
        # Coalesce adjacent sentences with the same minimal source set.
        runs: list[tuple[list[str], int, int]] = []
        for start, end in _sentences(passage.text):
            ids = [r["chunk_id"] for r in passage.sources(start, end)]
            if runs and runs[-1][0] == ids:
                runs[-1] = (ids, runs[-1][1], end)
            else:
                runs.append((ids, start, end))
        for ids, start, end in runs:
            keys = {"chunk_id": ids[0]} if len(ids) == 1 else {"chunk_ids": ids}
            output.append({**labels, **keys, "text": passage.text[start:end]})
    return output


class ReadingHistory:
    """Compact one bounded tool conversation. Its earlier messages stay in context."""

    def __init__(self) -> None:
        self._shown: set[tuple[tuple[str, ...], str]] = set()
        self._titles: set[tuple[str, str]] = set()

    def render(
        self, rows: Sequence[Row], tasks: Mapping[str, Any], *, initial: bool = False
    ) -> dict[str, Any]:
        visible = []
        repeated: dict[str, None] = {}
        for item in reading_view(rows, tasks):
            ids = tuple(item["chunk_ids"]) if "chunk_ids" in item else (item["chunk_id"],)
            # The same anchor can come back with a newly completed sentence.
            # Never suppress a different span or a new combination of sources.
            key = (ids, item["text"])
            if key in self._shown:
                repeated.update(dict.fromkeys(ids))
                continue
            self._shown.add(key)
            title = (item["paper_id"], item["title"])
            if title in self._titles:
                del item["title"]
            self._titles.add(title)
            visible.append(item)
        payload: dict[str, Any] = {"initial_passages" if initial else "passages": visible}
        if repeated:
            payload["already_read_ids"] = list(repeated)
        return payload


_TAG = re.compile(r"\[S[0-9]+\]")
_LABEL = re.compile(r"\[\s*(?:[sS]\s*\d+[^]/\n]*(?:\]|$)|\d+\s*\])")


class SourceBook:
    """A short marker is valid only within this draft and only for the selected text."""

    def __init__(self, rows: Sequence[Row], tasks: Mapping[str, Any], limit: int):
        self.blocks: list[dict[str, Any]] = []
        self.markers: dict[str, list[dict[str, Any]]] = {}
        for passage in assemble(rows, tasks):
            first = passage.parts[0][1]
            sentences = []
            for start, end in _sentences(passage.text):
                sources = passage.sources(start, end)
                if any(s["end"] > limit for s in sources):
                    continue
                marker = f"[S{len(self.markers) + 1}]"
                self.markers[marker] = sources
                sentences.append({"cite": marker, "text": passage.text[start:end]})
            self.blocks.append(
                dict(
                    title=first["title"],
                    section=first["section"],
                    paper_id=first["paper_id"],
                    tasks=[tid for tid, task in tasks.items() if first["chunk_id"] in task["ids"]],
                    sentences=sentences,
                )
            )

    def expand(self, answer: str) -> tuple[str, list[dict[str, Any]]]:
        ranges = []

        def resolve(match: re.Match[str]) -> str:
            parts = self.markers.get(match[0])
            if not parts:
                return match[0]
            ranges.extend(parts)
            return "".join(f"[{p['paper_id']}/{p['chunk_id']}]" for p in parts)

        expanded = _TAG.sub(resolve, answer)
        if _LABEL.search(expanded):
            raise ValueError("Unknown or malformed source marker. Use the exact supplied markers.")
        return expanded, ranges
