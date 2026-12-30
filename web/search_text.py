"""Unicode text search with reader offsets in original page code points."""

import re
import unicodedata
from collections.abc import Iterator
from typing import Any


def fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _offsets(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    while start < len(text):
        end = start + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        for _ in fold(text[start:end]):
            yield start, end
        start = end


def original_offset(text: str, folded: str, index: int) -> int:
    """Map a hit back before slicing its source, including expanding ligatures."""
    if text.isascii() or (len(text) == len(folded) and fold(text[:index]) == folded[:index]):
        return index
    return next((span[0] for i, span in enumerate(_offsets(text)) if i == index), 0)


def page_matches(pages: list[dict[str, Any]], terms: list[str], limit: int) -> list[dict[str, int]]:
    pattern = re.compile(r"\s+".join(re.escape(t) for t in terms))
    locations: list[dict[str, int]] = []
    for page in pages:
        text = str(page["text"])
        folded = fold(text)
        offsets = None
        for match in pattern.finditer(folded):
            start, end = match.span()
            # A ligature, combining mark or expanding case fold can shift all later positions.
            if len(folded) != len(text) or fold(text[start:end]) != match.group():
                # Consume the mapping once. A TXT or Markdown page can be a whole book.
                if offsets is None:
                    offsets = enumerate(_offsets(text))
                first = next((span for i, span in offsets if i == start), None)
                last = (
                    first
                    if end == start + 1
                    else next((span for i, span in offsets if i == end - 1), None)
                )
                if first is None or last is None:
                    continue
                start, end = first[0], last[1]
            location = {"page": int(page["page"]), "start": start, "end": end}
            if not locations or locations[-1] != location:
                locations.append(location)
            if len(locations) == limit:
                return locations
    return locations
