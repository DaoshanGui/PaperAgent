"""Resolve a name using only the current searchable papers, never a search rank."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from pipeline.paper_tasks import title_key

_DASH = re.compile(r"[-‐‑‒–—−\s]+")
_CJK = re.compile(r"[\u3400-\u9fff]")
# Restrict method attribution to declarations. Related work, citations, baselines
# and incidental occurrences of an identifier are not definitions.
_DECLARATION = re.compile(
    r"\b(?:we\s+(?:call|name|dub|denote|term|refer to)"
    r"(?:\s+(?:it|this|the|our|these|resulting|model[s]?|method|approach|system|as)){0,6}"
    r"|we\s+(?:propose|introduce|present)(?:\s+(?:a|an|the|new|novel|model|method|called)){0,5}"
    r"|(?:model|method|approach|system|architecture|algorithm|framework),?\s+we call"
    r"|(?:we (?:train|develop|build)|our)\s+(?:\w+\s+){0,3}(?:model|method|system),?\s+(?:called|named))"
    r"\s+[\s\"'“]*$",
    re.I,
)
_CHINESE_DECLARATION = re.compile(
    r"(?:我们(?:将(?:其|该模型|该方法)称为|提出(?:了)?|命名为)|本文提出(?:了)?)[“「\s]*$"
)
_EXCLUDED_SECTION = re.compile(
    r"reference|bibliograph|related work|acknowledg|参考文献|相关工作", re.I
)


def normalized(text: str) -> str:
    text = title_key(unicodedata.normalize("NFKC", text)).strip("“”\"'‘’")
    return _DASH.sub(" ", text).strip()


def translated_names(nlu: Mapping[str, Any], raw: Any) -> dict[str, str]:
    """Accept optional translations only for declared Chinese mentions and verbatim query terms."""
    if not isinstance(raw, dict):
        return {}
    names = set(nlu.get("comparison_targets", [])) | set(nlu.get("resolved_references", []))
    english = normalized(nlu.get("sparse_query_en", ""))
    result = {}
    for name, value in raw.items():
        if name not in names or not _CJK.search(name) or not isinstance(value, str):
            continue
        alias = normalized(value)
        if (
            2 <= len(alias) <= 150
            and not _CJK.search(value)
            and re.search(r"[a-z]", alias)
            and re.search(rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])", english)
        ):
            result[name] = value.strip()
    # Reordering the names in the translation cannot justify swapping two assignments.
    original = normalized(nlu["standalone_query"])
    ordered = sorted(result, key=lambda name: original.find(normalized(name)))
    offsets = [english.find(normalized(result[name])) for name in ordered]
    if offsets != sorted(set(offsets)):
        return {}
    return result


@dataclass(frozen=True)
class Match:
    name: str
    via: str
    candidates: tuple[str, ...]
    alias: str = ""
    source_chunk: str = ""

    @property
    def paper_id(self) -> str | None:
        return self.candidates[0] if len(self.candidates) == 1 else None


class PaperIndex:
    """A per-turn view. Only rows visible in this index snapshot can be candidates."""

    def __init__(self, rows: Iterable[Mapping[str, Any]]) -> None:
        self.titles: dict[str, str] = {}
        self.rows: list[Mapping[str, Any]] = []
        self.exact: dict[str, set[str]] = {}
        self.prefixes: dict[str, set[str]] = {}
        for row in rows:
            self.rows.append(row)
            pid = row["paper_id"]
            if pid in self.titles:
                continue
            title = self.titles[pid] = row["title"]
            self.exact.setdefault(normalized(title), set()).add(pid)
            self.prefixes.setdefault(normalized(pid), set()).add(pid)
            prefix = normalized(re.split(r"[:：]", title, 1)[0])
            if prefix:
                self.prefixes.setdefault(prefix, set()).add(pid)

    def _declarations(self, term: str) -> dict[str, str]:
        if len(term) < 2 or len(term) > 150 or not (re.search(r"[a-z]", term) or _CJK.search(term)):
            return {}
        # Use the literal identifier as a whole word, never a substring of a
        # longer method name. A paper may cite a different method many times.
        pattern = re.compile(
            r"(?<![a-z0-9_-])"
            + r"[\s‐‑–—-]+".join(map(re.escape, term.split()))
            + r"(?![a-z0-9_-])",
            re.I,
        )
        hits: dict[str, str] = {}
        for row in self.rows:
            if _EXCLUDED_SECTION.search(row.get("section", "")) or not row.get("chunk_id"):
                continue
            text = row.get("text", "")
            for match in pattern.finditer(text):
                prefix = text[max(0, match.start() - 120) : match.start()]
                # A parenthesized abbreviation is valid only next to a definition.
                abbreviation = re.search(
                    r"(?:\bwe (?:introduce|propose|present) )[^.;:()\n]{3,96}\($", prefix, re.I
                )
                if (
                    _DECLARATION.search(prefix)
                    or _CHINESE_DECLARATION.search(prefix)
                    or (abbreviation and text[match.end() :].startswith(")") and match[0].isupper())
                ):
                    hits.setdefault(row["paper_id"], row["chunk_id"])
                    break
        return hits

    def lookup(self, name: str, translation: str = "") -> Match:
        key = normalized(name)
        for term, alias in ((key, ""), (normalized(translation), translation)):
            if not term:
                continue
            if term not in self.exact and term not in self.prefixes:
                term = re.sub(r"(?<=\S)(?:这篇论文|论文|一文| paper)$", "", term)
            direct = self.exact.get(term)
            if direct:
                return Match(name, "title", tuple(sorted(direct)), alias)
            short = self.prefixes.get(term)
            if short:
                return Match(name, "short_title_or_id", tuple(sorted(short)), alias)
            if len(term.split()) >= 2 and len(term) >= 7:
                starts = {
                    pid
                    for pid, title in self.titles.items()
                    if normalized(title).startswith(term + " ")
                }
                if starts:
                    return Match(name, "title_phrase", tuple(sorted(starts)), alias)
            declarations = self._declarations(term)
            if declarations:
                ids = tuple(sorted(declarations))
                return Match(
                    name, "declaration", ids, alias, declarations[ids[0]] if len(ids) == 1 else ""
                )
        return Match(name, "unresolved", ())

    def mentions(self, query: str) -> list[str]:
        """Recover literal, non-overlapping title mentions when NLU omits a name."""
        found: list[tuple[int, int, str]] = []
        for title in self.titles.values():
            for name in (title, re.split(r"[:：]", title, 1)[0].strip()):
                if len(name) < 3:
                    continue
                for match in re.finditer(
                    rf"(?<![a-z0-9_-]){re.escape(name)}(?![a-z0-9_-])", query, re.I
                ):
                    found.append((match.start(), -match.end(), match.group()))
        end = 0
        names = []
        for start, neg_end, name in sorted(found):
            if start >= end:
                names.append(name)
                end = -neg_end
        return list(dict.fromkeys(names))


def specific_question(query: str) -> bool:
    """Promote attributed facts or independent method questions, not a glossary."""
    if re.search(
        r"《[^》]+》|论文中|论文里|原文|文中|引用出处|\b(?:the paper|papers report|cite sources)\b",
        query,
        re.I,
    ):
        return True
    if re.search(
        r"多少|几个|实验结果|数据集|准确率|哪几|\b(?:how many|how much|dataset|accuracy)\b",
        query,
        re.I,
    ):
        return True
    parts = [part for part in re.split(r"[?？;；\n]+", query) if part.strip()]
    details = r"如何|怎样|哪[一二三四五两几种些]|用了|采用|使用|怎么|\b(?:how (?:do|does|did)|which|what (?:did|does))\b"
    return len(parts) >= 2 and sum(bool(re.search(details, p, re.I)) for p in parts) >= 2


def _label(value: str) -> str:
    return re.sub(r"[\[\]<>*_~\x60\\#\r\n]", " ", value).strip()[:120]


def resolve_query(nlu: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve only in-corpus names. The NLU never supplies a trusted paper ID."""
    index = PaperIndex(rows)
    query = nlu["standalone_query"]
    aliases = nlu.get("paper_aliases", {})
    explicit = nlu.get("comparison_targets") or re.findall(r"《([^《》\n]+)》", query)
    names = explicit or nlu.get("resolved_references", [])
    matches = [index.lookup(name, aliases.get(name, "")) for name in dict.fromkeys(names)]
    if not explicit:
        # References can also be metrics, methods or datasets.
        matches = [m for m in matches if m.candidates]
        if not matches or specific_question(query):
            covered = {pid for m in matches for pid in m.candidates}
            for name in index.mentions(query):
                hit = index.lookup(name)
                if hit.candidates and covered.isdisjoint(hit.candidates):
                    matches.append(hit)
                    covered.update(hit.candidates)
    result: dict[str, Any] = {
        "matches": [
            {
                "name": m.name,
                "via": m.via,
                "paper_id": m.paper_id,
                "title": index.titles.get(m.paper_id or "", ""),
                "candidates": list(m.candidates),
                "alias": m.alias,
                "source_chunk": m.source_chunk,
            }
            for m in matches
        ],
        "initial_route": "evidence" if nlu["needs_retrieval"] else "general",
        "route": "unchanged",
    }
    if not matches:
        return result
    if not nlu["needs_retrieval"] and not specific_question(query):
        return result
    for m in matches:
        if len(m.candidates) > 1:
            options = "、".join(
                f"《{_label(index.titles[pid])}》（{_label(pid)}）" for pid in m.candidates[:5]
            )
            return {
                **result,
                "route": "clarify",
                "reason": f"名称“{_label(m.name)}”对应多篇论文。请指明完整标题或论文 ID。候选有{options}。",
            }
    if not any(m.paper_id for m in matches):
        return {
            **result,
            "route": "clarify",
            "reason": "当前论文库无法确认这些名称，请提供完整论文标题或论文 ID。",
        }
    return {**result, "route": "evidence"}
