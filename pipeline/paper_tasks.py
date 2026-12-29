"""Bind verbatim questions to named papers before looking at any search hits."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from retrieval.query import CJK, english_sparse_query


def title_key(text: str) -> str:
    return text.strip().removeprefix("《").removesuffix("》").strip().casefold()


def with_quoted_titles(query: str, translation: Any, titles: Sequence[str]) -> str:
    """Recover omitted identifiers only from literal English titles in the question."""
    try:
        return english_sparse_query(query, translation)
    except ValueError:
        if not titles or not isinstance(translation, str) or not translation.strip():
            raise
        repaired = translation
        for title in titles:
            if CJK.search(title) or title.casefold() not in query.casefold():
                continue
            # A final full stop can be read as part of a method identifier.
            # Separate punctuation only at the end of an actual quoted title.
            pattern = re.escape(title) + r"\.(?=\s|$)"
            repaired = re.sub(pattern, lambda m: m[0][:-1], repaired, flags=re.I)
            if title.casefold() not in repaired.casefold():
                repaired += " " + title
        if repaired == translation:
            raise
        return english_sparse_query(query, repaired)


def _names_in(question: str, targets: Sequence[str]) -> list[str]:
    # Match the longest mention first; e.g. "Agent" inside "Agent Bench" is not
    # a second mention. Never use a substring of a Latin identifier as a name.
    names = {title_key(name): name for name in targets if title_key(name)}
    if not names:
        return []
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    pattern = rf"(?<![a-z0-9_])(?:{alternatives})(?![a-z0-9_])"
    return list(dict.fromkeys(names[m.group()] for m in re.finditer(pattern, question.casefold())))


def owners(question: str, targets: Sequence[str]) -> list[str]:
    if len(targets) == 2:
        former = re.search(r"前者|\bthe former\b", question, re.I)
        latter = re.search(r"后者|\bthe latter\b", question, re.I)
        if bool(former) != bool(latter):
            return [targets[0] if former else targets[1]]
    return _names_in(question, targets) or list(targets)


def validate_tasks(
    raw: Any, targets: list[str], message: str, subquestions: list[str]
) -> list[dict[str, str]]:
    """Model suggestions cannot introduce a target, invent a question or omit a paper."""
    if not isinstance(raw, list) or len(targets) < 2:
        raise ValueError("paper_tasks requires multiple comparison_targets")
    result = []
    seen = set()
    labels = {title_key(t): t for t in targets}
    titles = list(dict.fromkeys(re.findall(r"《([^《》\n]+)》", message)))
    clauses = re.split(r"[?？;；\n]+", message)
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("target"), str):
            raise ValueError("expected a named paper task")
        target = labels.get(title_key(item["target"]))
        if not target:
            raise ValueError("unknown paper_tasks target")
        question = item.get("question")
        if not isinstance(question, str) or not question.strip() or question not in message:
            raise ValueError("paper task question must be quoted from the current message")
        question = question.strip()
        sources = [clause for clause in clauses if question.rstrip("?？;；") in clause]
        if target not in owners(question, targets) or (
            sources and not any(target in owners(clause, targets) for clause in sources)
        ):
            raise ValueError("question belongs to another target")
        if (target, question) in seen:
            continue
        seen.add((target, question))
        row = {"target": target, "question": question}
        if item.get("sparse_query_en"):
            row["sparse_query_en"] = with_quoted_titles(question, item["sparse_query_en"], titles)
        result.append(row)
    if set(targets) != {row["target"] for row in result}:
        raise ValueError("paper_tasks must include all comparison_targets")
    if any(
        not any(q in row["question"] or row["question"] in q for row in result)
        for q in subquestions
    ):
        raise ValueError("paper_tasks dropped a subquestion")
    return result


def assign(targets: Sequence[str], parts: Sequence[str]) -> list[tuple[str, str]]:
    """Support earlier NLU results without per-paper assignments."""
    if len(targets) < 2:
        return [(targets[0] if targets else "", q) for q in parts]
    grouped: dict[str, list[str]] = {name: [] for name in targets}
    for part in parts:
        # Separate a pair of anaphoric clauses while keeping their shared topic.
        pair = re.fullmatch(r"(.*?)(前者.+?)[，,、]\s*(后者.+)", part)
        if pair and len(targets) == 2:
            common, first, second = pair.groups()
            for target, clause in zip(targets, (first, second), strict=True):
                grouped[target].append(common + clause)
            continue
        for target in owners(part, targets):
            grouped[target].append(part)
    # An omitted target still needs a task. Never silently shrink a comparison.
    return [(name, q) for name, qs in grouped.items() for q in dict.fromkeys(qs or [name])]


def focus_query(question: str, target: str, targets: Sequence[str]) -> str:
    """Drop other names in a joint request without adding facts or inferred synonyms."""
    mentions = _names_in(question, targets)
    if len(mentions) < 2:
        return question
    text = question
    for name in sorted(mentions, key=len, reverse=True):
        name = name.strip("《》")
        text = re.sub(rf"(?<![a-z0-9_])《?{re.escape(name)}》?(?![a-z0-9_])", " ", text, flags=re.I)
    text = re.sub(
        r"^(?:\s|[、,，]|对比|比较|与|和|及|各自|分别|的|\b(?:compare|contrast|and|vs|with)\b)+",
        "",
        text,
        flags=re.I,
    )
    return f"{target} {text}".strip()
