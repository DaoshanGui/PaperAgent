"""A section prior over the existing cross-encoder and fusion ranks."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from retrieval.rerank import blend_ranks

EVIDENCE_MODE = "evidence_rerank"
STANDARD_MODE = "hybrid_rerank"
RETRIEVAL_WEIGHT = 0.2
SECTION_BONUS = 0.25

_OVERVIEW = re.compile(
    r"贡献|概述|摘要|核心思想|主要内容|\b(?:contribut\w*|abstract|overview|summari[sz]\w*)\b", re.I
)
_SPECIFIC = re.compile(
    r"效果|表现|结果|性能|准确率|成功率|局限|限制|缺陷|不足|\b(?:performance|results?|accuracy|limitations?|weakness(?:es)?)\b",
    re.I,
)
_ABSTRACT = {"abstract", "摘要"}
_SUMMARY = _ABSTRACT | {"introduction", "conclusion", "引言", "结论"}
_COMPARISON = re.compile(r"比较|对比|相比|分别|异同|\b(?:compar\w+|contrast\w*|versus|vs)\b", re.I)


def _section(candidate: dict) -> str:
    return (candidate.get("section") or "").strip().casefold()


def rank_evidence(
    query: str,
    candidates: Mapping[str, dict],
    cross_order: Sequence[str],
    *,
    retrieval_weight: float = RETRIEVAL_WEIGHT,
    section_bonus: float = SECTION_BONUS,
) -> list[tuple[str, float]]:
    """Keep every candidate. A heading can promote a result but cannot exclude one."""
    ranked = blend_ranks(candidates, cross_order, retrieval_weight=retrieval_weight)
    if (
        not ranked
        or not _OVERVIEW.search(query)
        or _COMPARISON.search(query)
        or _SPECIFIC.search(query)
    ):
        return ranked
    scores = []
    for cid, score in ranked:
        if _section(candidates[cid]) in _SUMMARY:
            score *= 1 + section_bonus
        scores.append((cid, score))
    scores.sort(key=lambda pair: (-pair[1], pair[0]))
    # Reserve a synopsis of the first result's paper, strictly within the
    # existing candidates. Do not move a different paper's abstract up.
    paper = candidates[scores[0][0]]["paper_id"]
    abstracts = [
        cid
        for cid, _ in scores
        if candidates[cid]["paper_id"] == paper and _section(candidates[cid]) in _ABSTRACT
    ]
    if abstracts:
        first = min(abstracts, key=lambda cid: (candidates[cid].get("chunk_index", 0), cid))
        position = next(i for i, (cid, _) in enumerate(scores) if cid == first)
        if position > 1:
            scores.pop(position)
            scores.insert(1, (first, (scores[0][1] + scores[1][1]) / 2))
    return scores


def cover_comparison(
    query: str, ranked: list[dict], paper_ids: Sequence[str], limit: int
) -> list[dict]:
    """For an explicit multi-paper comparison reserve each available paper's best hit."""
    requested = set(paper_ids)
    if not 1 < len(requested) <= limit or not _COMPARISON.search(query):
        return ranked[:limit]
    selected = set()
    for hit in ranked:
        if hit["paper_id"] in requested:
            selected.add(hit["chunk_id"])
            requested.remove(hit["paper_id"])
    for hit in ranked:
        if len(selected) >= limit:
            break
        selected.add(hit["chunk_id"])
    return [hit for hit in ranked if hit["chunk_id"] in selected]
