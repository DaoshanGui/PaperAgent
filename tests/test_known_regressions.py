"""Reproducible open defects. Remove the corresponding strict marker with each fix."""

import pytest

from pipeline.citations import CITATION_PATTERN
from pipeline.memory import ResearchMemory
from pipeline.profile import parse_profile_turn
from tests.test_memory_schema import generated, update
from web.presentation import session_metrics


class KnownDefect(AssertionError):
    """Limit expected failures to the observed symptom, never to fixture errors."""


def pending(reason):
    return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=reason)


@pending("Memory loses audited citations with spaces around the slash")
def test_audited_spaced_citation_reaches_memory():
    claim = "The result holds only under condition X [p1 / c1]"
    assert CITATION_PATTERN.findall(claim) == [("p1", "c1")]
    result = update(ResearchMemory("on"), generated(claim))
    if not result["facts"]:
        raise KnownDefect("Audited fact was dropped")
    assert result["facts"][0]["source_chunk_ids"] == ["c1"]


@pending("An unsupported memory schema blocks session metrics")
def test_session_usage_remains_readable_when_memory_is_unknown():
    state = {"research_memory": {"schema_version": 99}, "total_input_tokens": 12}
    try:
        metrics = session_metrics(state, [])
    except ValueError as exc:
        if str(exc) == "unsupported memory schema_version":
            raise KnownDefect(str(exc)) from exc
        raise
    assert metrics["usage"]["input_tokens"] == 12


@pending("A mixed profile update consumes the following paper request")
def test_research_question_does_not_swallow_a_follow_up_request():
    turn = parse_profile_turn("我的研究问题是如何降低幻觉？有哪些相关论文？")
    if not turn.remaining and any(
        "相关论文" in change.value for change in turn.changes
    ):
        raise KnownDefect("The paper request was persisted as profile content")
    assert "有哪些相关论文" in turn.remaining
    assert all("相关论文" not in change.value for change in turn.changes)
