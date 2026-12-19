"""Typed boundary and legacy interface must describe the same turn."""

import pytest

from agent import AgentState
from domain.errors import InvalidData, PaperAgentError
from domain.models import EvidenceChunk, ExecutionStatus, SourceSpan, UserRequest
from pipeline.orchestrator import ResearchPipeline
from pipeline.stages import StageParseError
from tests.support import EVIDENCE, FakeSearcher, standard_client


def test_distinguish_failed_model_call_from_normal_action():
    pipeline = ResearchPipeline(
        strategy="legacy", client=standard_client(Generate=RuntimeError("offline")), searcher=FakeSearcher()
    )
    turn = pipeline.execute(UserRequest.from_mapping({"question": "Explain"}), AgentState())
    assert turn.status is ExecutionStatus.DEGRADED and turn.action == "refuse"
    assert turn.evidence == (EvidenceChunk.from_mapping(EVIDENCE),)
    assert isinstance(StageParseError(), (ValueError,)) and isinstance(
        StageParseError(), PaperAgentError
    )


def test_request_does_not_upgrade_access_and_legacy_evidence_has_no_location():
    with pytest.raises(InvalidData):
        UserRequest.from_mapping({"question": "test", "online_enabled": "false"})
    with pytest.raises(InvalidData):
        ResearchPipeline().execute(UserRequest("test", True), AgentState())
    assert not EvidenceChunk.from_mapping(EVIDENCE).source_spans
    with pytest.raises(InvalidData):
        SourceSpan(1, 4, 4)
