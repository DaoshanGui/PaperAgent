"""Offline guardrails for comparison protocols. No hosted provider is contacted."""

import json

import httpx
import pytest

from eval.compare_release import compare_replay, metrics, provider_rows, validate_replay
from eval.compression_regression import VerbatimCompressor, exercise
from eval.datasets import read_jsonl
from eval.long_memory_data import DEFAULT_DATA
from eval.provider_sample import RequestLimit, public_cases
from eval.replay_agent import RecordedTransport, digest


def fixture():
    stages = [
        {"stage": "NLU", "status": "ok", "output": {"standalone_query": "question"}},
        {
            "stage": "Generate",
            "status": "ok",
            "output": {"source": "model", "answer": "Supported [p/c]", "citations": ["c"]},
        },
    ]
    question = {"id": "E", "expected_action": "answer", "ground_truth_chunk_ids": ["c"]}
    record = {"action": "answer", "trace": {"stages": stages}}
    return question, record, {"c": digest(["p", "text"])}


def receipt():
    return {
        "id": "E",
        "action": "answer",
        "calls": ["Guardrails", "NLU", "Evidence", "Evidence", "Generate", "Grounding"],
        "status": "ok",
        "call_errors": 0,
        "condition": "matched",
        "returned": ["c"],
        "citations": ["c"],
        "estimated_input_tokens": 10,
        "latency_ms": 12.1,
    }


@pytest.mark.parametrize(
    "paper,text,matched", [("p", "text", True), ("other", "text", False), ("p", "changed", False)]
)
def test_replay_requires_match_on_paper_chunk_and_text(paper, text, matched):
    question, record, hashes = fixture()
    transport = RecordedTransport(record, hashes)
    (request,) = transport("Collect evidence", [])
    assert request.tool_calls[0]["input"] == {"query": "question"}
    decision = transport.decision([{"chunk_id": "c", "paper_id": paper, "text": text}])
    assert (decision["action"] == "answer") == matched
    assert decision["evidence_ids"] == (["c"] if matched else [])
    if not matched:
        with pytest.raises(ValueError, match="Unrecorded"):
            list(transport("Execute only the Generate contract", []))
        row = {**receipt(), "condition": transport.condition, "action": "refuse", "citations": []}
        assert metrics([row], [question])["comparable_actions"] == 0


@pytest.mark.parametrize("damage", ["missing", "duplicate", "error", "citation", "path", "latency"])
def test_replay_rejects_damaged_receipts(damage):
    rows = [receipt()]
    validate_replay(rows, [fixture()])
    if damage == "missing":
        rows.clear()
    elif damage == "duplicate":
        rows.append(receipt())
    elif damage == "error":
        rows[0]["call_errors"] = 1
    elif damage == "citation":
        rows[0]["returned"] = []
    elif damage == "path":
        rows[0]["calls"].pop()
    else:
        rows[0]["latency_ms"] = float("nan")
    with pytest.raises(ValueError):
        validate_replay(rows, [fixture()])


def test_different_conditions_block_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr("eval.compare_release.load_cases", lambda p: ({}, [fixture()]))
    paths = [tmp_path / "before", tmp_path / "after"]
    for i, path in enumerate(paths):
        path.mkdir()
        (path / "manifest.json").write_text(json.dumps({"controls": {"temperature": i}}))
    with pytest.raises(ValueError, match="controls"):
        compare_replay(paths, tmp_path)


def test_http_cap_is_enforced_before_transmission(tmp_path):
    calls = []

    def echo(request):
        calls.append(request.url)
        return httpx.Response(200, json={})

    limit = RequestLimit(tmp_path, 2)
    limit.case = "E"
    with httpx.Client(
        transport=httpx.MockTransport(echo), event_hooks={"request": [limit.reserve]}
    ) as http:
        with pytest.raises(RuntimeError, match="budget"):
            for _ in range(3):
                http.post("https://api.deepseek.com/chat/completions")
    assert len(calls) == len(list(tmp_path.glob("request-*.json"))) == 2
    with pytest.raises(ValueError, match="budget"):
        provider_rows(tmp_path, 1)


def test_no_private_corpus_or_other_endpoint(tmp_path):
    (tmp_path / "chunks.jsonl").write_text("local paper")
    with pytest.raises(ValueError, match="public"):
        public_cases(tmp_path)
    limit = RequestLimit(tmp_path, 2)
    with pytest.raises(RuntimeError, match="endpoint"):
        limit.reserve(httpx.Request("POST", "https://example.invalid/chat/completions"))
    assert limit.used == 0


def test_compression_audit_catches_changed_qualifiers():
    client = VerbatimCompressor()
    inputs = [{"id": "m0", "text": "《Paper》：Under 5 ms", "source_paper_ids": ["p"]}]
    proposal = {"summaries": [{"text": "Over 5 ms", "input_ids": ["m0"]}]}
    prompt = (
        "\nOriginal inputs: "
        + json.dumps(inputs)
        + "\nProposed replacement: "
        + json.dumps(proposal)
    )
    verdict = json.loads(client.complete("MemoryCompressAudit", prompt))
    assert not verdict["summaries"][0]["supported"]
    assert not verdict["inputs"][0]["preserved"]


def test_offline_probe_checks_projection_and_reopening():
    dialogue = read_jsonl(DEFAULT_DATA)[:16]
    off = exercise(dialogue, "off")
    rules = exercise(dialogue, "rules")
    compressed = exercise(dialogue, "semantic")
    assert off["visible"] == 0
    assert rules["visible"] == compressed["visible"] == 3
    assert compressed["recompressed"] > 0 and not compressed["failures"]
    assert compressed["final_estimated_tokens"] < rules["final_estimated_tokens"]
