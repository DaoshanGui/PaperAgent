"""Offline checks of the reflection experiment using the real orchestration and scoring."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from eval import reflection, run_rebuild
from eval.datasets import read_jsonl
from eval.run_evaluation import summarize_predictions
from retrieval.config import RetrievalConfig
from tests.support import EVIDENCE, FakeSearcher, standard_client

DATA = Path(__file__).resolve().parents[1] / "eval" / "data"
PROBES = [
    row
    for row in read_jsonl(DATA / "M.jsonl")
    if row["requires_second_retrieval"]
    or row["refusal_reason"] == "insufficient_evidence"
]
CLARIFY = json.dumps(
    {
        "action": "clarify",
        "sufficient": False,
        "reason": "test clarification",
        "missing_information": "more detail",
        "rewritten_query": "",
    }
)
RETRY = json.dumps(
    {
        "action": "retrieve_again",
        "sufficient": False,
        "reason": "test retry",
        "missing_information": "support",
        "rewritten_query": "look for additional evidence",
    }
)


def run_probe(tmp_path, monkeypatch, row, mode, searcher, client):
    monkeypatch.setattr(run_rebuild, "CachedClient", lambda _: client)
    unit = (f"reflect-{mode}-{row['id']}", "reflect", [row], mode)
    return run_rebuild.execute_unit(
        unit, tmp_path, RetrievalConfig(corpus_dir=tmp_path), searcher, {}, "fixture"
    )[0]


@pytest.mark.parametrize("mode", ["off", "no_retry", "on"])
def test_frozen_reflection_paths(tmp_path, monkeypatch, mode):
    # Intentionally bad answers. This tests plumbing, not model quality.
    assert len(PROBES) == 30
    predictions = []
    calls = []
    for row in PROBES:
        gold = [
            {**EVIDENCE, "chunk_id": cid, "paper_id": cid.split(":")[0]}
            for cid in row["ground_truth_chunk_ids"]
        ]
        searcher = FakeSearcher([[*gold, EVIDENCE]])
        client = standard_client(
            Reflect=[RETRY, CLARIFY] if mode == "on" else [CLARIFY]
        )
        prediction = run_probe(tmp_path, monkeypatch, row, mode, searcher, client)
        calls.append(searcher.calls)
        predictions.append(prediction)

    assert Counter(calls) == {2 if mode == "on" else 1: 30}
    for row, pred in zip(PROBES, predictions, strict=True):
        assert pred["status"] == pred["trace_status"] == "ok"
        assert pred["evidence_strategy"] == "EvidenceRefiner"
        assert pred["expected_action"] == row["expected_action"]
        assert pred["predicted_action"] == ("answer" if mode == "off" else "clarify")
        stages = pred["trace"]["stages"]
        attempts = [s for s in stages if s["stage"] == "Retrieve"]
        assert len(attempts) == pred["retrieval_attempts"] == (2 if mode == "on" else 1)
        assert attempts[0]["meta"]["candidate_ids"] == ["c1"]
        if mode == "on":
            assert attempts[1]["meta"]["candidate_ids"] == [
                *row["ground_truth_chunk_ids"],
                "c1",
            ]
        sources = [s["output"]["source"] for s in stages if s["stage"] == "Reflect"]
        assert sources == (["ablation"] if mode == "off" else ["model"] * len(attempts))

    scores = summarize_predictions(predictions)[f"reflect_{mode}"]
    assert scores["evaluated"] == 30
    assert scores["accuracy"] == (24 / 30 if mode == "off" else 0)
    assert scores["pipeline_success_all_requested"] == 0
    baseline = json.loads(
        (DATA.parent / "baselines" / "reflection_controls.json").read_text()
    )
    assert (
        hashlib.sha256((DATA / "M.jsonl").read_bytes()).hexdigest()
        == baseline["dataset_sha256"]
    )
    receipt = {
        "actions": scores["valid_actions"],
        "trace_statuses": dict(Counter(p["trace_status"] for p in predictions)),
        **{
            k: scores[k]
            for k in (
                "requested",
                "evaluated",
                "retrieval_attempts",
                "first_pass_removed",
                "retried",
                "correct",
                "pipeline_success_all_requested",
            )
        },
    }
    assert receipt == baseline["offline_control"][mode]


def test_runtime_type_error_is_not_a_business_decision(tmp_path, monkeypatch):
    def incompatible_run(self, user_message, history, memory):
        raise AssertionError("the broken signature should fail at binding")

    monkeypatch.setattr(reflection.ComponentNLU, "run", incompatible_run)
    pred = run_probe(
        tmp_path, monkeypatch, PROBES[0], "on", FakeSearcher(), standard_client()
    )
    assert pred["status"] == "failed"
    assert pred["trace_status"] == "degraded"
    assert "request_scope" in pred["error"]
    assert pred["predicted_action"] == "clarify"
    assert pred["retrieval_attempts"] == 0
    assert pred["evidence_strategy"] == "none"
    scores = summarize_predictions([pred])["reflect_on"]
    assert scores["failed"] == 1 and scores["evaluated"] == 0
    assert scores["accuracy"] is None and scores["accuracy_all_requested"] == 0


def test_fallback_refusal_is_distinct_from_valid_refusal(tmp_path, monkeypatch):
    refusal = next(row for row in PROBES if row["should_refuse"])
    bad = run_probe(
        tmp_path / "bad",
        monkeypatch,
        refusal,
        "no_retry",
        FakeSearcher(),
        standard_client(Reflect=["not JSON", "still invalid"]),
    )
    good = run_probe(
        tmp_path / "good",
        monkeypatch,
        refusal,
        "no_retry",
        FakeSearcher([[]]),
        standard_client(),
    )
    assert bad["status"] == "degraded" and "Reflect" in bad["error"]
    assert good["status"] == "ok" and good["retrieval_attempts"] == 1
    assert bad["predicted_action"] == good["predicted_action"] == "refuse"
    scores = summarize_predictions([bad, good])["reflect_no_retry"]
    assert scores["evaluated"] == scores["degraded"] == 1
    assert scores["accuracy"] == 1 and scores["accuracy_all_requested"] == 0.5


def test_old_broken_result_cannot_be_rescored_as_correct():
    row = {
        "id": "old",
        "task": "reflect",
        "mode": "off",
        "status": "ok",
        "trace_status": "degraded",
        "retrieval_attempts": 0,
        "predicted_action": "clarify",
        "expected_refuse": False,
        "predicted_refuse": False,
    }
    scores = summarize_predictions([row])["reflect_off"]
    assert scores["accuracy"] is None and scores["evaluated"] == 0
    assert scores["accuracy_all_requested"] == 0
    assert row["status"] == "ok"


def test_no_reflection_signature_drift_fails_even_on_expected_refusal(
    tmp_path, monkeypatch
):
    def incompatible_run(self, query, evidence, attempt, max_second_retrievals):
        raise AssertionError("unreachable")

    monkeypatch.setattr(reflection.NoReflection, "run", incompatible_run)
    refusal = next(row for row in PROBES if row["should_refuse"])
    pred = run_probe(
        tmp_path, monkeypatch, refusal, "off", FakeSearcher(), standard_client()
    )
    assert pred["status"] == "failed"
    assert pred["retrieval_attempts"] == 1
    assert "context" in pred["error"]
    assert not pred["answer_or_refusal_ok"]


def test_empty_successful_path_is_a_failed_probe(tmp_path, monkeypatch):
    from pipeline.orchestrator import ResearchPipeline

    run = ResearchPipeline.run

    def missing_trace(self, message, state):
        result = run(self, message, state)
        result.trace.stages = [s for s in result.trace.stages if s.stage != "Rerank"]
        return result

    monkeypatch.setattr(ResearchPipeline, "run", missing_trace)
    pred = run_probe(
        tmp_path, monkeypatch, PROBES[0], "off", FakeSearcher(), standard_client()
    )
    assert pred["status"] == "failed" and "Rerank" in pred["error"]


def test_both_runners_use_same_controlled_modes(tmp_path, monkeypatch):
    from eval.datasets import write_jsonl
    from eval.run_evaluation import run_reflect_ablation

    write_jsonl(tmp_path / "M.jsonl", [PROBES[0]])
    searcher = FakeSearcher()
    client = standard_client(Reflect=[CLARIFY, RETRY, CLARIFY])
    predictions = run_reflect_ablation(
        {},
        RetrievalConfig(corpus_dir=tmp_path),
        client,
        tmp_path,
        searcher=searcher,
    )
    assert [(p["mode"], p["status"], p["retrieval_attempts"]) for p in predictions] == [
        ("off", "ok", 1),
        ("no_retry", "ok", 1),
        ("on", "ok", 2),
    ]
    assert searcher.calls == 4


def test_retry_is_optional_when_the_first_attempt_succeeds(tmp_path, monkeypatch):
    row = {
        **PROBES[0],
        "requires_second_retrieval": False,
        "ground_truth_chunk_ids": ["c1"],
    }
    pred = run_probe(
        tmp_path, monkeypatch, row, "on", FakeSearcher(), standard_client()
    )
    scores = summarize_predictions([pred])["reflect_on"]
    assert scores["retried"] == 0 and scores["retrieval_attempts"] == 1
    assert scores["accuracy"] == scores["pipeline_success_all_requested"] == 1


def test_failed_dialogue_preserves_denominator_without_fabricating_history(tmp_path):
    from eval.run_evaluation import run_dialogue

    rows = read_jsonl(DATA / "M.jsonl")[:2]
    e_by_source = {r["id"]: {"id": f"E-{r['id']}"} for r in rows}
    client = standard_client(Reflect=["bad", "bad"])
    predictions = run_dialogue(
        rows,
        "compressed",
        client,
        FakeSearcher(),
        RetrievalConfig(corpus_dir=tmp_path),
        e_by_source,
        strategy="legacy",
    )
    for task in ("memory", "e2e"):
        assert [p["status"] for p in predictions if p["task"] == task] == [
            "degraded",
            "skipped",
        ]
    scores = summarize_predictions(predictions)["pipeline"]
    assert scores["requested"] == 2 and scores["evaluated"] == 0
    assert scores["success_rate_all_requested"] == 0


def test_resumable_cli_fails_loudly_on_broken_control(tmp_path, monkeypatch):
    monkeypatch.setattr(run_rebuild, "load_local_env", lambda: None)
    monkeypatch.setattr(run_rebuild, "require_index", lambda _: None)
    monkeypatch.setattr(run_rebuild, "validate_datasets", lambda *_: {})
    monkeypatch.setattr(run_rebuild, "CachedClient", lambda _: standard_client())
    monkeypatch.setattr(run_rebuild, "CachedSearcher", lambda _: FakeSearcher())
    monkeypatch.setattr(reflection.ComponentNLU, "run", lambda self: None)
    args = ["--suite", "reflect", "--workers", "1", "--output-dir", str(tmp_path)]
    assert run_rebuild.main(args) == 1
    predictions = read_jsonl(tmp_path / "per_sample.jsonl")
    assert Counter(p["mode"] for p in predictions) == {
        "off": 30,
        "no_retry": 30,
        "on": 30,
    }
    assert all(p["status"] == "failed" for p in predictions)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["prediction_statuses"]["failed"] == 90
    assert run_rebuild.main(args) == 1  # persisted failures cannot silently turn green


def test_saved_trace_must_still_prove_the_requested_path(tmp_path, monkeypatch):
    pred = run_probe(
        tmp_path, monkeypatch, PROBES[0], "off", FakeSearcher(), standard_client()
    )
    assert pred["status"] == "ok"
    pred["trace"]["stages"] = [
        s for s in pred["trace"]["stages"] if s["stage"] != "Reflect"
    ]
    scores = summarize_predictions([pred])["reflect_off"]
    assert scores["failed"] == 1 and scores["accuracy"] is None


def test_blind_text_audit_cannot_reward_clarifications_or_audit_broken_inputs(
    tmp_path, monkeypatch
):
    from eval.audit_refusals import summarize, validate_inputs

    judgments = [
        {
            "mode": mode,
            "expected_action": row["expected_action"],
            "pipeline_action": "clarify",
            "text_action": "clarify",
        }
        for mode in reflection.MODES
        for row in PROBES
    ]
    scores = summarize(judgments)
    assert (
        scores["off"]["text_action_accuracy"]
        == scores["on"]["answerable_answer_rate"]
        == 0
    )
    preds = [
        run_probe(
            tmp_path, monkeypatch, PROBES[0], mode, FakeSearcher(), standard_client()
        )
        for mode in reflection.MODES
    ]
    validate_inputs(preds, PROBES[:1])
    with pytest.raises(ValueError, match="every reflection probe"):
        validate_inputs(preds, PROBES)
    preds[0]["status"] = "failed"
    with pytest.raises(ValueError, match="Unverified reflection result"):
        validate_inputs(preds, PROBES[:1])
