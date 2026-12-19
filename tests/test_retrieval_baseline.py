"""Small offline fixtures for the independent baseline verifier."""

import json

import pytest

from eval.checkpoints import fingerprint
from eval.run_evaluation import RETRIEVAL_MODES, summarize_predictions
from eval.verify_baseline import (
    BASELINE,
    check_inputs,
    check_predictions,
    load_questions,
)
from retrieval.config import RetrievalConfig
from retrieval.model_versions import MODEL_REVISIONS


def test_frozen_cpu_baseline_matches_the_versioned_questions_and_defaults():
    reference = json.loads(BASELINE.read_text())
    truth = load_questions(reference)
    assert len(truth) == 100
    assert list(reference["results"]) == list(RETRIEVAL_MODES)
    assert reference["index_manifest"]["model_revisions"] == MODEL_REVISIONS
    for key, value in reference["retrieval_config"].items():
        assert RetrievalConfig().to_dict()[key] == value
    for result in reference["results"].values():
        ranks = result["gold_ranks"]
        assert len(ranks) == len(truth)
        assert all(0 <= rank <= 10 for rank in ranks)
        for k in (1, 5, 10):
            assert sum(0 < r <= k for r in ranks) / len(truth) == result[f"hit@{k}"]


def test_different_model_revision_is_not_comparable():
    reference = json.loads(BASELINE.read_text())
    run = {
        "suite": "retrieval",
        "dataset_sha256": {"R": reference["dataset_sha256"]},
        "retrieval_config": reference["retrieval_config"],
        "index_manifest": {**reference["index_manifest"], "model_revisions": {}},
    }
    with pytest.raises(ValueError, match="model_revisions"):
        check_inputs(run, reference)


@pytest.mark.parametrize(
    "damage, error",
    [
        ("drop", "Missing"),
        ("duplicate", "Duplicate"),
        ("failure", "Invalid status"),
        ("target", "Invalid status or target"),
        ("rank", "target rank changed"),
        ("swap", "top 10 changed"),
        ("summary", "hit@5"),
    ],
)
def test_verification_checks_every_request_ranking_and_aggregate(damage, error):
    hits = list("abcdefghij")
    truth = {"R-001": ["a"]}
    rows = [
        {
            "task": "retrieval",
            "mode": "dense",
            "id": "R-001",
            "status": "ok",
            "ground_truth_chunk_ids": ["a"],
            "retrieved_chunk_ids": hits,
        }
    ]
    summary = summarize_predictions(rows)
    reference = {
        "results": {
            "dense": {
                "gold_ranks": [1],
                "top10_sha256": fingerprint({"R-001": hits}),
                "hit@1": 1,
                "hit@5": 1,
                "hit@10": 1,
            }
        }
    }
    check_predictions(rows, summary, reference, truth)

    if damage == "drop":
        rows.clear()
    elif damage == "duplicate":
        rows.append(rows[0])
    elif damage == "failure":
        rows[0]["status"] = "failed"
    elif damage == "target":
        rows[0]["ground_truth_chunk_ids"] = ["b"]
    elif damage == "rank":
        hits[0], hits[1] = hits[1], hits[0]
    elif damage == "swap":
        hits[3], hits[4] = hits[4], hits[3]
    else:
        summary["retrieval_dense"]["hit@5"] = 0
    with pytest.raises(ValueError, match=error):
        check_predictions(rows, summary, reference, truth)
