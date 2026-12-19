"""Verify the frozen CPU retrieval baseline from individual predictions, without a provider."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eval.checkpoints import fingerprint
from eval.datasets import read_jsonl

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baselines" / "retrieval_2d1b5dd.json"


def load_questions(reference):
    path = ROOT / "data" / reference["dataset"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["dataset_sha256"]:
        raise ValueError("R dataset changed since the baseline")
    questions = read_jsonl(path)
    truth = {r["id"]: r["ground_truth_chunk_ids"] for r in questions}
    if len(questions) != len(truth) or len(truth) != reference["queries"]:
        raise ValueError("Unexpected or duplicate question IDs")
    if any(len(ids) != 1 for ids in truth.values()):
        raise ValueError("This baseline requires exactly one target chunk per question")
    return truth


def check_inputs(run, reference):
    if (
        run["suite"] != "retrieval"
        or run["dataset_sha256"]["R"] != reference["dataset_sha256"]
    ):
        raise ValueError("Run did not use the frozen R dataset and retrieval suite")
    for section in ("index_manifest", "retrieval_config"):
        for key, expected in reference[section].items():
            if run[section].get(key) != expected:
                raise ValueError(f"Baseline mismatch in {section}.{key}")


def check_predictions(rows, summary, reference, truth):
    rankings = {mode: {} for mode in reference["results"]}
    for row in rows:
        mode, question = row["mode"], row["id"]
        if row["task"] != "retrieval" or mode not in rankings or question not in truth:
            raise ValueError(f"Unexpected prediction {mode}/{question}")
        if question in rankings[mode]:
            raise ValueError(f"Duplicate prediction {mode}/{question}")
        if row["status"] != "ok" or row["ground_truth_chunk_ids"] != truth[question]:
            raise ValueError(f"Invalid status or target {mode}/{question}")
        hits = row["retrieved_chunk_ids"]
        if len(hits) != 10 or len(set(hits)) != 10:
            raise ValueError(f"Expected 10 distinct results for {mode}/{question}")
        rankings[mode][question] = hits

    for mode, items in rankings.items():
        if missing := truth.keys() - items.keys():
            raise ValueError(f"Missing {mode} predictions for {sorted(missing)}")
        expected = reference["results"][mode]
        ranks = {}
        for question in sorted(truth):
            hits = items[question]
            target = truth[question][0]
            ranks[question] = hits.index(target) + 1 if target in hits else 0
        changed = [
            q
            for q, old in zip(ranks, expected["gold_ranks"], strict=True)
            if ranks[q] != old
        ]
        if changed:
            raise ValueError(
                f"{mode} target rank changed for {len(changed)} questions: {changed}"
            )
        if fingerprint(items) != expected["top10_sha256"]:
            raise ValueError(f"{mode} top 10 changed outside the target ranks")
        result = summary[f"retrieval_{mode}"]
        if result["requested"] != len(truth) or result["evaluated"] != len(truth):
            raise ValueError(f"{mode} summary coverage does not match predictions")
        for k in (1, 5, 10):
            key = f"hit@{k}"
            actual = sum(0 < rank <= k for rank in ranks.values()) / len(ranks)
            if actual != expected[key] or actual != result[key]:
                raise ValueError(f"{mode} {key} does not match predictions")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        reference = json.loads(BASELINE.read_text())
        truth = load_questions(reference)
        run = json.loads((args.output_dir / "run_config.json").read_text())
        check_inputs(run, reference)
        summary = json.loads((args.output_dir / "summary.json").read_text())
        rows = read_jsonl(args.output_dir / "per_sample.jsonl")
        check_predictions(rows, summary, reference, truth)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Baseline verification failed: {exc}\n")
    print(
        f"Verified {len(rows)} top-10 rankings and Hit@1/5/10 against {reference['source_commit']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
