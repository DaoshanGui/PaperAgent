"""Recompute evidence traces, coverage and top-ten fingerprints from frozen paper text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.checkpoints import fingerprint
from eval.datasets import read_jsonl
from eval.evidence import catalogue, source_metrics, trace_sources
from eval.holdout import ENTITY_SHA256, MANIFEST_SHA256, ROOT, load_questions, sha
from eval.metrics import recall_at_k
from eval.provider_sample import PUBLIC
from eval.verify_baseline import BASELINE, load_questions as load_r

SEAL = ROOT / "baselines/evidence_v1.json"


def public_data(suite, corpus):
    if suite == "R":
        load_r(json.loads(BASELINE.read_text()))
        questions = read_jsonl(ROOT / "data/R.jsonl")
        if sha(corpus / "chunks.jsonl") != PUBLIC["chunks.jsonl"]:
            raise ValueError("Only frozen public R passages may be audited")
    elif suite in {"holdout", "entity"}:
        questions = load_questions(corpus, entity=suite == "entity")
    else:
        raise ValueError("Unknown public suite")
    return questions, catalogue(read_jsonl(corpus / "chunks.jsonl"))


def check_ranking(questions, chunks, rows, *, require_trace=True):
    if [r["id"] for r in rows] != [q["id"] for q in questions]:
        raise ValueError("Missing, duplicate, or shuffled predictions")
    rankings = {}
    for q, row in zip(questions, rows, strict=True):
        ids = row["retrieved_chunk_ids"]
        if row["status"] != "ok" or row["ground_truth_chunk_ids"] != q["ground_truth_chunk_ids"]:
            raise ValueError("Mismatched prediction or invalid status")
        if len(set(ids)) != 10 or len(ids) != 10 or not all(cid in chunks for cid in ids):
            raise ValueError("Expected ten distinct real results")
        if require_trace or "sources" in row:
            if row.get("sources") != trace_sources(q, ids, chunks):
                raise ValueError(f"Invalid source trace for {row['id']}")
        rankings[q["id"]] = ids
    return fingerprint(rankings)


def verify(suite, corpus, predictions):
    seal = json.loads(SEAL.read_text())
    run = json.loads((predictions / "run_config.json").read_text())
    manifests = {"holdout": MANIFEST_SHA256, "entity": ENTITY_SHA256}
    if suite in manifests and run.get("manifest_sha256") != manifests[suite]:
        raise ValueError("Wrong holdout version")
    questions, chunks = public_data(suite, corpus)
    rows = read_jsonl(predictions / "per_sample.jsonl")
    summary = json.loads((predictions / "summary.json").read_text())
    modes = json.loads((ROOT / "entity_v1/rankings.json").read_text()) if suite == "entity" else seal[suite]
    if any(row["task"] != "retrieval" or row["mode"] not in modes for row in rows):
        raise ValueError("Unexpected prediction")
    for mode, expected in modes.items():
        selected = [row for row in rows if row["mode"] == mode]
        digest = check_ranking(questions, chunks, selected)
        sources = source_metrics(selected)
        if summary["sources_" + mode] != sources or summary["retrieval_" + mode] != recall_at_k(
            selected
        ):
            raise ValueError(f"Inconsistent summary for {mode}")
        counts = {
            metric: round(sources[metric] * len(selected))
            for metric in ("paper_all@5", "chunk_all@5", "quote_all@5")
        }
        if {"top10_sha256": digest, **counts} != expected:
            raise ValueError(f"Frozen evidence baseline changed for {mode}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("R", "holdout", "entity"))
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    size = verify(args.suite, args.corpus_dir, args.predictions)
    print(f"Verified {size} rankings, evidence traces and source metrics.")
