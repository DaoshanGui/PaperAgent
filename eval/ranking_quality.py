"""Paired ranking comparison on the frozen R or H corpus. Never contacts a provider."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.checkpoints import fingerprint
from eval.datasets import read_jsonl
from eval.holdout import ROOT, sha
from eval.judge_evidence import identity, inputs, replay
from eval.run_evaluation import (
    require_index,
    retrieve_questions,
    summarize_predictions,
    write_results,
)
from eval.verify_evidence import check_ranking, public_data, verify
from eval.verify_baseline import BASELINE, load_questions as load_r
from retrieval.config import RetrievalConfig
from retrieval.evidence_ranking import EVIDENCE_MODE, STANDARD_MODE
from retrieval.hybrid_search import HybridSearcher


def policy_digest():
    files = ("hybrid_search.py", "rerank.py", "evidence_ranking.py", "fuse.py", "query.py")
    return fingerprint({name: sha(ROOT.parent / "retrieval" / name) for name in files})


def compare_controls(before, after):
    """Allow relocating identical corpora. Reject drift in models, chunks or search budgets."""
    for key in ("corpus_fingerprint", "index_version", "chunk_count", "model_revisions"):
        if before["index_manifest"][key] != after["index_manifest"][key]:
            raise ValueError(f"Index differs at {key}")

    def settings(run):
        return {
            key: value
            for key, value in run["retrieval_config"].items()
            if key not in ("corpus_dir", "source_dir", "cache_dir")
        }

    if settings(before) != settings(after):
        raise ValueError("Different retrieval settings")


def changes(before, after):
    if not before or list(before) != list(after):
        raise ValueError("Missing or misaligned pairs")
    return {
        "requested": len(before),
        "before": sum(before.values()),
        "after": sum(after.values()),
        "gained": [qid for qid, hit in after.items() if hit and not before[qid]],
        "lost": [qid for qid, hit in before.items() if hit and not after[qid]],
    }


def events(rows):
    tests = {}
    for k in (1, 5, 10):
        tests[f"hit@{k}"] = {
            r["id"]: bool(set(r["ground_truth_chunk_ids"]) & set(r["retrieved_chunk_ids"][:k]))
            for r in rows
        }
        tests[f"chunk_all@{k}"] = {
            r["id"]: set(r["ground_truth_chunk_ids"]).issubset(r["retrieved_chunk_ids"][:k])
            for r in rows
        }
        for kind in ("paper", "quote"):
            tests[f"{kind}_all@{k}"] = {
                r["id"]: all(
                    part[kind + "_rank"] is not None and 1 <= part[kind + "_rank"] <= k
                    for part in r["sources"]
                )
                for r in rows
            }
    return tests


def semantic_pairs(suite, corpus, folders):
    flags, valid, summaries = [], [], []
    for mode, predictions, receipts in folders:
        cases = inputs(suite, corpus, predictions, mode)
        rows, result = replay(cases, receipts, identity(cases, suite, mode))
        valid.append({r["id"] for r in rows if r["status"] == "ok"})
        flags.append(
            {
                r["id"]: r["status"] == "ok"
                and all(item["verdict"] == "supported" for item in r["items"])
                for r in rows
            }
        )
        summaries.append(result)
    shared = valid[0] & valid[1]
    return {
        "all_requested": changes(*flags),
        "before": summaries[0],
        "after": summaries[1],
        "jointly_valid": changes(*[{q: ok for q, ok in f.items() if q in shared} for f in flags])
        if shared
        else None,
    }


def read_run(folder):
    return json.loads((folder / "run_config.json").read_text())


def development_digest(development, policy):
    if not development:
        raise ValueError("Score the selected policy on R before opening H")
    prior = read_run(development)
    expected = json.loads(BASELINE.read_text())
    truth = load_r(expected)
    rows = read_jsonl(development / "per_sample.jsonl")
    ids = [r["id"] for r in rows]
    if (
        prior["suite"] != "R"
        or prior["policy_sha256"] != policy
        or prior["dataset_sha256"] != fingerprint(read_jsonl(ROOT / "data/R.jsonl"))
        or ids != list(truth)
        or any(
            r["status"] != "ok"
            or r["mode"] != EVIDENCE_MODE
            or r["ground_truth_chunk_ids"] != truth[r["id"]]
            or len(r["retrieved_chunk_ids"]) != 10
            or len(set(r["retrieved_chunk_ids"])) != 10
            for r in rows
        )
        or prior["top10_sha256"] != fingerprint({r["id"]: r["retrieved_chunk_ids"] for r in rows})
    ):
        raise ValueError("Development and holdout must use the same verified policy")
    return sha(development / "run_config.json")


def compare(suite, corpus, baseline, candidate, judges=None, development=None):
    verify(suite, corpus, baseline)
    questions, chunks = public_data(suite, corpus)
    old = [r for r in read_jsonl(baseline / "per_sample.jsonl") if r["mode"] == STANDARD_MODE]
    new = read_jsonl(candidate / "per_sample.jsonl")
    run = read_run(candidate)
    if suite == "holdout" and run["development_sha256"] != development_digest(
        development, policy_digest()
    ):
        raise ValueError("Holdout is bound to another development run")
    compare_controls(read_run(baseline), run)
    if (
        run["policy_sha256"] != policy_digest()
        or run["dataset_sha256"] != fingerprint(questions)
        or run["suite"] != suite
        or any(r["mode"] != EVIDENCE_MODE or r["task"] != "retrieval" for r in new)
    ):
        raise ValueError("Candidate policy, dataset or ranking mismatch")
    digest = check_ranking(questions, chunks, new)
    if (
        json.loads((candidate / "summary.json").read_text()) != summarize_predictions(new)
        or digest != run["top10_sha256"]
    ):
        raise ValueError("Candidate rankings or summary changed")
    a, b = events(old), events(new)
    result = {name: changes(a[name], b[name]) for name in a}
    if judges:
        result["semantic"] = semantic_pairs(
            suite,
            corpus,
            [(STANDARD_MODE, baseline, judges[0]), (EVIDENCE_MODE, candidate, judges[1])],
        )
    return result


def score(suite, cfg, baseline, destination, development):
    if destination.exists():
        raise FileExistsError("Refusing to overwrite a previous attempt")
    digest = policy_digest()
    if suite == "holdout":
        prior = development_digest(development, digest)
    verify(suite, cfg.corpus_dir, baseline)
    require_index(cfg)
    questions, chunks = public_data(suite, cfg.corpus_dir)
    run = {
        "suite": suite,
        "policy_sha256": digest,
        "retrieval_config": cfg.to_dict(),
        "index_manifest": json.loads(cfg.manifest_path.read_text()),
        "dataset_sha256": fingerprint(questions),
    }
    compare_controls(read_run(baseline), run)
    if suite == "holdout":
        run["development_sha256"] = prior
    destination.mkdir(parents=True, exist_ok=False)
    rows = retrieve_questions(questions, HybridSearcher(cfg), modes=(EVIDENCE_MODE,))
    run["top10_sha256"] = fingerprint({r["id"]: r["retrieved_chunk_ids"] for r in rows})
    write_results(destination, rows, summarize_predictions(rows), run)
    check_ranking(questions, chunks, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "verify"))
    parser.add_argument("--suite", choices=("R", "holdout"), required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--judges", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.action == "score":
        if args.judges:
            parser.error("Use verify to compare existing judgment receipts")
        config = RetrievalConfig(corpus_dir=args.corpus_dir, cache_dir=args.cache_dir)
        score(args.suite, config, args.baseline, args.candidate, args.development)
    result = compare(
        args.suite, args.corpus_dir, args.baseline, args.candidate, args.judges, args.development
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
