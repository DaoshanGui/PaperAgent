"""Replay the opt-in ranker against a completed public E run, without model requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval import replay_agent
from eval.compare_release import metrics, validate_replay
from eval.datasets import read_jsonl
from eval.holdout import sha
from eval.ranking_quality import changes, policy_digest
from eval.run_evaluation import require_index
from pipeline.orchestrator import ResearchPipeline
from retrieval.config import RetrievalConfig
from retrieval.evidence_ranking import EVIDENCE_MODE
from retrieval.hybrid_search import HybridSearcher


def replay(config, recordings, baseline, output):
    manifest, cases = replay_agent.load_cases(recordings)
    controls = json.loads((baseline / "manifest.json").read_text())["controls"]
    expected = {key: manifest[key] for key in ("model", "temperature", "thinking", "max_tokens")}
    settings = config.to_dict()
    for name in ("source_dir", "corpus_dir", "cache_dir"):
        settings[name] = str(getattr(config, name))
    expected.update(online_enabled=False, retrieval=settings)
    files = (
        config.chunks_path,
        config.dense_ids_path,
        config.dense_index_path,
        config.sparse_index_path,
        config.papers_meta_path,
    )
    if (
        controls["protocol"] != "public-E-one-search-v1"
        or controls["config"] != expected
        or controls["inputs"] != replay_agent.digest(cases)
        or controls["driver"] != sha(Path(replay_agent.__file__))
        or controls["corpus"] != {file.name: sha(file) for file in files}
    ):
        raise ValueError("Changed replay inputs or settings")
    before = read_jsonl(baseline / "per_sample.jsonl")
    validate_replay(before, cases)
    require_index(config)
    searcher = HybridSearcher(config)
    agent = ResearchPipeline.with_native_provider(
        {**expected, "ranking": EVIDENCE_MODE}, searcher=searcher
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "reference_controls": controls,
                "ranking": EVIDENCE_MODE,
                "policy_sha256": policy_digest(),
                "reference_sha256": sha(baseline / "per_sample.jsonl"),
            },
            indent=2,
        )
    )
    searcher.search("agent evaluation", mode=EVIDENCE_MODE)
    with (output / "per_sample.jsonl").open("x") as file:
        for case in cases:
            row = replay_agent.run_case(agent, *case)
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
    after = read_jsonl(output / "per_sample.jsonl")
    validate_replay(after, cases)
    questions = [q for q, _, _ in cases]
    result = {"before": metrics(before, questions), "after": metrics(after, questions)}
    for name, condition in (
        ("any", lambda gold, hits: bool(gold & hits)),
        ("all", lambda gold, hits: gold <= hits),
    ):
        arms = [
            {
                q["id"]: condition(set(q["ground_truth_chunk_ids"]), set(r["returned"]))
                for q, r in zip(questions, rows, strict=True)
                if q["ground_truth_chunk_ids"]
            }
            for rows in (before, after)
        ]
        result[name] = changes(*arms)
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus-dir", "cache-dir", "recordings", "baseline", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    config = RetrievalConfig(corpus_dir=args.corpus_dir, cache_dir=args.cache_dir)
    print(json.dumps(replay(config, args.recordings, args.baseline, args.output_dir), indent=2))
