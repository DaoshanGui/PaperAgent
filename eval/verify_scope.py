"""Compare paper-scoped dense results to the full ranking restricted to that paper."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from eval.datasets import read_jsonl
from eval.verify_baseline import BASELINE, ROOT, load_questions
from retrieval.config import RetrievalConfig
from retrieval.dense_index import search_dense
from retrieval.hybrid_search import HybridSearcher
from retrieval.manifest import index_status


def compare_scopes(searcher, questions):
    """Test the filter, independent of any question's answer or evidence score."""
    config = searcher.config
    papers = sorted({c["paper_id"] for c in searcher.chunks.values()})
    checked = outside = 0
    differences = []
    for row in questions:
        ranking = search_dense(row["query"], len(searcher.chunks), config=config)
        if len(ranking) != len(searcher.chunks):
            raise ValueError("Full ranking did not cover the entire corpus")
        expected = defaultdict(list)
        for rank, (cid, _) in enumerate(ranking, 1):
            expected[searcher.chunks[cid]["paper_id"]].append((rank, cid))
        # The first question also tests all the papers unlikely to be in its global top 20.
        target = searcher.chunks[row["ground_truth_chunk_ids"][0]]["paper_id"]
        scopes = papers if row["id"] == "R-001" else [target]
        for pid in scopes:
            actual = searcher.search(
                row["query"], mode="dense", filters={"paper_ids": [pid]}
            )
            want = [cid for _, cid in expected[pid][: config.result_top_k]]
            checked += 1
            outside += expected[pid][0][0] > config.dense_top_k
            if [c["chunk_id"] for c in actual] != want:
                differences.append({"id": row["id"], "paper_id": pid})
    return {
        "questions": len(questions),
        "checked": checked,
        "outside_global_top_k": outside,
        "matched": checked - len(differences),
        "mismatches": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/models"))
    args = parser.parse_args()
    reference = json.loads(BASELINE.read_text())
    load_questions(reference)
    config = RetrievalConfig(cache_dir=args.cache_dir)
    health = index_status(config)
    if (
        not health["ready"]
        or any(
            health["manifest"].get(key) != value
            for key, value in reference["index_manifest"].items()
        )
        or any(
            getattr(config, key) != value
            for key, value in reference["retrieval_config"].items()
        )
    ):
        parser.error("Prepare the frozen example corpus and matching indexes first.")
    questions = read_jsonl(ROOT / "data" / reference["dataset"])
    result = compare_scopes(HybridSearcher(config), questions)
    print(json.dumps(result, ensure_ascii=False))
    return int(bool(result["mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
