"""Candidate limits apply to eligible passages in each independent ranking."""

import json

import pytest

from corpus.indexing import build_indexes
from eval.verify_scope import compare_scopes
from retrieval.config import RetrievalConfig
from retrieval.dense_index import search_dense
from retrieval.hybrid_search import HybridSearcher
from retrieval.sparse_index import search_sparse


@pytest.fixture
def searcher(tmp_path, offline_indexes):
    # The first 21 passages share a term. The other 30 keep its BM25 IDF positive.
    records = []
    for i in range(51):
        words = "needle " * (22 - i) if i < 21 else "unrelated "
        records.append(
            {
                "paper_id": f"p{i}",
                "title": f"Paper {i}",
                "text": f"Methods\nrank{i} {words}"
                + "supporting experimental details " * 2,
            }
        )
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(map(json.dumps, records)))
    config = RetrievalConfig(corpus_dir=tmp_path / "index")
    build_indexes(config, source=source)
    return HybridSearcher(config)


def test_paper_scope_includes_the_best_eligible_hit(searcher):
    config = searcher.config
    global_hits = search_dense("paper", 21, config=config)
    assert searcher.chunks[global_hits[20][0]]["paper_id"] == "p20"
    assert "p20" not in {
        c["paper_id"] for c in searcher.candidates("paper", mode="dense")
    }
    results = searcher.candidates("paper", mode="dense", filters={"paper_ids": ["p20"]})
    assert [r["chunk_id"] for r in results] == [global_hits[20][0]]


def test_sparse_and_dense_budgets_apply_before_fusion(searcher):
    config = searcher.config
    sparse = search_sparse("needle", 21, config=config)
    assert searcher.chunks[sparse[20][0]]["paper_id"] == "p20"
    hits = searcher.candidates(
        "paper", sparse_query="needle", filters={"paper_ids": ["p20"]}
    )
    assert [hit["paper_id"] for hit in hits] == ["p20"]
    assert hits[0]["dense_score"] is not None
    assert hits[0]["sparse_score"] == pytest.approx(sparse[20][1])
    assert hits[0]["rrf_score"] == pytest.approx(2 / (config.rrf_k + 1))


def test_only_eligible_passages_reach_reranker(searcher, monkeypatch):
    seen = []

    def rerank(query, passages, top_k, **kwargs):
        seen.extend(cid for cid, _ in passages)
        return [(cid, 1.0) for cid, _ in passages]

    monkeypatch.setattr("retrieval.hybrid_search.rerank", rerank)
    results = searcher.search(
        "needle", filters={"paper_ids": ["p20", "p22"], "sections": ["METHODS"]}
    )
    assert {r["paper_id"] for r in results} == {"p20", "p22"}
    assert {searcher.chunks[cid]["paper_id"] for cid in seen} == {"p20", "p22"}


@pytest.mark.parametrize(
    "filters",
    [
        {"paper_ids": ["missing"]},
        {"sections": ["never"]},
        {"paper_ids": ["p20"], "sections": ["Results"]},
    ],
)
def test_empty_scope_does_not_run_models_or_widen_search(
    searcher, filters, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("an empty intersection should return immediately")

    monkeypatch.setattr("retrieval.hybrid_search.search_dense", forbidden)
    monkeypatch.setattr("retrieval.hybrid_search.search_sparse", forbidden)
    assert searcher.search("needle", filters=filters) == []


def test_scoped_verifier_compares_actual_results_and_reports_misses(
    searcher, monkeypatch
):
    cid = next(iter(searcher.chunks))
    questions = [{"id": "R-001", "query": "needle", "ground_truth_chunk_ids": [cid]}]
    summary = compare_scopes(searcher, questions)
    assert summary["checked"] == summary["matched"] == 51
    assert summary["outside_global_top_k"] == 31
    monkeypatch.setattr(searcher, "search", lambda *args, **kwargs: [])
    summary = compare_scopes(searcher, questions)
    assert summary["matched"] == 0 and len(summary["mismatches"]) == 51
