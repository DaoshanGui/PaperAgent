"""Process-local index reuse, fresh publication and safe fallbacks."""

import json
from dataclasses import replace
from unittest.mock import patch

import faiss
import numpy as np
import pytest

from corpus.indexing import build_indexes
from eval.index_performance import measure
from retrieval.config import RetrievalConfig
from retrieval.dense_index import load_dense_index
from retrieval.hybrid_search import HybridSearcher
from retrieval.manifest import IndexVersionError, index_status
from retrieval.model_versions import MODEL_REVISIONS
from retrieval.sparse_index import load_bm25_index


def test_repeated_reads_and_incremental_web_build(tmp_path):
    assert measure(tmp_path) == {
        "queries": 10,
        "faiss_reads": 1,
        "bm25_reads": 1,
        "initial_encoded": 20,
        "incremental_encoded": 1,
        "published_chunks": 21,
    }


def write(source, *ranks):
    source.write_text(
        "\n".join(
            json.dumps(
                {
                    "paper_id": name,
                    "title": name,
                    "text": f"rank{rank} Evidence about the training and evaluation methods in {name}.",
                }
            )
            for name, rank in ranks
        )
    )


def test_reordered_changed_removed_and_forced(tmp_path, offline_indexes):
    cfg = RetrievalConfig(corpus_dir=tmp_path / "index", batch_size=2)
    source = tmp_path / "data.jsonl"
    write(source, ("aa", 1), ("bb", 3), ("cc", 5))
    build_indexes(cfg, source=source)
    searcher = HybridSearcher(cfg)
    before = searcher.search("rank0", mode="hybrid")
    before[0]["text"] = "polluted"
    assert searcher.search("rank0", mode="hybrid")[0]["text"] != "polluted"
    assert not HybridSearcher(replace(cfg, excluded_paper_ids=("aa",))).search(
        "rank0", mode="hybrid", filters={"paper_ids": ["aa"]}
    )
    write(source, ("bb", 3), ("aa", 4), ("dd", 0))
    result = build_indexes(cfg, source=source)
    assert result["dense"]["reused_vectors"] == 1
    assert result["dense"]["encoded_vectors"] == 2
    assert index_status(cfg)["ready"]
    first = load_dense_index(config=cfg)[0].reconstruct_n(0, 3)
    assert [r["paper_id"] for r in searcher.search("rank0", mode="dense")] == ["dd", "bb", "aa"]
    assert build_indexes(cfg, source=source, force=True)["dense"]["encoded_vectors"] == 3
    assert np.array_equal(first, load_dense_index(config=cfg)[0].reconstruct_n(0, 3))


@pytest.mark.parametrize("damage", ["checksum", "revision", "unversioned", "seed", "legacy"])
def test_no_reuse_if_integrity_or_space_is_unknown(tmp_path, offline_indexes, monkeypatch, damage):
    cfg = RetrievalConfig(
        corpus_dir=tmp_path / "index",
        dense_model="local" if damage == "unversioned" else "BAAI/bge-m3",
    )
    source = tmp_path / "data.jsonl"
    write(source, ("aa", 1))
    build_indexes(cfg, source=source)
    load_dense_index(config=cfg)
    if damage == "checksum":
        cfg.dense_index_path.write_bytes(b"broken")
    if damage == "revision":
        monkeypatch.setitem(MODEL_REVISIONS, cfg.dense_model, "next")
    if damage == "seed":
        cfg = replace(cfg, random_seed=90)
    if damage in ("revision", "seed"):
        with pytest.raises(IndexVersionError):
            load_dense_index(config=cfg)
    if damage == "legacy":
        data = json.loads(cfg.manifest_path.read_text())
        del data["index_sha256"]
        cfg.manifest_path.write_text(json.dumps(data))
    write(source, ("aa", 1), ("bb", 3))
    assert build_indexes(cfg, source=source)["dense"]["encoded_vectors"] == 2
    assert index_status(cfg)["ready"]


def test_cache_misses_on_same_path_file_replacement(tmp_path, offline_indexes):
    cfg = RetrievalConfig(corpus_dir=tmp_path / "index")
    source = tmp_path / "data.jsonl"
    write(source, ("aa", 1))
    build_indexes(cfg, source=source)
    with patch.object(faiss, "read_index", wraps=faiss.read_index) as load:
        load_dense_index(config=cfg)
        load_bm25_index(config=cfg)
        cfg.dense_ids_path.write_text("[]")
        with pytest.raises(ValueError):
            load_dense_index(config=cfg)
        assert load.call_count == 2
        cfg.sparse_index_path.unlink()
        with pytest.raises(FileNotFoundError):
            load_bm25_index(config=cfg)


def test_concurrent_cold_readers_share_one_deserialization(tmp_path, offline_indexes):
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    cfg = RetrievalConfig(corpus_dir=tmp_path / "index")
    source = tmp_path / "data.jsonl"
    write(source, ("aa", 1), ("bb", 3))
    build_indexes(cfg, source=source)

    def query(_):
        return HybridSearcher(cfg).search("rank0", mode="hybrid")

    with (
        patch.object(faiss, "read_index", wraps=faiss.read_index) as dense,
        patch.object(pickle, "load", wraps=pickle.load) as sparse,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        results = list(pool.map(query, range(12)))
    assert all(row == results[0] for row in results)
    assert dense.call_count == sparse.call_count == 1
