"""Count real index reads and synthetic encoder input across a web publication."""

import argparse
import json
import pickle
import tempfile
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from corpus.indexing import build_indexes
from retrieval.config import RetrievalConfig
from retrieval.dense_index import get_model, load_dense_index
from retrieval.hybrid_search import HybridSearcher
from retrieval.manifest import index_status
from web.library import Library
from web.store import Store


class Encoder:
    def __init__(self):
        self.texts = []

    def encode(self, texts, **kwargs):
        self.texts.extend(texts)
        return np.tile(np.array([1, 0], dtype="float32"), (len(texts), 1))


def measure(root):
    library = Library(
        Store(root / "web"), root / "web", RetrievalConfig(corpus_dir=root / "corpus")
    )
    model = Encoder()

    def upload(i):
        path = root / f"paper{i}.txt"
        path.write_text(f"Experiment {i} provides unique evidence on the training method.")
        library.import_file(path, path.name)

    with patch("retrieval.dense_index.get_model", return_value=model):
        for i in range(20):
            upload(i)
        library.rebuild()
        initial = len(model.texts)
        config = library.config
        with (
            patch.object(faiss, "read_index", wraps=faiss.read_index) as dense,
            patch.object(pickle, "load", wraps=pickle.load) as sparse,
        ):
            for _ in range(10):
                assert HybridSearcher(config).search("training", mode="hybrid")
        upload(20)
        model.texts.clear()
        report = library.rebuild()
        return {
            "queries": 10,
            "faiss_reads": dense.call_count,
            "bm25_reads": sparse.call_count,
            "initial_encoded": initial,
            "incremental_encoded": len(model.texts),
            "published_chunks": report["chunk_count"],
        }


def verify_cpu_vectors(root, cache_dir):
    """Use the actual CPU model, counting the texts passed to SentenceTransformer.encode."""
    cfg = RetrievalConfig(corpus_dir=root / "index", cache_dir=cache_dir)
    model = get_model(cfg.dense_model, cfg.device, cfg.cache_dir)
    source = root / "papers.jsonl"
    records = [
        {
            "paper_id": f"p{n}",
            "title": f"Paper {n}",
            "text": f"A novel approach to robust retrieval in controlled experiments with number {n}.",
        }
        for n in range(4)
    ]

    def build(documents, force=False):
        source.write_text("\n".join(map(json.dumps, documents)), encoding="utf-8")
        with patch.object(model, "encode", wraps=model.encode) as observed:
            build_indexes(cfg, source=source, force=force)
            rows = sum(len(call.args[0]) for call in observed.call_args_list)
        assert index_status(cfg)["ready"]
        index, ids = load_dense_index(config=cfg)
        return rows, {cid: index.reconstruct(i) for i, cid in enumerate(ids)}

    first, old = build(records[:3])
    added, incremental = build(records)
    forced, full = build(records, force=True)
    assert (first, added, forced) == (3, 1, 4)
    assert all(np.array_equal(vector, incremental[key]) for key, vector in old.items())
    assert incremental.keys() == full.keys()
    delta = max(float(abs(vector - full[key]).max()) for key, vector in incremental.items())
    assert delta < 1e-5
    return {
        "model": cfg.dense_model,
        "initial": first,
        "incremental": added,
        "forced": forced,
        "old_exact": len(old),
        "max_abs_error": delta,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir", type=Path, help="Also verify incremental vectors with local BGE-M3"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = measure(Path(tmp))
        print(json.dumps(result, indent=2))
        if args.cache_dir:
            print(json.dumps(verify_cpu_vectors(Path(tmp), args.cache_dir), indent=2))
