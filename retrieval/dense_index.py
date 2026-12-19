"""Configurable BGE-M3 embedding and FAISS search."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from domain.execution import checkpoint
from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from retrieval.manifest import load_manifest, validate_dense_config
from retrieval.model_versions import MODEL_REVISIONS
from retrieval.snapshots import cached

_model_lock = RLock()
_models: dict[tuple[str, str, str, str | None], SentenceTransformer] = {}


def get_model(
    model_name: str = "BAAI/bge-m3", device: str = "cpu", cache_dir: Path | None = None
) -> SentenceTransformer:
    revision = MODEL_REVISIONS.get(model_name)
    key = (model_name, device, str(cache_dir or ""), revision)
    with _model_lock:
        if key not in _models:
            _models[key] = SentenceTransformer(
                model_name,
                device=device,
                cache_folder=str(cache_dir) if cache_dir else None,
                revision=revision,
            )
        return _models[key]


def embed_texts(
    texts: list[str],
    batch_size: int = 16,
    *,
    model_name: str = "BAAI/bge-m3",
    device: str = "cpu",
    cache_dir: Path | None = None,
    random_seed: int = 42,
    show_progress: bool = False,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")
    # Share the model for one batch at a time, including its global seed setup.
    with _model_lock:
        checkpoint()
        random.seed(random_seed)
        np.random.seed(random_seed)
        try:
            import torch

            torch.manual_seed(random_seed)
        except ImportError:
            pass
        embeddings = get_model(model_name, device, cache_dir).encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype="float32")


@dataclass(frozen=True)
class PreviousVectors:
    index: faiss.Index
    rows: dict[tuple[str, str], int]


def previous_vectors(config: RetrievalConfig, health: dict) -> PreviousVectors | None:
    """Only reuse checksum-verified vectors from the same pinned embedding space."""
    if not (
        health["ready"]
        and health["manifest"].get("index_sha256")
        and MODEL_REVISIONS.get(config.dense_model)
    ):
        return None
    try:
        index, ids = load_dense_index(config=config)
        records = load_chunks(config.chunks_path)
        if (
            not isinstance(index, faiss.IndexFlatIP)
            or index.d != health["manifest"]["dense"]["dimension"]
            or ids != [item["chunk_id"] for item in records]
        ):
            return None
        return PreviousVectors(
            index, {(r["paper_id"], r["text"]): i for i, r in enumerate(records)}
        )
    except (RuntimeError, ValueError, KeyError, OSError):
        return None


def build_dense_index(
    chunks: list[dict] | None = None,
    *,
    config: RetrievalConfig | None = None,
    embedder=embed_texts,
    previous: PreviousVectors | None = None,
) -> dict:
    cfg = config or RetrievalConfig()
    chunks = chunks if chunks is not None else load_chunks(cfg.chunks_path)
    if not chunks:
        raise ValueError("cannot build dense index from an empty corpus")

    index = None
    reused = 0
    for start in range(0, len(chunks), cfg.batch_size):
        checkpoint()
        batch = chunks[start : start + cfg.batch_size]
        rows = [previous.rows.get((c["paper_id"], c["text"])) if previous else None for c in batch]
        missing = [c["text"] for c, row in zip(batch, rows) if row is None]
        fresh = iter(())
        if missing:
            encoded = embedder(
                missing,
                batch_size=cfg.batch_size,
                model_name=cfg.dense_model,
                device=cfg.device,
                cache_dir=cfg.cache_dir,
                random_seed=cfg.random_seed,
                show_progress=False,
            )
            if (
                encoded.ndim != 2
                or encoded.shape[0] != len(missing)
                or not encoded.shape[1]
                or not np.isfinite(encoded).all()
            ):
                raise ValueError("embedder returned an invalid matrix")
            if previous and encoded.shape[1] != previous.index.d:
                return build_dense_index(chunks, config=cfg, embedder=embedder)
            fresh = iter(encoded)
        vectors = np.stack(
            [previous.index.reconstruct(row) if row is not None else next(fresh) for row in rows]
        )
        reused += len(batch) - len(missing)
        if index is None:
            index = faiss.IndexFlatIP(int(vectors.shape[1]))
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
    checkpoint()
    cfg.corpus_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(cfg.dense_index_path))
    cfg.dense_ids_path.write_text(
        json.dumps([chunk["chunk_id"] for chunk in chunks], ensure_ascii=False), encoding="utf-8"
    )
    return {
        "vectors": int(index.ntotal),
        "dimension": int(index.d),
        "reused_vectors": reused,
        "encoded_vectors": len(chunks) - reused,
    }


def load_dense_index(
    *, config: RetrievalConfig | None = None, validate_manifest: bool = True
) -> tuple[faiss.Index, list[str]]:
    cfg = config or RetrievalConfig()
    if not validate_manifest:
        return _read_dense(cfg, False)
    return cached(
        "dense",
        (cfg.manifest_path, cfg.dense_index_path, cfg.dense_ids_path),
        (cfg.index_version, cfg.dense_model, MODEL_REVISIONS.get(cfg.dense_model), cfg.random_seed),
        lambda: _read_dense(cfg, True),
    )


def _read_dense(cfg: RetrievalConfig, validate_manifest: bool) -> tuple[faiss.Index, list[str]]:
    if validate_manifest:
        manifest = load_manifest(cfg.manifest_path, cfg.index_version)
        validate_dense_config(manifest, cfg)
    index = faiss.read_index(str(cfg.dense_index_path))
    ids = json.loads(cfg.dense_ids_path.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or index.ntotal != len(ids):
        raise ValueError("FAISS vector count does not match chunk_ids.json")
    return index, [str(value) for value in ids]


def search_dense(
    query: str,
    top_k: int = 20,
    *,
    config: RetrievalConfig | None = None,
    embedder=embed_texts,
    allowed_ids: set[str] | None = None,
) -> list[tuple[str, float]]:
    cfg = config or RetrievalConfig()
    query = (query or "").strip()
    if not query:
        return []
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    index, ids = load_dense_index(config=cfg)
    params = None
    if allowed_ids is not None:
        # FAISS stores row numbers. Resolve them from this index's own ID table.
        rows = np.asarray([i for i, cid in enumerate(ids) if cid in allowed_ids], dtype="int64")
        if not len(rows):
            return []
        params = faiss.SearchParameters()
        selector = faiss.IDSelectorBatch(rows)
        params.sel = selector
        top_k = min(top_k, len(rows))
    vector = embedder(
        [query],
        batch_size=cfg.batch_size,
        model_name=cfg.dense_model,
        device=cfg.device,
        cache_dir=cfg.cache_dir,
        random_seed=cfg.random_seed,
        show_progress=False,
    )
    scores, indices = index.search(
        np.asarray(vector, dtype="float32"), min(top_k, len(ids)), params=params
    )
    hits = [
        (ids[index_value], float(score))
        for score, index_value in zip(scores[0], indices[0])
        if index_value >= 0
    ]
    return sorted(hits, key=lambda hit: (-hit[1], hit[0]))
