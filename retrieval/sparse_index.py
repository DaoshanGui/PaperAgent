"""Versioned BM25 indexing with mixed Chinese/English tokenization."""
from __future__ import annotations

import pickle
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from domain.execution import checkpoint
from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from retrieval.manifest import corpus_fingerprint, load_manifest
from retrieval.snapshots import cached

WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_.+-]*|\d+(?:\.\d+)?")
ZH_PATTERN = re.compile(r"[\u3400-\u9fff]")


@cache
def _chinese_tokenizer() -> Callable[[str], list[str]]:
    import jieba  # type: ignore[import-untyped]

    # An importable pkg_resources may lack resource_stream. Use the same bundled
    # dictionary explicitly without changing jieba's process-wide tokenizer.
    dictionary = Path(jieba.__file__).with_name(jieba.DEFAULT_DICT_NAME)
    return jieba.Tokenizer(dictionary=str(dictionary)).lcut


def tokenize(text: str) -> list[str]:
    lowered = (text or "").lower()
    tokens = WORD_PATTERN.findall(lowered)
    if ZH_PATTERN.search(lowered):
        try:
            segment = _chinese_tokenizer()
            tokens.extend(word.strip() for word in segment(lowered) if ZH_PATTERN.search(word))
        except ImportError:
            tokens.extend(ZH_PATTERN.findall(lowered))
    return tokens


def build_bm25_index(chunks: list[dict] | None = None, *,
                     config: RetrievalConfig | None = None) -> dict:
    cfg = config or RetrievalConfig()
    chunks = chunks if chunks is not None else load_chunks(cfg.chunks_path)
    if not chunks:
        raise ValueError("cannot build BM25 index from an empty corpus")
    tokenized = []
    for chunk in chunks:
        checkpoint()
        tokenized.append(tokenize(chunk["text"]) or ["__empty__"])
    payload = {
        "version": cfg.index_version,
        "corpus_fingerprint": corpus_fingerprint(chunks),
        "bm25": BM25Okapi(tokenized),
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
    }
    with cfg.sparse_index_path.open("wb") as handle:
        pickle.dump(payload, handle)
    return {"documents": len(chunks), "token_count": sum(map(len, tokenized))}


def load_bm25_index(*, config: RetrievalConfig | None = None,
                    validate_manifest: bool = True) -> tuple[BM25Okapi, list[str]]:
    cfg = config or RetrievalConfig()
    if not validate_manifest:
        return _read_sparse(cfg, False)
    return cached("sparse", (cfg.manifest_path, cfg.sparse_index_path), (cfg.index_version,),
                  lambda: _read_sparse(cfg, True))


def _read_sparse(cfg: RetrievalConfig, validate_manifest: bool) -> tuple[BM25Okapi, list[str]]:
    manifest = load_manifest(cfg.manifest_path, cfg.index_version) if validate_manifest else None
    with cfg.sparse_index_path.open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("version") != cfg.index_version:
        raise ValueError("BM25 index version is incompatible")
    ids = payload.get("chunk_ids")
    if not isinstance(ids, list):
        raise TypeError("BM25 index is missing chunk IDs")
    if manifest and payload.get("corpus_fingerprint") != manifest.get("corpus_fingerprint"):
        raise ValueError("BM25 index does not match the corpus manifest")
    return payload["bm25"], [str(value) for value in ids]


def search_sparse(query: str, top_k: int = 20, *,
                  config: RetrievalConfig | None = None,
                  allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
    query = (query or "").strip()
    if not query:
        return []
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    tokens = tokenize(query)
    if not tokens:
        return []
    bm25, ids = load_bm25_index(config=config)
    if allowed_ids is None:
        scores = bm25.get_scores(tokens)
    else:
        # Keep the corpus-wide IDF and length statistics, score only eligible rows.
        rows = [i for i, cid in enumerate(ids) if cid in allowed_ids]
        if not rows:
            return []
        scores = bm25.get_batch_scores(tokens, rows)
        ids = [ids[i] for i in rows]
    hits = [(cid, float(score)) for cid, score in zip(ids, scores, strict=True) if float(score) > 0]
    hits.sort(key=lambda hit: (-hit[1], hit[0]))
    return hits[:top_k]
