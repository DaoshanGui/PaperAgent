"""Index versioning, corpus fingerprints, and rebuild checks."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from domain.errors import ExecutionError
from retrieval.config import RetrievalConfig
from retrieval.model_versions import MODEL_REVISIONS
from retrieval.provenance import verify_version


class IndexVersionError(ExecutionError):
    pass


def corpus_fingerprint(chunks: list[dict]) -> str:
    digest = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda item: item["chunk_id"]):
        digest.update(json.dumps(chunk, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_manifest(chunks: list[dict], config: RetrievalConfig) -> dict:
    return {
        "index_version": config.index_version,
        "created_at": datetime.now(UTC).isoformat(),
        "corpus_fingerprint": corpus_fingerprint(chunks),
        "paper_count": len({chunk["paper_id"] for chunk in chunks}),
        "chunk_count": len(chunks),
        "dense_model": config.dense_model,
        "model_revisions": dict(MODEL_REVISIONS),
        "reranker_model": config.reranker_model,
        "chunk_strategy": config.chunk_strategy,
        "chunk_size": config.chunk_size,
        "overlap": config.overlap,
        "random_seed": config.random_seed,
    }


def write_manifest(manifest: dict, path: Path) -> None:
    Path(path).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_manifest(path: Path, expected_version: int | None = None) -> dict:
    path = Path(path)
    if not path.exists():
        raise IndexVersionError(f"index manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise IndexVersionError("index manifest must be an object")
    if expected_version is not None and manifest.get("index_version") != expected_version:
        raise IndexVersionError(
            f"index version {manifest.get('index_version')!r} is incompatible with {expected_version}"
        )
    return manifest


def validate_dense_config(manifest: dict, config: RetrievalConfig) -> None:
    """Reject vectors produced by a different embedding space or seed."""
    expected = {
        "dense_model": config.dense_model,
        "random_seed": config.random_seed,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise IndexVersionError(
                f"index {field} {manifest.get(field)!r} != requested {value!r}; rebuild the index"
            )
    revisions = manifest.get("model_revisions", {})
    if not isinstance(revisions, dict) or revisions.get(config.dense_model) != MODEL_REVISIONS.get(config.dense_model):
        raise IndexVersionError("embedding model revision changed; rebuild the index")


def index_digests(config: RetrievalConfig) -> dict[str, str]:
    """Bind both ranking files and the vector ID table to the published manifest."""
    result = {}
    for path in (config.dense_index_path, config.dense_ids_path, config.sparse_index_path):
        with path.open("rb") as handle:
            result[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def _coverage(config: RetrievalConfig, manifest: dict, chunks: list[dict]) -> list[str]:
    """Return paper IDs only when the chunk catalogue agrees with the built index."""
    versions = manifest.get("library_versions", {})
    if not isinstance(versions, dict):
        raise ValueError("invalid document version catalogue")
    for chunk in chunks:
        verify_version(chunk)
        if "library_versions" in manifest:
            entry = versions.get(chunk["paper_id"])
            if (not isinstance(entry, dict) or not isinstance(entry.get("text"), str)
                    or not entry.get("document") or entry["document"] != chunk.get("document_version")):
                raise ValueError("document version does not match the indexed evidence")
    if "metadata_sha256" in manifest:
        with config.papers_meta_path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != manifest["metadata_sha256"]:
                raise ValueError("paper metadata does not match the published snapshot")
    ids = [c["chunk_id"] for c in chunks]
    papers = {c["paper_id"] for c in chunks}
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate chunk IDs in index")
    if not all(isinstance(item, str) and item for item in [*ids, *papers]):
        raise ValueError("invalid paper or chunk ID in index")
    if manifest.get("paper_count") != len(papers) or manifest.get("chunk_count") != len(ids):
        raise ValueError("index counts do not match actual coverage")
    for channel, count in (("dense", "vectors"), ("sparse", "documents")):
        if channel in manifest and manifest[channel][count] != len(ids):
            raise ValueError(f"{channel} index count does not match chunks")
    if json.loads(config.dense_ids_path.read_text(encoding="utf-8")) != ids:
        raise ValueError("vector IDs do not match the chunk catalogue")
    # Older v2 indexes predate artifact checksums. Keep them readable.
    if "index_sha256" in manifest and manifest["index_sha256"] != index_digests(config):
        raise ValueError("index files do not match the published snapshot")
    return sorted(papers)


def index_status(config: RetrievalConfig) -> dict:
    required = {
        "chunks": config.chunks_path,
        "dense": config.dense_index_path,
        "dense_ids": config.dense_ids_path,
        "sparse": config.sparse_index_path,
        "manifest": config.manifest_path,
    }
    present = {name: path.is_file() and path.stat().st_size > 0 for name, path in required.items()}
    manifest: dict = {}
    error = None
    if present["manifest"]:
        try:
            manifest = load_manifest(config.manifest_path, config.index_version)
            validate_dense_config(manifest, config)
        except (OSError, ValueError, IndexVersionError) as exc:
            error = str(exc)
    paper_ids = []
    stale = True
    if all(present.values()) and not error:
        try:
            from retrieval.chunking import load_chunks
            chunks = load_chunks(config.chunks_path)
            if corpus_fingerprint(chunks) == manifest.get("corpus_fingerprint"):
                paper_ids = _coverage(config, manifest, chunks)
                stale = False
        except (OSError, ValueError, TypeError, KeyError) as exc:
            error = str(exc)
    return {"ready": all(present.values()) and not stale and not error,
            "stale": stale, "files": present, "manifest": manifest, "error": error,
            "paper_ids": paper_ids}
