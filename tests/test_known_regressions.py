"""Reproducible open defects. Remove the corresponding strict marker with each fix."""

import json

import pytest

from pipeline.citations import CITATION_PATTERN
from pipeline.memory import ResearchMemory
from pipeline.profile import parse_profile_turn
from retrieval.chunking import build_chunks_from_source, load_chunks, write_chunks
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from tests.support import EVIDENCE
from tests.test_memory_schema import generated, update
from web.library import Library
from web.presentation import session_metrics
from web.store import Store


class KnownDefect(AssertionError):
    """Limit expected failures to the observed symptom, never to fixture errors."""


def pending(reason):
    return pytest.mark.xfail(strict=True, raises=KnownDefect, reason=reason)


@pytest.fixture
def library(tmp_path, monkeypatch):
    config = RetrievalConfig(corpus_dir=tmp_path / "corpus")
    config.corpus_dir.mkdir()
    store = Store(tmp_path / "workspace")
    # Run real chunking and publication without loading an embedding model.
    monkeypatch.setattr(
        "web.library.build_indexes",
        lambda config, *, source: build_chunks_from_source(source, config),
    )
    return Library(store, tmp_path / "workspace", config)


def upload(library, name, text):
    path = library.root / name
    path.write_text(text)
    return library.import_file(path, name)["paper_id"]


def seed_metadata(library):
    library.config.papers_meta_path.write_text(
        json.dumps({"paper_id": "demo", "title": "Demo"})
    )
    library.bootstrap()


@pending("Metadata-only examples block indexing a real upload")
def test_new_workspace_can_index_a_valid_upload(library):
    seed_metadata(library)
    paper = upload(
        library, "paper.txt", "A method with supporting experimental evidence. " * 3
    )
    try:
        library.rebuild()
    except ValueError as exc:
        if "缺少全文" in str(exc) and "Demo" in str(exc):
            raise KnownDefect(str(exc)) from exc
        raise
    assert paper in {c["paper_id"] for c in load_chunks(library.config.chunks_path)}


@pending("Downloaded example text is not synchronized on restart")
def test_example_downloaded_after_first_start_becomes_available(library):
    seed_metadata(library)
    path = library.config.corpus_dir / "papers" / "text" / "demo.txt"
    path.parent.mkdir(parents=True)
    path.write_text("A newly downloaded paper with sufficient text to be indexed.")
    restarted = Library(library.store, library.root, library.base_config)
    restarted.bootstrap()
    if (
        not any(p["id"] == "demo" for p in restarted.papers())
        or not restarted.paper("demo")["text"]
    ):
        raise KnownDefect("Downloaded example remains unavailable")


@pending("Papers without chunks are shown as indexed")
def test_indexed_flag_tracks_real_chunk_coverage(library):
    library.bootstrap()
    valid = upload(
        library, "paper.txt", "A valid paper with enough text for a complete chunk."
    )
    short = upload(library, "short.txt", "Too short")
    library.rebuild()
    assert {c["paper_id"] for c in load_chunks(library.config.chunks_path)} == {valid}
    if library.paper(short)["indexed"]:
        raise KnownDefect("No chunks were published for the short document")


@pending("Filtering after a global top 20 loses the only eligible paper")
def test_paper_scope_includes_the_best_eligible_hit(tmp_path, monkeypatch):
    config = RetrievalConfig(corpus_dir=tmp_path)
    chunks = [{**EVIDENCE, "chunk_id": f"c{i}", "paper_id": f"p{i}"} for i in range(21)]
    write_chunks(chunks, config.chunks_path)

    def search(query, top_k, **kwargs):
        return [(c["chunk_id"], 21 - i) for i, c in enumerate(chunks[:top_k])]

    monkeypatch.setattr("retrieval.hybrid_search.search_dense", search)
    results = HybridSearcher(config).candidates(
        "paper", mode="dense", filters={"paper_ids": ["p20"]}
    )
    if not results:
        raise KnownDefect("Only eligible chunk is 21st in the global ranking")
    assert [item["chunk_id"] for item in results] == ["c20"]


@pending("Memory loses audited citations with spaces around the slash")
def test_audited_spaced_citation_reaches_memory():
    claim = "The result holds only under condition X [p1 / c1]"
    assert CITATION_PATTERN.findall(claim) == [("p1", "c1")]
    result = update(ResearchMemory("on"), generated(claim))
    if not result["facts"]:
        raise KnownDefect("Audited fact was dropped")
    assert result["facts"][0]["source_chunk_ids"] == ["c1"]


@pending("An unsupported memory schema blocks session metrics")
def test_session_usage_remains_readable_when_memory_is_unknown():
    state = {"research_memory": {"schema_version": 99}, "total_input_tokens": 12}
    try:
        metrics = session_metrics(state, [])
    except ValueError as exc:
        if str(exc) == "unsupported memory schema_version":
            raise KnownDefect(str(exc)) from exc
        raise
    assert metrics["usage"]["input_tokens"] == 12


@pending("A mixed profile update consumes the following paper request")
def test_research_question_does_not_swallow_a_follow_up_request():
    turn = parse_profile_turn("我的研究问题是如何降低幻觉？有哪些相关论文？")
    if not turn.remaining and any(
        "相关论文" in change.value for change in turn.changes
    ):
        raise KnownDefect("The paper request was persisted as profile content")
    assert "有哪些相关论文" in turn.remaining
    assert all("相关论文" not in change.value for change in turn.changes)
