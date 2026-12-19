"""Workspace startup, migration, and publication against real FAISS and BM25 files."""

import json
import sqlite3
from dataclasses import replace

import pytest

from corpus.indexing import build_indexes
from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.manifest import index_status
from web.library import Library
from web.store import Store


@pytest.fixture
def library(tmp_path, offline_indexes):
    config = RetrievalConfig(corpus_dir=tmp_path / "corpus")
    config.corpus_dir.mkdir()
    store = Store(tmp_path / "workspace")
    return Library(store, tmp_path / "workspace", config)


def upload(library, name, text):
    path = library.root / name
    path.write_text(text)
    return library.import_file(path, name)["paper_id"]


def seed_metadata(library):
    library.base_config.papers_meta_path.write_text(
        json.dumps({"paper_id": "demo", "title": "Demo"})
    )
    library.bootstrap()


def test_new_workspace_can_index_a_valid_upload(library):
    seed_metadata(library)
    assert not library.papers()
    paper = upload(
        library, "paper.txt", "A method with supporting experimental evidence. " * 3
    )
    result = library.rebuild()
    assert result["paper_count"] == 1
    assert paper in {c["paper_id"] for c in load_chunks(library.config.chunks_path)}
    assert (
        HybridSearcher(library.config).search("method", mode="dense")[0]["paper_id"]
        == paper
    )


def test_example_downloaded_after_first_start_becomes_available(library):
    seed_metadata(library)
    path = library.base_config.corpus_dir / "papers" / "text" / "demo.txt"
    path.parent.mkdir(parents=True)
    path.write_text("A newly downloaded paper with sufficient text to be indexed.")
    restarted = Library(library.store, library.root, library.base_config)
    restarted.bootstrap()
    restarted.bootstrap()
    assert [p["id"] for p in restarted.papers()] == ["demo"]
    assert restarted.paper("demo")["text"] == path.read_text()
    assert not restarted.paper("demo")["indexed"]
    restarted.rebuild()
    assert restarted.paper("demo")["indexed"]


def test_indexed_flag_tracks_real_chunk_coverage(library):
    library.bootstrap()
    valid = upload(
        library, "paper.txt", "A valid paper with enough text for a complete chunk."
    )
    short = upload(library, "short.txt", "Too short")
    result = library.rebuild()
    assert {c["paper_id"] for c in load_chunks(library.config.chunks_path)} == {valid}
    assert not library.paper(short)["indexed"]
    assert result["paper_count"] == 1
    assert result["skipped_count"] == 1
    assert result["skipped_papers"][0]["paper_id"] == short


def test_legacy_placeholder_preserves_notes_and_can_be_filled_during_rebuild(library):
    seed_metadata(library)
    with library.store.connect() as db:
        db.execute("INSERT INTO settings VALUES ('library_initialized','1')")
        db.execute(
            "INSERT INTO papers VALUES (?,?,NULL,'',1)",
            ("demo", json.dumps({"paper_id": "demo", "title": "My edited title"})),
        )
        db.execute(
            "INSERT INTO paper_notes VALUES ('note','demo','[]','claim','comment')"
        )
    library.bootstrap()
    assert not library.paper("demo")["indexed"]
    valid = upload(
        library,
        "real.md",
        "A locally uploaded paper with enough text to produce a usable chunk.",
    )
    result = library.rebuild()
    assert result["paper_count"] == 1 and library.paper(valid)["indexed"]
    assert result["skipped_papers"] == [
        {"paper_id": "demo", "title": "My edited title", "reason": "missing_text"}
    ]
    path = library.base_config.corpus_dir / "papers" / "text" / "demo.txt"
    path.parent.mkdir(parents=True)
    path.write_text(
        "Downloaded after the server started. This is sufficient for indexing."
    )
    assert library.rebuild()["paper_count"] == 2
    assert library.paper("demo")["text"] == path.read_text()
    assert library.paper("demo")["indexed"]
    assert library.public_paper(library.paper("demo"))["title"] == "My edited title"
    with library.store.connect() as db:
        assert (
            db.execute(
                "SELECT comment FROM paper_notes WHERE paper_id='demo'"
            ).fetchone()[0]
            == "comment"
        )


def test_active_web_snapshot_takes_precedence_over_new_cli_index(library):
    local = upload(library, "local.txt", "Stored local document " * 5)
    library.rebuild()
    active = library.config.corpus_dir
    source = library.root / "cli.jsonl"
    source.write_text(
        json.dumps(
            {"paper_id": "cli", "title": "From CLI", "text": "CLI example text " * 6}
        )
    )
    build_indexes(library.base_config, source=source)
    folder = library.base_config.corpus_dir / "papers" / "text"
    folder.mkdir(parents=True)
    (folder / "cli.txt").write_text("CLI example text " * 6)
    library.bootstrap()
    assert library.config.corpus_dir == active
    assert library.paper(local)["indexed"] and not library.paper("cli")["indexed"]
    assert library.rebuild()["paper_count"] == 2
    assert index_status(library.base_config)["paper_ids"] == ["cli"]
    assert not active.exists()
    assert library.paper("cli")["indexed"]


def test_deduplicated_and_excluded_content_cannot_be_reported_as_indexed(library):
    valid = upload(library, "first.txt", "A long passage of relevant evidence " * 4)
    duplicate = upload(
        library, "duplicate.txt", "A long  passage of relevant evidence " * 4
    )
    excluded = upload(
        library, "appendix.txt", "Appendix\n" + "An excluded section. " * 4
    )
    result = library.rebuild()
    assert result["paper_count"] == result["chunk_count"] == 1
    assert {p["paper_id"] for p in result["skipped_papers"]} == {duplicate, excluded}
    assert {p["id"] for p in library.papers() if p["indexed"]} == {valid}
    with library.store.connect() as db:
        db.execute("UPDATE papers SET indexed=1")
    library.bootstrap()
    assert {p["id"] for p in library.papers() if p["indexed"]} == {valid}


@pytest.mark.parametrize("damage", ["dense", "sparse", "mapping", "manifest", "chunks"])
def test_corrupt_staging_index_is_never_published(library, monkeypatch, damage):
    original = upload(
        library, "paper.txt", "Evidence from a first full-length document. " * 3
    )
    library.rebuild()
    previous = library.config
    new = upload(
        library, "added.txt", "Evidence from a second full-length document. " * 3
    )

    def broken(config, *, source):
        build_indexes(config, source=source)
        if damage == "dense":
            config.dense_index_path.write_bytes(b"incomplete")
        elif damage == "sparse":
            config.sparse_index_path.write_bytes(b"incomplete")
        elif damage == "mapping":
            ids = json.loads(config.dense_ids_path.read_text())
            config.dense_ids_path.write_text(json.dumps(ids[::-1]))
        elif damage == "manifest":
            config.manifest_path.unlink()
        else:
            config.chunks_path.write_text("not json")

    monkeypatch.setattr("web.library.build_indexes", broken)
    with pytest.raises(ValueError, match="原索引"):
        library.rebuild()
    assert library.config == previous
    assert index_status(previous)["ready"]
    assert library.paper(original)["indexed"] and not library.paper(new)["indexed"]
    assert list((library.root / "indexes").iterdir()) == [previous.corpus_dir]


def test_new_import_while_building_cannot_be_overwritten(library, monkeypatch):
    original = upload(
        library, "one.txt", "One piece of evidence for an initial index. " * 3
    )
    library.rebuild()
    active = library.config

    def concurrent(config, *, source):
        build_indexes(config, source=source)
        upload(
            library, "later.txt", "A different document imported during the build. " * 3
        )

    monkeypatch.setattr("web.library.build_indexes", concurrent)
    with pytest.raises(ValueError, match="发生变化"):
        library.rebuild()
    assert library.config == active
    assert len(library.papers()) == 2
    assert {p["id"] for p in library.papers() if p["indexed"]} == {original}


def test_no_usable_chunks_leaves_existing_snapshot_intact(library):
    upload(library, "one.txt", "A document long enough for a first index. " * 2)
    library.rebuild()
    previous = library.config.corpus_dir
    library.base_config = replace(library.base_config, min_chunk_chars=500)
    with pytest.raises(ValueError, match="没有生成可检索的段落"):
        library.rebuild()
    assert library.config.corpus_dir == previous
    assert index_status(library.config)["ready"]
    assert library.papers()[0]["indexed"]


def test_disappearing_artifact_clears_stale_flags_on_restart(library):
    pid = upload(
        library, "document.txt", "Document containing several complete sentences. " * 2
    )
    library.rebuild()
    library.config.sparse_index_path.unlink()
    library.bootstrap()
    assert not library.paper(pid)["indexed"]
    assert library.rebuild()["paper_count"] == 1
    assert library.paper(pid)["indexed"]


def test_existing_upload_and_owned_original_survive_cli_metadata_collision(library):
    text = "The user's uploaded text must always take priority. " * 2
    pid = upload(library, "owned.txt", text)
    another = library.root / "other.txt"
    another.write_text(
        "A conflicting source which must not be copied over this upload."
    )
    library.base_config.papers_meta_path.write_text(
        json.dumps({"paper_id": pid, "title": "Conflict", "source": str(another)})
    )
    library.bootstrap()
    library.rebuild()
    assert library.paper(pid)["text"] == text.strip()
    assert library.reader_pages(pid)[0]["text"] == text


def test_failure_writing_coverage_rolls_back_the_pointer_and_cleans_staging(library):
    old = upload(
        library, "old.txt", "A document included in the existing snapshot. " * 2
    )
    library.rebuild()
    previous = library.config
    new = upload(
        library, "new.txt", "New text that must wait for a successful publication. " * 2
    )
    with library.store.connect() as db:
        db.execute("""CREATE TRIGGER stop_publication BEFORE UPDATE OF indexed ON papers
                      BEGIN SELECT RAISE(ABORT, 'coverage write failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="coverage write failed"):
        library.rebuild()
    assert library.config == previous
    assert index_status(previous)["paper_ids"] == [old]
    assert library.paper(old)["indexed"] and not library.paper(new)["indexed"]
    assert list((library.root / "indexes").iterdir()) == [previous.corpus_dir]
