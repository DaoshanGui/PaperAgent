"""End-to-end checks using a real local index, reader and SQLite store."""

import json
import re
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from pipeline.citations import bind_answer
from pipeline.memory import ResearchMemory
from pipeline.orchestrator import ResearchPipeline
from web.presentation import answer_html
from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from retrieval.manifest import index_status
from retrieval.hybrid_search import HybridSearcher
from tests.support import WEB_HEADERS, FakeSearcher, standard_client, supported_audit, wait_web_job
from web.app import create_app
from web.library import Library
from web.store import Store


def two_pages():
    with pymupdf.open() as doc:
        for section, result in [("Method", "training"), ("Results", "evaluation")]:
            page = doc.new_page()
            page.insert_text((30, 50), section)
            page.insert_text((30, 88), "The same opening sentence is repeated on both pages.")
            page.insert_text((30, 125), f"Only {result} is discussed in this passage.")
        return doc.tobytes()


def scripted(runtime):
    chunks = load_chunks(RetrievalConfig.from_mapping(runtime).chunks_path)
    assert len(chunks) == 2
    first, second = (f"[{c['paper_id']} / {c['chunk_id']}]" for c in chunks)
    answer = f"第一条结论 {first}。\n\n第二条结论 {second}。"
    return ResearchPipeline(
        runtime,
        strategy="legacy", client=standard_client(Generate=answer, Grounding=supported_audit(answer)),
        searcher=FakeSearcher([chunks]),
    )


def complete(web, url, **kwargs):
    job = web.post(url, **kwargs)
    assert job.status_code == 202, job.text
    done = wait_web_job(web, job.json())
    assert done["status"] == "completed", done
    return done


def test_same_number_opens_distinct_pages_and_notes_survive_restart(tmp_path, offline_indexes):
    config = {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    root = tmp_path / "workspace"
    with TestClient(
        create_app(config, root, pipeline_factory=scripted), headers=WEB_HEADERS
    ) as web:
        pid = complete(web, "/api/papers", files={"file": ("test.pdf", two_pages())})["result"][
            "paper_id"
        ]
        complete(web, "/api/library/index")
        sid = web.post("/api/sessions").json()["id"]
        turn = complete(web, f"/api/sessions/{sid}/messages", json={"question": "Compare"})
        result = turn["result"]
        assert result["trace"]["status"] == "ok"
        assert len(result["references"]) == 1
        assert result["answer_html"].count('data-reference="1"') == 2
        ids = re.findall(r'data-citation="(\d+)"', result["answer_html"])
        assert ids == ["1", "2"]
        assert "chunk_id" not in json.dumps(result)
        assert "opening sentence" not in json.dumps(result)
        base = f"/api/papers/{pid}"
        reader = web.get(base + "/reader").json()
        lib = web.app.state.workspace.library
        chunks = load_chunks(lib.config.chunks_path)
        for pos, citation in enumerate(result["citations"], 1):
            assert citation["number"] == 1 and citation["id"] == pos
            assert citation["precision"] == "span"
            assert citation["document_version"] == reader["document_version"]
            assert citation["claim"].startswith("第一条" if pos == 1 else "第二条")
            (location,) = citation["locations"]
            assert location["page"] == pos
            chunk = chunks[pos - 1]
            assert lib.reference_locations(pid, [chunk]) == [location]
            assert lib.reference_pages(pid, [chunk]) == [pos]
            assert lib.reference_locations(pid, [{**chunk, "evidence_version": "wrong"}]) == []
            text = reader["pages"][pos - 1]["text"]
            quote = text[location["start"] : location["end"]]
            assert ("training" if pos == 1 else "evaluation") in quote
            anchor = {"page": pos, "start": location["start"], "quote": quote}
            source = {"job_id": turn["id"], "citation_id": pos}
            response = web.post(base + "/notes", json={"anchors": [anchor], "citation": source})
            assert response.status_code == 201, response.text
            source["citation_id"] = 3 - pos
            assert (
                web.post(
                    base + "/notes", json={"anchors": [anchor], "citation": source}
                ).status_code
                == 422
            )
        state = json.loads(web.app.state.workspace.store.session(sid)["state"])
        facts = state["research_memory"]["facts"]
        assert len(facts) == 2
        assert [f["source_spans"][0]["page"] for f in facts] == [1, 2]
        complete(web, "/api/library/index")
    with TestClient(
        create_app(config, root, pipeline_factory=scripted), headers=WEB_HEADERS
    ) as web:
        assert web.get(f"/api/sessions/{sid}").json()["turns"][0]["result"] == result
        notes = web.get(base + "/notes").json()
        assert len(notes) == 2
        for note in notes:
            pos = note["anchors"][0]["page"]
            assert note["claim"] == result["citations"][pos - 1]["claim"]
            assert note["citation"]["citation_id"] == pos
            assert note["document_version"] == reader["document_version"]
        # The excerpt still matches after a byte-level document change.
        path = Path(web.app.state.workspace.library.paper(pid)["original"])
        with path.open("ab") as file:
            file.write(b"\n")
        assert web.post(base + "/notes", json=notes[0]).status_code == 409
        assert web.delete(f"/api/sessions/{sid}").is_success
        assert web.get(base + "/notes").json() == notes


def library(tmp_path):
    root = tmp_path / "workspace"
    return Library(Store(root), root, RetrievalConfig(corpus_dir=tmp_path / "corpus"))


def add(workspace, name):
    path = workspace.root / name
    path.write_text(f"Evidence from {name} with reproducible text across index publications. " * 2)
    return workspace.import_file(path, name)["paper_id"]


def test_rollback_revalidates_the_previous_index_and_restores_coverage(tmp_path, offline_indexes):
    lib = library(tmp_path)
    one = add(lib, "one.txt")
    lib.rebuild()
    two = add(lib, "two.txt")
    lib.rebuild()
    restored = library(tmp_path)
    restored.rollback()
    assert {c["paper_id"] for c in load_chunks(restored.config.chunks_path)} == {one}
    assert restored.paper(one)["indexed"] and not restored.paper(two)["indexed"]
    assert Path(restored.paper(two)["original"]).is_file()
    restored.rollback()
    assert restored.paper(two)["indexed"]
    assert len(load_chunks(restored.config.chunks_path)) == 2


def test_rollback_cannot_swap_in_a_corrupted_snapshot(tmp_path, offline_indexes):
    lib = library(tmp_path)
    first = add(lib, "first.txt")
    lib.rebuild()
    with lib.indexes.reader() as pinned:
        second = add(lib, "second.txt")
        lib.rebuild()
        assert pinned != lib.config and index_status(pinned)["ready"]
    assert not pinned.corpus_dir.exists()
    active = lib.config
    backup = Path(lib.store.setting("previous_index"))
    (backup / "chunk_ids.json").write_text("[]")
    with pytest.raises(ValueError, match="校验"):
        lib.rollback()
    assert lib.config == active and index_status(active)["ready"]
    assert lib.paper(first)["indexed"] and lib.paper(second)["indexed"]


def test_stale_document_prevents_restore_and_does_not_gain_a_highlight(tmp_path, offline_indexes):
    lib = library(tmp_path)
    pid = add(lib, "original.txt")
    lib.rebuild()
    add(lib, "more.txt")
    lib.rebuild()
    active = lib.config
    path = Path(lib.paper(pid)["original"])
    moved = path.rename(path.with_suffix(".moved"))
    with pytest.raises(ValueError, match="原文"):
        lib.rollback()
    assert lib.config == active
    moved.rename(path)
    path.write_text("Changed, possibly unrelated content. " * 2)
    with pytest.raises(ValueError, match="变化"):
        lib.rollback()
    assert lib.config == active
    with pytest.raises(ValueError, match="变化"):
        lib.rebuild()
    lib.bootstrap()
    assert not lib.paper(pid)["indexed"]
    searcher = HybridSearcher(lib.config)
    assert not searcher.candidates("original", filters={"paper_ids": [pid]})
    assert all(c["paper_id"] != pid for c in searcher.chunks.values())
    assert next(p for p in lib.papers() if p["id"] == pid)["index_status"] == "stale"


def test_markdown_literals_do_not_steal_an_occurrence_from_the_same_paragraph():
    answer = "编号 [1] 和 `[1]`。条件甲 [p/a]。条件乙 [p/b] [p/c]。"
    audit = {
        "valid": True,
        "all_claims_covered": True,
        "action": "answer",
        "claims": [{"text": answer, "supported": True}],
    }
    bound = bind_answer(answer, audit)
    assert [c.chunk_ids for c in bound.citations] == [("a",), ("b", "c")]
    assert "条件甲" not in bound.citations[1].claim.text
    assert bound.citations[1].claim.sources == (("p", "b"), ("p", "c"))
    html = answer_html(bound.body, [{"number": 1}], bound.citations)
    assert html.count("data-reference=") == 2
    assert "编号 [1]" in html and "<code>[1]</code>" in html
    assert 'data-citation="2"' in html


def test_legacy_job_is_readable_without_reassigning_unversioned_locations(tmp_path):
    config = {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    root = tmp_path / "workspace"
    with TestClient(
        create_app(config, root, pipeline_factory=scripted), headers=WEB_HEADERS
    ) as web:
        store = web.app.state.workspace.store
        sid = store.create_session()["id"]
        job = store.add_job("chat", {"question": "Old"}, sid)
        original = {
            "answer_html": '<button data-reference="1">[1]</button>',
            "references": [{"number": 1, "paper_id": "p1", "locations": [{"page": 2}]}],
        }
        store.update_job(job, "completed", result=original)
        restored = web.get(f"/api/sessions/{sid}").json()["turns"][0]["result"]
        assert restored["references"][0]["precision"] == "paper"
        assert restored["answer_html"] == original["answer_html"]
        with store.connect() as db:
            saved = db.execute("SELECT result FROM jobs WHERE id=?", (job,)).fetchone()
            assert json.loads(saved[0]) == original


def test_identical_words_from_different_versions_keep_separate_provenance():
    memory = ResearchMemory(mode="compressed")
    text = "The exact same sentence [p/c]."
    generated = {
        "answer": text,
        "grounding_validation": {
            "valid": True,
            "action": "answer",
            "all_claims_covered": True,
            "claims": [{"text": text, "supported": True}],
        },
    }
    for version in ("first", "second"):
        item = {
            "paper_id": "p",
            "chunk_id": "c",
            "title": "Study",
            "text": text,
            "source_spans": [{"page": 1, "start": 0, "end": 23}],
            "document_version": version,
            "evidence_version": "source-" + version,
        }
        memory.update(
            user_message="Q", nlu={}, evidence=[item], citations=["c"], generated=generated
        )
    memory.compress()
    assert len(memory.verified_facts) == 2
    assert "source_spans" not in json.dumps(memory.context())
    assert "document_version" not in json.dumps(memory.context())
