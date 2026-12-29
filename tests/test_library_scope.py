"""Offline workspace regression for personal organization and fixed paper selections."""

import json
import sqlite3
from dataclasses import asdict, replace
from threading import Event

import pytest
from fastapi.testclient import TestClient

from agent import AgentState
from pipeline.orchestrator import ResearchPipeline
from pipeline.trace import TurnTrace
from providers import AssistantTurn
from retrieval.hybrid_search import HybridSearcher
from tests.support import WEB_HEADERS, allow_guard, general_nlu, standard_client, supported_audit, wait_web_job
from web.app import create_app
from web.migrations import INITIAL, NORMALIZED, VERSION
from web.store import ScopeUnavailable, Store


def add(ws, pid, text):
    path = ws.root / (pid + ".md")
    path.write_text(f"# Paper {pid}\n\n{text}\n", encoding="utf-8")
    return ws.library.import_file(path, path.name, metadata={"paper_id": pid, "title": "Paper " + pid})


@pytest.fixture
def library(tmp_path, offline_indexes, monkeypatch):
    monkeypatch.setattr(
        "retrieval.hybrid_search.rerank",
        lambda query, rows, limit, **opts: [(cid, 1.0) for cid, _ in rows[:limit]],
    )
    config = {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    app = create_app(config, tmp_path / "workspace", pipeline_factory=lambda _: pytest.fail("unexpected model"))
    with TestClient(app, headers=WEB_HEADERS) as web:
        ws = app.state.workspace
        add(ws, "outside", "rank0 Confidential foil text about a method of training other agents.")
        ws.library.rebuild()
        add(ws, "alpha", "rank2 The training method uses a small but effective dataset.")
        add(ws, "beta", "rank4 The benchmark uses several methods for grounding answers.")
        ws.library.rebuild()
        add(ws, "pending", "This new study has not yet been included in the index.")
        yield web, ws


def scoped(web, *ids):
    response = web.post("/api/sessions", json={"paper_ids": list(ids)})
    assert response.status_code == 201, response.text
    assert response.json()["paper_ids"] == list(ids)
    return response.json()["id"]


def test_upgrade_v2_keeps_sessions_and_papers(tmp_path):
    with sqlite3.connect(tmp_path / "workspace.sqlite3") as db:
        db.executescript(INITIAL + NORMALIZED)
        db.execute("INSERT INTO sessions(id,title) VALUES('s','previous')")
        db.execute("""INSERT INTO papers(id,metadata,text,indexed) VALUES('p','{}','original',1)""")
        db.execute("PRAGMA user_version=2")
    for _ in range(2):
        store = Store(tmp_path)
        assert store.session_header("s") == {"id": "s", "title": "previous"}
        with store.connect() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == VERSION
            assert tuple(db.execute("SELECT text, indexed FROM papers").fetchone()) == ("original", 1)
            assert not db.execute("SELECT * FROM paper_organization").fetchall()


def test_personal_edits_are_independent_of_document_and_index(library):
    web, ws = library
    url = "/api/papers/alpha/organization"
    config = ws.library.config
    before = dict(ws.library.paper("alpha"))
    artifacts = {f: f.read_bytes() for f in config.corpus_dir.iterdir() if f.is_file()}
    assert web.patch(url, json={"favorite": True}).json() == {
        "id": "alpha", "favorite": True, "tags": [], "category": "",
    }
    data = web.patch(url, json={"category": "  阅读 ", "tags": ["  RAG ", "rag", "重读", "重读"]})
    assert data.json() == {"id": "alpha", "favorite": True, "tags": ["RAG", "重读"], "category": "阅读"}
    assert dict(ws.library.paper("alpha")) == before
    assert config == ws.library.config
    assert {f: f.read_bytes() for f in artifacts} == artifacts
    assert web.get("/api/library/jobs").json() == []
    assert web.patch("/api/papers/missing/organization", json={"favorite": True}).status_code == 404
    ws.library.rollback()
    rows = {r["id"]: r for r in web.get("/api/papers").json()}
    assert rows["alpha"]["index_status"] == "pending"
    assert not rows["outside"]["favorite"]
    assert rows["alpha"].items() >= data.json().items()
    ws.library.rebuild()
    with TestClient(create_app(ws.config, ws.root), headers=WEB_HEADERS) as other:
        row = next(p for p in other.get("/api/papers").json() if p["id"] == "alpha")
        assert row.items() >= data.json().items()
        assert row["indexed"]
        assert other.patch(url, json={"category": "", "tags": []}).json()["favorite"]


def test_edits_are_strict_and_atomic(library):
    web, ws = library
    for body in (
        {}, {"tags": None}, {"tags": [" "]}, {"tags": ["x,y"]}, {"tags": ["x" * 33]},
        {"tags": ["x"] * 21}, {"category": "x" * 49}, {"category": None},
        {"favorite": 1}, {"favorite": "false"}, {"favorite": True, "indexed": False},
    ):
        assert web.patch("/api/papers/alpha/organization", json=body).status_code == 422, body
    with ws.store.connect() as db:
        assert not db.execute("SELECT * FROM paper_organization").fetchall()


@pytest.mark.parametrize("mode", ["dense", "hybrid", "hybrid_rerank", "evidence_rerank"])
def test_selection_precedes_top_k_and_intersects_tool_filters(library, mode):
    _, ws = library
    config = ws.library.config
    all_papers = HybridSearcher(config)
    index = HybridSearcher(config, paper_ids=frozenset({"alpha", "beta"}))
    hidden = next(c for c in all_papers.chunks.values() if c["paper_id"] == "outside")
    assert all_papers.search("rank0", top_k=1, mode="dense")[0]["paper_id"] == "outside"
    assert {p["paper_id"] for p in index.catalogue([])} == {"alpha", "beta"}
    assert {p["paper_id"] for p in index.search("method", mode=mode)} == {"alpha", "beta"}
    assert not index.search("training", filters={"paper_ids": ["outside"]}, mode=mode)
    assert not index.search("method", filters={"sections": ["missing"]}, mode=mode)
    assert index.search("rank0", 1, filters={"paper_ids": ["outside", "beta"]}, mode=mode)[0]["paper_id"] == "beta"
    assert index.passages(hidden["chunk_id"], 10) == []
    assert index.retrieve(hidden["chunk_id"]) is None
    assert not index.rerank_candidates("method", [hidden])
    assert not HybridSearcher(config, paper_ids=frozenset()).search("method", mode=mode)
    blocked = HybridSearcher(replace(config, excluded_paper_ids=("alpha",)), index.paper_ids)
    assert {p["paper_id"] for p in blocked.search("method", mode=mode)} == {"beta"}
    assert hidden["chunk_id"] in all_papers.chunks


def test_scoped_session_rejects_invalid_or_changed_ids_and_online_access(library):
    web, ws = library
    for ids in ([], None, [" "], [True], "alpha", ["alpha", "alpha"]):
        assert web.post("/api/sessions", json={"paper_ids": ids}).status_code == 422
    for ids in (["missing"], ["alpha", "pending"]):
        assert web.post("/api/sessions", json={"paper_ids": ids}).status_code == 409
    ordinary = web.post("/api/sessions").json()["id"]
    sid = scoped(web, "alpha", "beta")
    for target, fields in [
        (ordinary, {"paper_ids": ["alpha"]}),
        (sid, {"paper_ids": ["beta"]}),
        (sid, {"online_enabled": True}),
    ]:
        response = web.post(f"/api/sessions/{target}/messages", json={"question": "method", **fields})
        assert response.status_code == 409
    ws.library.indexes.stale.add("beta")
    assert web.post(f"/api/sessions/{sid}/messages", json={"question": "compare"}).status_code == 409
    assert not ws.store.jobs(sid)
    assert not ws.store.jobs(ordinary)


def test_queued_selection_must_still_exist_in_pinned_index(library):
    web, ws = library
    sid = scoped(web, "outside", "alpha")
    release = Event()
    block = ws.executor.submit(release.wait, 10)
    try:
        response = web.post(f"/api/sessions/{sid}/messages", json={"question": "method"})
        assert response.status_code == 202
        ws.library.rollback()
    finally:
        release.set()
        block.result()
    job = wait_web_job(web, response.json())
    assert job["status"] == "error" and "重新选择论文" in job["error"]
    assert not ws.store.load_session(sid).state["messages"]
    assert web.get(f"/api/sessions/{sid}").json()["paper_ids"] == ["outside", "alpha"]


def test_corrupt_scope_is_readable_but_never_global(library):
    web, ws = library
    sid = scoped(web, "alpha")
    for encoded in ("invalid", "[]", "null", '{"id":"outside"}', '["alpha", "alpha"]'):
        with ws.store.connect() as db:
            db.execute("UPDATE sessions SET paper_ids=? WHERE id=?", (encoded, sid))
        assert web.get(f"/api/sessions/{sid}").json()["paper_ids"] == []
        assert "invalid_paper_scope" in ws.store.check_session(sid)
        assert web.post(f"/api/sessions/{sid}/messages", json={"question": "method"}).status_code == 409
    assert web.delete(f"/api/sessions/{sid}").status_code == 200


def test_scope_rechecks_snapshot_if_an_index_file_changes(library):
    _, ws = library
    indexes = ws.library.indexes
    with indexes.reader() as pinned:
        indexes.require_scope(["alpha"], pinned=pinned)
        indexes.require_scope(["beta"], pinned=pinned)
        pinned.dense_ids_path.write_text("[]", encoding="utf-8")
        with pytest.raises(ScopeUnavailable):
            indexes.require_scope(["alpha"], pinned=pinned)


def test_scoped_web_session_reopens_with_only_selected_evidence(library):
    web, ws = library
    sid = scoped(web, "alpha")
    url = f"/api/sessions/{sid}/messages"
    web.patch("/api/papers/alpha/organization", json={"tags": ["PrivateTag"], "category": "PrivateGroup"})
    prompts = []

    def factory(config):
        assert config["paper_scope"] == ["alpha"] and not config["online_enabled"]
        first = not prompts
        client = standard_client(NLU=json.dumps(general_nlu("method", "new_search" if first else "follow_up")))
        pipeline = ResearchPipeline(config, strategy="legacy", client=client)
        [row] = pipeline.searcher.chunks.values()
        answer = f"The training method uses a small dataset [alpha/{row['chunk_id']}]"
        client.values.update(Generate=[answer], Grounding=[supported_audit(answer)])
        run = client.complete

        def complete(stage, prompt):
            prompts.append((stage, prompt))
            return run(stage, prompt)

        client.complete = complete
        return pipeline

    ws.pipeline_factory = factory

    def ask(active):
        assert active.get("/api/sessions").json()[0]["paper_ids"] == ["alpha"]
        response = active.post(url, json={"question": "method"})
        assert response.status_code == 202
        job = wait_web_job(active, response.json())
        assert job["status"] == "completed", job
        assert job["result"]["action"] == "answer"
        assert {r["paper_id"] for r in job["result"]["references"]} == {"alpha"}
        assert {r["paper_id"] for r in job["result"]["citations"]} == {"alpha"}

    ask(web)
    with TestClient(create_app(ws.config, ws.root, pipeline_factory=factory), headers=WEB_HEADERS) as reopened:
        ask(reopened)
    assert [s for s, _ in prompts] == ["Guardrails", "NLU", "Reflect", "Generate", "Grounding"] * 2
    assert not any(t in str(prompts) for t in ("Confidential foil", "PrivateTag", "PrivateGroup", "Paper beta"))


def test_scoped_pipeline_cannot_discover_on_web_or_import(library):
    _, ws = library
    client = standard_client(Guardrails=json.dumps(allow_guard(search_source="web", import_requested=True)))
    pipeline = ResearchPipeline(
        {**ws.config, "paper_scope": ["alpha"], "online_enabled": True},
        strategy="legacy", client=client, paper_importer=lambda *_: pytest.fail("unexpected import"),
    )
    result = pipeline.run("import this paper", AgentState())
    assert result.action == "unsupported"
    assert not result.evidence
    assert "所选论文" in result.answer


def test_model_tool_requests_cannot_expand_the_session(library, monkeypatch):
    _, ws = library
    config = ws.library.config
    pipeline = ResearchPipeline.build(
        {**ws.config, "retrieval": asdict(config), "paper_scope": ["alpha", "beta"]}
    )
    all_rows = {r["paper_id"]: r for r in HybridSearcher(config).chunks.values()}
    outside = all_rows["outside"]["chunk_id"]
    inside = all_rows["alpha"]["chunk_id"]
    observed = []

    def stream(**request):
        replies = [m["content"] for m in request["messages"] if m["role"] == "tool"]
        if not replies:
            yield AssistantTurn("", [
                {"id": "read", "name": "retrieve_chunk", "input": {"chunk_id": outside}},
                {"id": "search", "name": "search_papers", "input": {
                    "mode": "dense", "query": "rank0", "filters": {"paper_ids": ["outside"]},
                }},
                {"id": "mixed", "name": "search_papers", "input": {
                    "mode": "dense", "query": "rank0", "filters": {"paper_ids": ["outside", "alpha"]},
                }},
            ], 10, 3)
        else:
            observed.extend(replies)
            yield AssistantTurn(json.dumps({
                "action": "answer", "reason": "supported",
                "missing_information": "", "evidence_ids": [inside],
            }), [], 10, 3)

    monkeypatch.setattr("pipeline.client.stream", stream)
    trace = TurnTrace(0, "method")
    result = pipeline.evidence_loop.run(
        {"standalone_query": "method", "intent": "new_search"}, {}, [], trace, pipeline._emit
    )
    assert len(observed) == 3
    assert observed[0].startswith("Error:")
    assert not json.loads(observed[1])["passages"]
    assert [r["paper_id"] for r in json.loads(observed[2])["passages"]] == ["alpha"]
    assert "Confidential foil" not in str(observed)
    assert [r["chunk_id"] for r in result.evidence] == [inside]
