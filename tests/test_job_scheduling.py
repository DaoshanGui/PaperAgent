"""Exercise real workers and the SQLite terminal state, using explicit synchronization."""

from threading import Event

import pytest
from fastapi.testclient import TestClient

from corpus.indexing import build_indexes
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from tests.support import WEB_HEADERS, wait_web_job
from tests.test_web import factory
from web.app import create_app


def workspace(tmp_path, timeouts=None, **overrides):
    config = {
        "model": "test",
        "retrieval": {"corpus_dir": str(tmp_path / "corpus")},
        "job_timeout_seconds": timeouts or {},
    }
    return TestClient(create_app(config, tmp_path / "web", **overrides), headers=WEB_HEADERS)


def send(client, sid, question="Explain the method"):
    response = client.post(f"/api/sessions/{sid}/messages", json={"question": question})
    assert response.status_code == 202
    return response.json()


def cancel(client, job):
    return client.post(f"/api/jobs/{job['id']}/cancel")


def test_active_index_serves_chat_while_staging_then_cancel(tmp_path, monkeypatch, offline_indexes):
    started, release = Event(), Event()
    seen = []

    def blocked(config, *, source):
        build_indexes(config, source=source)
        started.set()
        assert release.wait(10)

    def search(runtime):
        seen.extend(
            HybridSearcher(RetrievalConfig.from_mapping(runtime)).search("first", mode="hybrid")
        )
        return factory(runtime)

    with workspace(tmp_path, pipeline_factory=search) as client:
        ws = client.app.state.workspace
        for name in ("first", "second"):
            path = tmp_path / f"{name}.txt"
            path.write_text(f"The {name} paper contains verified evidence of its method.")
            ws.library.import_file(path, path.name)
            if name == "first":
                ws.library.rebuild()
        active = ws.library.config
        monkeypatch.setattr("web.library.build_indexes", blocked)
        job = client.post("/api/library/index").json()
        try:
            assert started.wait(5)
            sid = client.post("/api/sessions").json()["id"]
            assert wait_web_job(client, send(client, sid))["status"] == "completed"
            assert [r["title"] for r in seen] == ["first"]
            assert cancel(client, job).json()["status"] == "cancelled"
        finally:
            release.set()
    assert ws.library.config == active
    assert list((ws.root / "indexes").iterdir()) == [active.corpus_dir]
    assert ws.store.job(job["id"])["status"] == "cancelled"


@pytest.mark.parametrize("status", ["timed_out", "cancelled"])
def test_interrupted_generation_never_saves_a_turn(tmp_path, status):
    started, release = Event(), Event()

    def blocked(config):
        pipeline = factory(config)
        original = pipeline.run

        def run(*args):
            value = original(*args)
            started.set()
            assert release.wait(10)
            return value

        pipeline.run = run
        return pipeline

    with workspace(
        tmp_path, {"chat": 0.6 if status == "timed_out" else 0}, pipeline_factory=blocked
    ) as client:
        ws = client.app.state.workspace
        sid = client.post("/api/sessions").json()["id"]
        job = send(client, sid)
        try:
            assert started.wait(5)
            if status == "cancelled":
                assert cancel(client, job).json()["status"] == status
            assert wait_web_job(client, job)["status"] == status
            assert cancel(client, job).json()["status"] == status
            assert job["id"] not in ws.live_jobs
            stream = client.get(f"/api/jobs/{job['id']}/events").text
            assert "event: complete" in stream and status in stream and "answer_html" not in stream
        finally:
            release.set()
    assert not ws.store.load_session(sid).revision
    assert ws.store.job(job["id"])["status"] == status
    with ws.store.connect() as db:
        assert not db.execute("SELECT * FROM job_traces").fetchall()


def test_recovery_priority_and_queued_cancellation(tmp_path):
    order = []
    started, release = Event(), Event()

    def build():
        order.append("index")
        started.set()
        assert release.wait(10)
        return {}

    with workspace(tmp_path, index_builder=build) as client:
        ws = client.app.state.workspace
        ws.library.rollback = lambda: order.append("rollback") or {}
        first = client.post("/api/library/index").json()
        try:
            assert started.wait(5)
            second = client.post("/api/library/index").json()
            drop = client.post("/api/papers", files={"file": ("abc.txt", b"test")}).json()
            assert drop["status"] == "queued"
            assert cancel(client, drop).json()["status"] == "cancelled"
            recovery = client.post("/api/library/index/rollback").json()
        finally:
            release.set()
        for task in (first, recovery, second):
            assert wait_web_job(client, task)["status"] == "completed"
        assert cancel(client, first).json()["status"] == "completed"
        assert client.post("/api/jobs/missing/cancel").status_code == 404
    assert order == ["index", "rollback", "index"]
    assert not list(ws.root.glob("upload-*")) and not ws.library.papers()


def test_commit_gate_rejects_cancel_during_atomic_write(tmp_path, monkeypatch):
    started, release = Event(), Event()
    with workspace(tmp_path, pipeline_factory=factory) as client:
        ws = client.app.state.workspace
        original = ws.store.save_turn

        def save(*args):
            started.set()
            assert release.wait(10)
            return original(*args)

        monkeypatch.setattr(ws.store, "save_turn", save)
        sid = client.post("/api/sessions").json()["id"]
        job = send(client, sid)
        try:
            assert started.wait(5)
            assert cancel(client, job).status_code == 409
        finally:
            release.set()
        assert wait_web_job(client, job)["status"] == "completed"
        assert ws.store.load_session(sid).revision == 1


def test_delta_cursor_scoped_to_session_with_full_metrics(tmp_path):
    with workspace(tmp_path, pipeline_factory=factory) as client:
        sid = client.post("/api/sessions").json()["id"]
        other = client.post("/api/sessions").json()["id"]
        a = wait_web_job(client, send(client, sid))
        b = wait_web_job(client, send(client, sid, "Next question"))
        full = client.get(f"/api/sessions/{sid}").json()
        delta = client.get(f"/api/sessions/{sid}?after={a['id']}").json()
        assert full["turns"] == [a, b]
        assert delta == {**full, "turns": [b]}
        assert client.get(f"/api/sessions/{sid}?after={b['id']}").json()["turns"] == []
        assert client.get(f"/api/sessions/{other}?after={a['id']}").status_code == 404


def test_timeout_while_queued_removes_staged_file(tmp_path):
    started, release = Event(), Event()

    def blocked():
        started.set()
        assert release.wait(10)
        return {}

    with workspace(tmp_path, {"import": 0.15}, index_builder=blocked) as client:
        ws = client.app.state.workspace
        first = client.post("/api/library/index").json()
        try:
            assert started.wait(5)
            upload = client.post("/api/papers", files={"file": ("pending.txt", b"example")}).json()
            assert wait_web_job(client, upload)["status"] == "timed_out"
            response = client.get(f"/api/jobs/{upload['id']}/events?brief=true").text
            assert "timed_out" in response and '"result"' not in response
            assert not list(ws.root.glob("upload-*"))
        finally:
            release.set()
        assert wait_web_job(client, first)["status"] == "completed"
    assert not ws.library.papers()


def test_slow_active_job_remains_visible_across_many_cancellations(tmp_path):
    started, release = Event(), Event()

    def blocked():
        started.set()
        assert release.wait(10)
        return {}

    with workspace(tmp_path, index_builder=blocked) as client:
        first = client.post("/api/library/index").json()
        try:
            assert started.wait(5)
            for _ in range(21):
                job = client.post("/api/library/index").json()
                assert cancel(client, job).json()["status"] == "cancelled"
            jobs = client.get("/api/library/jobs").json()
            assert [j["id"] for j in jobs if j["status"] == "running"] == [first["id"]]
        finally:
            release.set()
