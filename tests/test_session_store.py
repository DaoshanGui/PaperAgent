"""Real SQLite workspaces, including the unversioned schema shipped before session migration."""

import json
import sqlite3

import pytest

from agent import AgentState
from pipeline.orchestrator import ResearchPipeline
from tests.support import FakeSearcher, standard_client
from web.migrations import VERSION
from web.store import Store, dumps


def turn(store, sid, question="method", *, previous=None, job_id=None):
    saved = previous or store.load_session(sid)
    job = job_id or store.add_job("chat", {"question": question}, sid)
    state = AgentState(**saved.state)
    result = ResearchPipeline(
        strategy="legacy", client=standard_client(), searcher=FakeSearcher()
    ).run(question, state)
    store.save_turn(saved, job, state, result.trace, {"answer_html": result.answer})
    return job


def old_workspace(root):
    history = [
        {"role": "user", "content": "private old question"},
        {"role": "assistant", "content": "private old reply"},
    ]
    original = {
        "messages": history,
        "turn_count": 1,
        "total_input_tokens": 777,
        "memory_mode": "on",
        "research_memory": {
            "schema_version": 1,
            "entities": ["original"],
            "verified_facts": [{"excerpt": "old excerpt", "paper_id": "p1", "chunk_id": "c1"}],
        },
    }
    with sqlite3.connect(root / "workspace.sqlite3") as db:
        db.execute(
            "CREATE TABLE sessions(id TEXT PRIMARY KEY,title TEXT,state TEXT,created_at TEXT)"
        )
        db.execute("INSERT INTO sessions VALUES ('sid','title',?, 'old')", (dumps(original),))
    return original


def test_legacy_upgrade_is_idempotent_and_keeps_profile_and_notes(tmp_path):
    original = old_workspace(tmp_path)
    store = Store(tmp_path)
    with store.connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == VERSION
        assert "private old" not in db.execute("SELECT state FROM sessions").fetchone()[0]
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM research_facts").fetchone()[0] == 0
        db.execute("INSERT INTO papers(id,metadata,text) VALUES ('p1','{}','text')")
        db.execute("INSERT INTO paper_notes VALUES ('n','p1','[]','note','comment')")
        db.execute(
            "INSERT INTO profile_fields(field,value,quote,revision) VALUES ('preference','concise','','v1')"
        )
    store = Store(tmp_path)
    before = json.loads(store.session("sid")["state"])
    assert before["messages"] == original["messages"] and before["total_input_tokens"] == 777
    assert before["research_memory"]["schema_version"] == 2
    assert before["research_memory"]["facts"][0]["kind"] == "legacy_excerpt"
    job = turn(store, "sid")
    assert store.job(job)["status"] == "completed"
    assert Store(tmp_path).check_session("sid") == []
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 4
        assert db.execute("SELECT claim FROM paper_notes").fetchone()[0] == "note"
    assert store.profile()["fields"]["preference"]["value"] == "concise"


def test_future_schema_rejected_and_transactional_upgrade(tmp_path, monkeypatch):
    original = old_workspace(tmp_path)
    import web.migrations as migrations

    original_upgrade = migrations.upgrade_sessions

    def fail(db):
        original_upgrade(db)
        raise RuntimeError("interrupt after migration")

    monkeypatch.setattr(migrations, "upgrade_sessions", fail)
    with pytest.raises(RuntimeError, match="interrupt"):
        Store(tmp_path)
    with sqlite3.connect(tmp_path / "workspace.sqlite3") as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert json.loads(db.execute("SELECT state FROM sessions").fetchone()[0]) == original
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='messages'").fetchone()
        db.execute("PRAGMA user_version=99")
    with pytest.raises(ValueError, match="version"):
        Store(tmp_path)


def test_traces_reference_only_the_recent_window_and_sql_keeps_one_copy(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()["id"]
    for i in range(6):
        job = turn(store, sid, f"unique history {i}")
    with store.connect() as db:
        raw = db.execute("SELECT trace FROM job_traces WHERE job_id=?", (job,)).fetchone()[0]
        trace = json.loads(raw)
        assert "unique history 4" not in raw
        assert trace["message_ids"] == [11, 12]
        nlu = next(s for s in trace["stages"] if s["stage"] == "NLU")
        assert nlu["input"]["history_message_ids"] == list(range(5, 11))
        assert db.execute("SELECT count(*) FROM research_facts").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM memory_snapshots").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 12
    assert len(store.load_session(sid).state["messages"]) == 6
    assert len(json.loads(store.session(sid)["state"])["messages"]) == 12
    assert store.check_session(sid) == []


def test_corrupt_snapshot_recovers_previous_without_losing_messages(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()["id"]
    turn(store, sid)
    turn(store, sid)
    with store.connect() as db:
        db.execute("UPDATE memory_snapshots SET payload='private broken' WHERE revision=2")
    assert store.check_session(sid)
    saved = Store(tmp_path).load_session(sid)
    assert saved.state["research_memory"]["facts"][0]["last_used_turn"] == 1
    assert saved.state["turn_count"] == 2 and len(saved.state["messages"]) == 4
    job = turn(store, sid)
    with store.connect() as db:
        trace = db.execute("SELECT trace FROM job_traces WHERE job_id=?", (job,)).fetchone()[0]
        assert "private broken" not in trace
        assert json.loads(trace)["status"] == "degraded"
        assert db.execute("SELECT payload FROM damaged_snapshots").fetchone()[0] == "private broken"
    assert len(store.load_session(sid).state["messages"]) == 6
    assert store.check_session(sid) == []


def test_stale_or_cross_session_writes_do_not_commit_a_partial_turn(tmp_path):
    store = Store(tmp_path)
    sid, other = (store.create_session()["id"] for _ in range(2))
    stale = store.load_session(sid)
    turn(store, sid)
    with pytest.raises(ValueError):
        turn(store, sid, previous=stale)
    wrong = store.add_job("chat", {"question": "method"}, other)
    with pytest.raises(ValueError):
        turn(store, sid, job_id=wrong)
    assert store.job(wrong)["status"] == "queued"
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM job_traces").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM memory_snapshots").fetchone()[0] == 1


def test_missing_messages_block_append_and_corrupt_records_are_reported(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()["id"]
    turn(store, sid)
    with store.connect() as db:
        db.execute("DELETE FROM messages WHERE session_id=? AND message_id=1", (sid,))
    assert store.check_session(sid)
    with pytest.raises(ValueError, match="message"):
        store.load_session(sid)


def test_corruption_of_shared_fact_does_not_forge_a_verified_claim(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()["id"]
    turn(store, sid)
    turn(store, sid)
    with store.connect() as db:
        db.execute("UPDATE research_facts SET payload='altered'")
    assert "invalid_fact" in store.check_session(sid)
    saved = store.load_session(sid)
    assert saved.state["memory_recovery"] == "empty"
    assert saved.state["research_memory"] == {}
    turn(store, sid)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM damaged_snapshots").fetchone()[0] == 2
        assert db.execute("SELECT payload FROM damaged_facts").fetchone()[0] == "altered"
    assert not store.check_session(sid)
    assert store.load_session(sid).state["research_memory"]["facts"][0]["created_turn"] == 3


def test_semantic_compression_keeps_original_sources_and_summary_after_restart(tmp_path):
    from pipeline.memory_compression import SemanticMemoryCompressor
    from tests.test_memory_compression import CompressClient, memory
    from web.check_sessions import inspect_workspace
    from web.session_store import persist

    store = Store(tmp_path)
    sid = store.create_session()["id"]
    value = memory()

    def store_value():
        loaded = store.load_session(sid)
        with store.connect() as db:
            persist(db, loaded, {**loaded.state, "research_memory": value.to_dict()})

    store_value()
    assert SemanticMemoryCompressor(CompressClient()).run(value, turn_number=12)
    store_value()
    restored = Store(tmp_path).load_session(sid).state["research_memory"]
    assert (
        restored == value.to_dict() and "only under condition X" in restored["summary"][0]["text"]
    )
    check = inspect_workspace(tmp_path)
    assert check["research_facts"] == 6 and check["memory_snapshots"] == 2 and not check["issues"]


def test_check_is_read_only_flags_dangling_links_and_does_not_leak_content(tmp_path):
    from web.check_sessions import inspect_workspace

    with pytest.raises(sqlite3.OperationalError):
        inspect_workspace(tmp_path)
    assert not (tmp_path / "workspace.sqlite3").exists()
    store = Store(tmp_path)
    sid = store.create_session()["id"]
    job = turn(store, sid, "private question")
    with store.connect() as db:
        trace = json.loads(db.execute("SELECT trace FROM job_traces").fetchone()[0])
        trace["message_ids"] = [1, 200]
        db.execute("UPDATE job_traces SET trace=?", (dumps(trace),))
    report = inspect_workspace(tmp_path)
    assert "private question" not in dumps(report)
    assert report["issues"] == [f"{sid}:invalid_trace:{job}"]
    assert inspect_workspace(tmp_path) == report


def test_migration_relinks_legacy_trace_and_preserves_existing_user_assets(tmp_path):
    from pipeline.trace import TurnTrace
    from web.check_sessions import inspect_workspace
    from web.migrations import INITIAL

    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"content {i}"}
        for i in range(20)
    ]
    trace = TurnTrace(9, "content 18")
    trace.record(
        "NLU", {"history": messages[:18], "memory": {"facts": [{"text": "private archive"}]}}, {}, 1
    )
    trace.record("Generate", {}, {"display_answer": "content 19"}, 1)
    trace.finish()
    with sqlite3.connect(tmp_path / "workspace.sqlite3") as db:
        db.executescript(INITIAL)
        db.execute(
            "INSERT INTO sessions(id,title,state) VALUES ('s','old',?)",
            (dumps({"messages": messages, "turn_count": 10}),),
        )
        db.execute(
            "INSERT INTO jobs(id,kind,session_id,status,input,result) VALUES ('j','chat','s','completed','{}','{}')"
        )
        db.execute("INSERT INTO job_traces(job_id,trace) VALUES ('j',?)", (dumps(trace.to_dict()),))
        db.execute("INSERT INTO papers(id,metadata,text) VALUES ('p','{}','text')")
        db.execute("INSERT INTO paper_notes VALUES ('n','p','[]','claim','comment')")
        db.execute("INSERT INTO note_sources VALUES ('n','j',1,'v1')")
        db.execute(
            "INSERT INTO profile_fields(field,value,quote,revision) VALUES ('preference','old preference','','rev')"
        )
        db.execute("INSERT INTO reading_links VALUES ('rev','p',1,0,'hash','model','{}')")
    assert inspect_workspace(tmp_path)["version"] == 0
    store = Store(tmp_path)
    assert not inspect_workspace(tmp_path)["issues"]
    assert json.loads(store.session("s")["state"])["messages"] == messages
    with store.connect() as db:
        stored = db.execute("SELECT trace FROM job_traces").fetchone()[0]
        assert "private archive" not in stored and "content 6" not in stored
        assert json.loads(stored)["message_ids"] == [19, 20]
        assert db.execute("SELECT value FROM profile_fields").fetchone()[0] == "old preference"
        db.execute("DELETE FROM jobs")
        db.execute("DELETE FROM sessions")
        for table in ("messages", "memory_snapshots", "job_traces"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        for table in ("paper_notes", "note_sources", "profile_fields", "reading_links"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1


def test_corrupt_outer_session_still_displays_history_and_blocks_replacement(tmp_path):
    from fastapi.testclient import TestClient

    from tests.support import WEB_HEADERS
    from web.app import create_app

    app = create_app(
        {"retrieval": {"corpus_dir": str(tmp_path / "corpus")}},
        tmp_path / "db",
        pipeline_factory=lambda _: None,
    )
    with TestClient(app, headers=WEB_HEADERS) as client:
        store = app.state.workspace.store
        sid = store.create_session()["id"]
        turn(store, sid)
        with store.connect() as db:
            db.execute("UPDATE sessions SET state='broken data'")
        url = f"/api/sessions/{sid}"
        data = client.get(url).json()
        assert data["turns"][0]["question"] == "method"
        assert data["metrics"]["context"]["recovery"] == "blocked"
        assert client.post(url + "/messages", json={"question": "retry"}).status_code == 409
        with store.connect() as db:
            assert db.execute("SELECT state FROM sessions").fetchone()[0] == "broken data"


def test_session_replay_short_smoke():
    from eval.session_growth import replay

    report = replay((8, 40))
    assert report["40"]["first_fact_recalled"]
    assert report["40"]["facts_with_sources"] == 20
    assert report["40"]["inventory"]["issues"] == []


def test_profile_only_turn_keeps_unreadable_memory_and_does_not_fabricate_messages(tmp_path):
    from fastapi.testclient import TestClient

    from tests.support import WEB_HEADERS, wait_web_job
    from web.app import create_app

    app = create_app(
        {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}, tmp_path / "db"
    )
    with TestClient(app, headers=WEB_HEADERS) as client:
        store = app.state.workspace.store
        sid = store.create_session()["id"]
        original = {"schema_version": 222, "private": "old"}
        with store.connect() as db:
            db.execute("UPDATE sessions SET state=?", (dumps({"research_memory": original}),))
        job = wait_web_job(
            client,
            client.post(
                f"/api/sessions/{sid}/messages", json={"question": "以后回答简短一点"}
            ).json(),
        )
        assert job["status"] == "completed" and "private" not in dumps(job)
        saved = store.load_session(sid).state
        assert saved["unreadable_research_memory"] == original and not saved["messages"]
        assert "简短" in store.profile()["fields"]["preference"]["value"]


def test_failure_at_last_insert_rolls_back_message_snapshot_and_job(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()["id"]
    job = store.add_job("chat", {"question": "method"}, sid)
    with store.connect() as db:
        db.execute(
            "CREATE TRIGGER fail_trace BEFORE INSERT ON job_traces BEGIN SELECT RAISE(ABORT, 'simulated disk error'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        turn(store, sid, job_id=job)
    assert store.job(job)["status"] == "queued"
    assert store.load_session(sid).revision == 0
    with store.connect() as db:
        for table in ("messages", "memory_snapshots", "research_facts", "job_traces"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
