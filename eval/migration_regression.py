"""Exercise an upgrade and a cold restore in disposable copies of a pre-refactor workspace."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def snapshot(store):
    (session,) = store.sessions()
    sid = session["id"]
    state = json.loads(store.session(sid)["state"])
    with store.connect() as db:
        notes = [dict(r) for r in db.execute("SELECT * FROM paper_notes")]
        papers = [dict(r) for r in db.execute("SELECT * FROM papers")]
        jobs = [dict(r) for r in db.execute("SELECT * FROM jobs ORDER BY rowid")]
        traces = [r[0] for r in db.execute("SELECT job_id FROM job_traces ORDER BY job_id")]
    return {
        "session": session,
        "jobs": jobs,
        "public_jobs": store.jobs(sid),
        "profile": store.profile(),
        "notes": notes,
        "papers": papers,
        "traces": traces,
        "state": {
            k: state[k]
            for k in (
                "messages",
                "citations",
                "turn_count",
                "total_input_tokens",
                "total_output_tokens",
                "memory_mode",
                "research_memory",
            )
        },
    }


def legacy(create):
    """Only called in an isolated Python process using the old app and its own test fixtures."""
    from pipeline.orchestrator import ResearchPipeline
    from tests.support import FakeSearcher, standard_client
    from web.app import Workspace
    from web.streaming import LiveJob

    def build(config):
        return ResearchPipeline(config, client=standard_client(), searcher=FakeSearcher())

    root = Path.cwd()
    workspace = Workspace(
        {"retrieval": {"corpus_dir": str(root / "corpus")}}, root, pipeline_factory=build
    )
    store = workspace.store
    try:
        if create:
            sid = store.create_session()["id"]
            for turn in range(4):
                question = f"Explain the method, turn {turn + 1}"
                job = store.add_job("chat", {"question": question}, sid)
                workspace.live_jobs[job] = LiveJob()
                workspace.chat(job, sid, question)
                workspace.live_jobs.pop(job).finish()
                if store.job(job)["result"]["action"] != "answer":
                    raise ValueError("Legacy fixture did not answer")
            with store.connect() as db:
                db.execute("INSERT INTO papers(id,metadata,text) VALUES ('p1','{}','body')")
                db.execute("INSERT INTO paper_notes VALUES ('n','p1','[]','claim','note')")
                db.execute(
                    "INSERT INTO profile_fields(field,value,quote,revision) VALUES ('preference','brief','','v1')"
                )
        print(json.dumps(snapshot(store)))
    finally:
        workspace.executor.shutdown()


def old_app(checkout, folder, *, create=False):
    # Never import the two versions of web.store into the same Python interpreter.
    code = (
        "import runpy, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "runpy.run_path(sys.argv[2])['legacy'](sys.argv[3] == 'create')"
    )
    output = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(checkout.resolve()),
            str(Path(__file__).resolve()),
            "create" if create else "read",
        ],
        cwd=folder,
        text=True,
    )
    return json.loads(output)


def check(checkout):
    from agent import AgentState
    from pipeline.orchestrator import ResearchPipeline
    from tests.support import FakeSearcher, standard_client
    from web.check_sessions import inspect_workspace
    from web.migrations import upgrade_sessions
    from web.store import Store

    with TemporaryDirectory() as temp:
        folder = Path(temp)
        original = folder / "original"
        original.mkdir()
        before = old_app(checkout, original, create=True)
        if (
            inspect_workspace(original)["version"] != 0
            or not before["state"]["research_memory"]["facts"]
        ):
            raise ValueError("Expected an unversioned workspace with sourced facts")
        backup = shutil.copytree(original, folder / "backup")
        live = shutil.copytree(original, folder / "upgrade")

        class Interrupted(Exception):
            pass

        def interrupt(db):
            upgrade_sessions(db)
            raise Interrupted

        with patch("web.migrations.upgrade_sessions", interrupt):
            try:
                Store(live)
            except Interrupted:
                pass
            else:
                raise ValueError("Fault injection missed migration")
        if inspect_workspace(live)["version"] != 0 or old_app(checkout, live) != before:
            raise ValueError("Partial migration survived a failure")

        # The reader must label old merged references at paper precision.
        # Compare the underlying job rows byte-for-byte as a separate invariant.
        expected = json.loads(json.dumps(before))
        for job in expected["public_jobs"]:
            (ref,) = job["result"]["references"]
            ref["precision"] = "paper"
        store = Store(live)
        for opened in (store, Store(live)):
            upgraded = snapshot(opened)
            changed = [key for key in expected if expected[key] != upgraded[key]]
            if changed or inspect_workspace(live)["issues"]:
                raise ValueError(f"Migration changed historical data: {changed}")
        sid = before["session"]["id"]
        saved = store.load_session(sid)
        state = AgentState(**saved.state)
        job = store.add_job("chat", {"question": "method"}, sid)
        pipeline = ResearchPipeline(
            strategy="legacy", client=standard_client(), searcher=FakeSearcher()
        )
        result = pipeline.run("method", state)
        store.save_turn(saved, job, state, result.trace, {"answer_html": result.answer})
        continued = inspect_workspace(live)
        if (
            result.trace.status != "ok"
            or result.action != "answer"
            or continued["issues"]
            or continued["messages"] != 10
            or continued["job_traces"] != 5
        ):
            raise ValueError("Unable to resume after migration")

        # Rollback restores the entire stopped workspace. Never run old code on the upgraded DB.
        restored = shutil.copytree(backup, folder / "restored")
        if inspect_workspace(restored)["version"] != 0 or old_app(checkout, restored) != before:
            raise ValueError("Old client could not reopen the restored backup")
        return {
            "old_version": 0,
            "verified": sorted(before),
            "interrupted_rollback": True,
            "legacy_reference_precision": "paper",
            "old_client_reopened_backup": True,
            "continued": continued,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    print(json.dumps(check(parser.parse_args().source_root), indent=2))


if __name__ == "__main__":
    main()
