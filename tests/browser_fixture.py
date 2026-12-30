"""Serve a temporary real PaperAgent workspace to headless Chromium, with no external APIs."""

import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pymupdf
import pytest
import uvicorn

from providers import AssistantTurn, TextChunk
from retrieval.chunking import load_chunks
from tests.conftest import offline_indexes
from tests.support import standard_client, supported_audit
from tests.test_provenance import two_pages
from web.app import create_app


def long_pdf():
    with pymupdf.open() as doc:
        for n in range(1, 101):
            page = doc.new_page(height=842 if n % 2 else 704)
            for line in range(6):
                page.insert_text(
                    (24, 60 + line * 58),
                    f"Long report page {n} line {line}. The experiment evaluates ranking quality.",
                )
        return doc.tobytes()


def prepare(root, patch, *, planned=False):
    offline_indexes.__wrapped__(patch)
    patch.setattr("web.app.has_api_key", lambda _: True)
    config = {
        "model": "fixture",
        "retrieval": {"corpus_dir": str(root / "corpus")},
        "evidence_strategy": "planned" if planned else "tools",
    }
    app = create_app(config, root / "data")
    release = threading.Event()
    calls = []

    @app.post("/_fixture/comparison")
    def comparison():
        from tests.test_research import example

        job, _, _ = example(ws, scope=None)
        return {"job": job}

    @app.post("/_fixture/history")
    def history():
        sid = ws.store.create_session()["id"]
        with ws.store.connect() as db:
            db.execute("UPDATE sessions SET title='ﬂow ＲＡＧ history' WHERE id=?", (sid,))
            db.executemany(
                """INSERT INTO jobs(id,kind,session_id,status,input,error)
                   VALUES(?,'chat',?,'error',?,'fixture')""",
                ((f"history-{i}",sid,json.dumps({"question":str(i)})) for i in range(83)),
            )
        return {"id":sid}

    @app.get("/_fixture/usage")
    def usage():
        return list(calls)

    @app.post("/_fixture/continue")
    def resume():
        release.set()
        return {"ok": True}

    ws = app.state.workspace
    path = root / "two.pdf"
    path.write_bytes(two_pages())
    ws.library.import_file(path, "sample.pdf")
    ws.library.rebuild()
    ws.library.rebuild()
    chunks = load_chunks(ws.library.config.chunks_path)
    first, second = (f"[{r['paper_id']} / {r['chunk_id']}]" for r in chunks)
    if planned:
        first, second = "[S2]", "[S4]"
    answer = f"第一条结论 {first}。\n\n第二条结论 {second}。"
    audit = json.loads(supported_audit(answer))
    if planned:
        for claim in audit["claims"]:
            claim["task_ids"] = ["1"]

    def transport(system, messages, **kwargs):
        payload = json.dumps([system, messages], ensure_ascii=False)
        calls.append(len(payload))
        if "Collect evidence" in system:
            if not any(m["role"] == "tool" for m in messages):
                yield AssistantTurn(
                    "",
                    [
                        {
                            "name": "search_papers",
                            "id": "fixture",
                            "input": {"mode": "dense", "query": "training and evaluation"},
                        }
                    ],
                    20,
                    3,
                )
            else:
                assert len(json.loads(messages[-1]["content"])["passages"]) == 2
                yield AssistantTurn(
                    json.dumps(
                        {
                            "action": "answer",
                            "evidence_ids": [r["chunk_id"] for r in chunks],
                            "reason": "two pages",
                            "missing_information": "",
                        }
                    ),
                    [],
                    20,
                    3,
                )
        else:
            stage = system.split("Execute only the ")[1].split(" contract")[0]
            model = standard_client(Generate=answer, Grounding=json.dumps(audit))
            value = model.complete(stage, messages[0]["content"])
            if stage == "Generate":
                yield TextChunk(value)
            if stage == "Grounding":
                assert release.wait(15), "Browser did not inspect the draft"
                release.clear()
            yield AssistantTurn(value, [], 20, 3)

    patch.setattr("pipeline.client.stream", transport)
    ws.store.create_session()

    large = root / "long.pdf"
    large.write_bytes(long_pdf())
    ws.library.import_file(large, "Long report.pdf")
    return app


def main():
    with (
        tempfile.TemporaryDirectory() as d,
        pytest.MonkeyPatch.context() as patch,
        socket.socket() as sock,
    ):
        app = prepare(Path(d), patch, planned="--planned" in sys.argv[1:])
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws="none"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            else:
                raise RuntimeError("Local fixture did not start")
            script = Path(__file__).with_name(
                "suite.cjs" if "--suite" in sys.argv else "browser.cjs"
            )
            subprocess.run(["node", str(script), url, *sys.argv[1:]], check=True, timeout=100)
        finally:
            server.should_exit = True
            thread.join(15)


if __name__ == "__main__":
    main()
