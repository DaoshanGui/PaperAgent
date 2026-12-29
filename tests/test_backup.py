import json
import zipfile
from pathlib import Path
import pytest
from tests.test_note_center import client
from tests.test_knowledge import import_paper
from web.backup import Backups, restore
from web.store import Store


def test_roundtrip_protects_active_workspace(tmp_path, offline_indexes):
    root = tmp_path / "one"
    with client(root) as web:
        ws = web.app.state.workspace
        import_paper(ws, "p", "Scientific methods require repeated checks. " * 5)
        ws.library.rebuild()
        old_id = ws.workspace_id
        sid = ws.store.create_session(["p"])["id"]
        note = web.post(
            "/api/papers/p/notes", json=dict(anchors=[dict(page=1, start=0, quote="Scientific")])
        ).json()
        p = web.post(
            "/api/projects",
            json=dict(title="实验", papers=["p"], sessions=[sid], notes=[note["id"]]),
        ).json()
        with ws.store.connect() as db:
            db.execute("INSERT INTO settings VALUES('api_key','do_not_export')")
        prefix = "/api/backups"
        assert not web.post(prefix + "/check").json()["issues"]
        assert web.put(prefix + "/auto?enabled=false").is_success
        b = Backups(ws)
        assert b.save(True) is None
        web.put(prefix + "/auto?enabled=true")
        auto = b.save(True)
        assert auto or any(i["name"].startswith("auto") for i in web.get(prefix).json()["items"])
        assert b.save(True) is None
        name = web.post(prefix).json()["name"]
        path = b.directory / name
        with zipfile.ZipFile(path) as archive:
            assert not any(
                "do_not_export" in archive.read(n).decode(errors="ignore")
                for n in archive.namelist()
            )
            assert not any("indexes/" in n for n in archive.namelist())
        assert web.get(prefix + "/" + name).content == path.read_bytes()
        with pytest.raises(FileExistsError):
            restore(path, ws.root)
        assert ws.store.session_header(sid)["paper_ids"] == ["p"]
        out = web.post(prefix + "/" + name + "/restore")
        assert out.status_code == 200, out.text
        target = Path(out.json()["directory"])
        assert not out.json()["report"]["issues"]
        restored = Store(target)
        assert not restored.setting("active_index") and not restored.setting("api_key")
        assert restored.setting("workspace_id") != old_id
        with restored.connect() as db:
            assert (
                Path(db.execute("SELECT original FROM papers").fetchone()[0]).parent
                == target / "originals"
            )
            assert (
                db.execute(
                    "SELECT resource FROM project_notes WHERE project=?", (p["id"],)
                ).fetchone()[0]
                == note["id"]
            )
        from web.app import create_app

        migrated = create_app(ws.config, target).state.workspace
        assert not migrated.library.papers()[0]["indexed"]
        assert migrated.library.rebuild()["paper_count"] == 1
        migrated.library.indexes.require_scope(["p"])
        assert len(ws.library.papers()) == 1


def test_broken_archive_and_missing_original(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        import_paper(ws, "p", "Check content")
        b = Backups(ws)
        good = b.save()
        for i, mode in enumerate(["corrupt", "traversal", "missing", "duplicate", "fields"]):
            bad = tmp_path / f"{i}.zip"
            with zipfile.ZipFile(good) as source, zipfile.ZipFile(bad, "w") as out:
                manifest = json.loads(source.read("manifest.json"))
                for name in source.namelist():
                    if name == "manifest.json":
                        continue
                    data = source.read(name)
                    if name == "data/papers.jsonl":
                        if mode == "missing":
                            continue
                        if mode == "duplicate":
                            with pytest.warns(UserWarning):
                                out.writestr(name, data)
                                out.writestr(name, data)
                            continue
                        if mode == "corrupt":
                            data += b"bad"
                        if mode == "fields":
                            import hashlib

                            data = b'{"bad":"data"}\n'
                            manifest["files"][name] = hashlib.sha256(data).hexdigest()
                    out.writestr(name, data)
                if mode == "traversal":
                    out.writestr("../unsafe", b"blocked")
                out.writestr("manifest.json", json.dumps(manifest))
            target = tmp_path / "fresh"
            with pytest.raises(ValueError):
                restore(bad, target)
            assert not target.exists() and not (tmp_path / "unsafe").exists()
        Path(ws.library.paper("p")["original"]).unlink()
        assert web.post("/api/backups").status_code == 409
        assert web.post("/api/backups/check").json()["issues"] == ["original:p"]


def test_damaged_turn_cannot_replace_or_create_workspace(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        sid = ws.store.create_session()["id"]
        job = ws.store.add_job("chat", {"question": "question"}, sid)
        ws.store.update_job(job, "completed", result={"answer_html": "legacy"})
        bad = Backups(ws).save()
        target = tmp_path / "new"
        assert "invalid_trace" in web.post("/api/backups/check").json()["issues"][0]
        with pytest.raises(ValueError, match="完整性"):
            restore(bad, target)
        assert not target.exists()
        assert ws.store.job(job)["status"] == "completed"
