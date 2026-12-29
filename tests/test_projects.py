from tests.test_knowledge import import_paper
from tests.test_note_center import client


def test_projects_keep_scope_and_conflicts(tmp_path, offline_indexes):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        for pid in ("a", "b"):
            import_paper(ws, pid, "Scientific evidence for passage ranking tasks. " * 4 + pid)
        ws.library.rebuild()
        base = "/api/projects"
        for ids in (["a", "a"], ["missing"]):
            assert web.post(base, json=dict(title="project", papers=ids)).status_code == 409
        p = web.post(base, json=dict(title="阅读", tasks=[dict(text="核实")], papers=["a"])).json()
        url = base + "/" + p.pop("id")
        sid = web.post(url + "/session?revision=1").json()["id"]
        assert web.get("/api/sessions/" + sid).json()["paper_ids"] == ["a"]
        assert web.put(url, json=p).status_code == 409
        assert web.post(url + "/session?revision=1").status_code == 409
        p.update(sessions=[sid], revision=2, papers=["b"])
        assert web.put(url, json=p).is_success
        assert ws.store.session_header(sid)["paper_ids"] == ["a"]
        assert web.post("/api/catalog/batch", json={"ids": ["b"], "removed": True}).is_success
        assert web.post(url + "/session?revision=3").status_code == 409
        assert web.get(base).json()[0]["sessions"] == [sid]
        assert web.delete("/api/sessions/" + sid).is_success
        assert web.get(base).json()[0]["sessions"] == []
        assert len(web.get(base + "/resources").json()["papers"]) == 2
