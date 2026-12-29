import io
from xml.etree import ElementTree
from zipfile import ZipFile
from tests.test_note_center import client
from tests.test_research import example, QUOTES


def test_only_linked_evidence_and_live_cells(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        job, result, _ = example(ws)
        sid = ws.store.job(job)["session_id"]
        note = web.post(
            "/api/papers/passages/notes",
            json={"anchors": [dict(page=1, start=3, quote=QUOTES[0])], "comment": "my note"},
        ).json()
        body = dict(
            title="Matrix", papers=["passages", "context"], sessions=[sid], notes=[note["id"]]
        )
        saved = web.post("/api/projects", json=body).json()
        url = "/api/projects/" + saved["id"] + "/matrix"

        def put(rev, op, dim="研究方法", **data):
            return web.put(
                url,
                json=dict(operation=op, dimension=dim, revision=rev, project_revision=1, **data),
            )

        data = web.get(url).json()
        assert len(data["sources"]) == 4
        uid = next(
            k
            for k, v in data["sources"].items()
            if v["paper"] == "passages" and k.startswith("turn:")
        )
        assert put(0, "write", paper="context", sources=[uid]).status_code == 409
        assert put(0, "write", paper="passages", sources=["note:foreign"]).status_code == 409
        assert put(
            0, "write", paper="passages", memo="=Unsafe <b> |", sources=[uid, "note:" + note["id"]]
        ).is_success
        assert put(0, "remove").status_code == 409
        assert put(1, "rename", name="=DANGER").is_success
        assert put(2, "add", "新列").is_success
        for fmt in ("csv", "md", "xlsx"):
            response = web.post(url + "/export/" + fmt)
            assert response.is_success
            if fmt == "xlsx":
                with ZipFile(io.BytesIO(response.content)) as archive:
                    for name in archive.namelist():
                        ElementTree.fromstring(archive.read(name))
                    xml = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
                    assert not xml.findall(".//{*}f")
                    text = "".join(xml.itertext())
            else:
                text = response.text
                if fmt == "csv":
                    assert "'=DANGER" in text
            assert (
                QUOTES[0] in text
                and "my note" in text
                and "trace_secret" not in text
                and "尚缺证据" in text
            )
        assert web.delete("/api/sessions/" + sid).is_success
        cell = web.get(url).json()["cells"]["passages"]["=DANGER"]
        assert cell["sources"] == ["note:" + note["id"]] and cell["stale"]
        assert put(3, "remove", "=DANGER").is_success
        assert web.get(url).json()["cells"]["passages"] == {}
