import pytest

from tests.test_knowledge import import_paper
from tests.test_note_center import client
from web.catalog import references
from web.store import ScopeUnavailable


def test_import_preview():
    assert (
        references('@article{x,title={A {RAG} Test},author="Li and Sun",year=2020}')[0]["title"]
        == "A RAG Test"
    )
    assert (
        references("TY  - BOOK\nTI  - A\nAU  - Li\nAU  - Sun\nER  - \n")[0]["authors"] == "Li; Sun"
    )


def test_editions_recycle_and_stale_metadata(tmp_path, offline_indexes):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        lib = ws.library
        for pid in ("a", "b"):
            import_paper(ws, pid, ("Method for retrieving multiple scientific results. " + pid) * 6)
        lib.rebuild()

        def patch(ids, **changes):
            return web.post("/api/catalog/batch", json={"ids": ids, **changes})

        assert patch(["a", "missing"], removed=True).status_code == 404
        assert len(lib.papers()) == 2
        with lib.indexes.reader() as pinned:
            assert patch(["a"], removed=True).status_code == 200
            with pytest.raises(ScopeUnavailable):
                lib.indexes.require_scope(["a"], pinned=pinned)
        lib.bootstrap()
        assert "a" in lib.config.excluded_paper_ids
        assert len(lib.papers()) == 1
        assert [
            p["paper_id"]
            for p in web.post("/api/search", json={"q": "scientific"}).json()["papers"]["items"]
        ] == ["b"]
        assert patch(["a"], removed=False, reading="已读").is_success
        lib.indexes.require_scope(["a"])
        for pid in ("a", "b"):
            data = dict(title="Same title", series="RAG", edition=pid, revision=0, doi="10.10/xyz")
            url = "/api/catalog/" + pid
            assert web.put(url, json=data).json()["reindex"]
            assert web.put(url, json=data).status_code == 409
            with pytest.raises(ScopeUnavailable):
                lib.indexes.require_scope([pid])
        assert "a" in lib.config.excluded_paper_ids
        lib.bootstrap()
        assert "a" in lib.config.excluded_paper_ids
        row = web.get("/api/catalog").json()[0]
        assert row["similar"] == ["a"] and set(row["versions"]) == {"a", "b"}
        lib.rebuild()
        lib.indexes.require_scope(["a", "b"])
        with pytest.raises(ValueError):
            lib.rollback()
        assert patch(["a"], removed=True).is_success
        assert lib.rebuild()["paper_count"] == 1
        assert web.get("/api/status").json()["paper_count"] == 1
        assert patch(["a"], removed=False).is_success
        with pytest.raises(ScopeUnavailable):
            lib.indexes.require_scope(["a"])
        lib.rebuild()
        lib.indexes.require_scope(["a", "b"])
