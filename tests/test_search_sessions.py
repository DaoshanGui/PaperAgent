from tests.test_note_center import client
from tests.test_knowledge import import_paper


def test_pages_and_flags(tmp_path):
    with client(tmp_path) as web:
        store = web.app.state.workspace.store
        sid = store.create_session()["id"]
        ids = [store.add_job("chat", {"question": str(i)}, sid) for i in range(83)]
        other = store.create_session()["id"]
        url = "/api/sessions/" + sid
        assert web.patch(url, json=dict(title=" ", pinned=True, archived=False)).status_code == 422
        assert (
            web.patch(url, json=dict(title=" 聚合 ", pinned=True, archived=True)).status_code == 200
        )
        assert store.sessions()[0].items() >= dict(title="聚合", pinned=True, archived=True).items()
        first, collected = "", []
        for older in True, True, False:
            page = web.get(url + "?limit=40" + first).json()
            assert page["older"] is older
            collected = [item["id"] for item in page["turns"]] + collected
            first = "&before=" + collected[0]
        assert collected == ids
        assert web.get("/api/sessions/" + other + "?limit=40" + first).status_code == 404
        assert web.get(url + "?limit=40&after=" + ids[10]).status_code == 422


def test_dirty_and_literal(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        import_paper(ws, "a", 'ﬁrst 检索 ＲＡＧ a"b Straße')

        def results(text):
            return web.post("/api/search", json={"q": text, "kind": "papers"}).json()["papers"][
                "items"
            ]

        for text in ("first", "检索", "索", "rag", 'a"b', "strasse", "rag first"):
            assert len(results(text)) == 1
        assert not results("rag OR title")
        with ws.store.connect() as db:
            db.execute("UPDATE papers SET text='fresh' WHERE id='a'")
        assert not results("first")
        assert results("fresh")
        with ws.store.connect() as db:
            db.execute("DELETE FROM papers WHERE id='a'")
        assert not results("fresh")


def test_excerpt_retains_hit_after_unicode_expansion():
    from web.search import excerpt

    text = "ﬃ" * 100 + " 结果 A result " + "z" * 300
    assert "结果 A result" in excerpt(text, ["result"])
    text = "e\u0301" * 160 + " 结果 A result " + "z" * 300
    assert "结果 A result" in excerpt(text, ["结果"])
