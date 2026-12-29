"""Offline contracts for per-note organization, local search, and reader offsets."""

import json
import sqlite3

import pytest

from tests.test_note_center import client, export, listing
from tests.test_provenance import two_pages
from web.documents import DocumentProcessor
from web.migrations import INITIAL, NORMALIZED, ORGANIZATION
from web.store import Store

TOPIC = "论文检索"
TEXT = "😀 ﬁrst  相同证据。\n第二段 ＲＡＧ 检索示例。\n相同证据。"


def import_paper(ws, pid, data):
    path = ws.root / (pid + (".pdf" if isinstance(data, bytes) else ".txt"))
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    ws.library.import_file(path, path.name, metadata={"paper_id": pid, "title": "Paper " + pid})


@pytest.fixture
def web(tmp_path):
    with client(tmp_path) as browser:
        ws = browser.app.state.workspace
        import_paper(ws, "a", TEXT)
        import_paper(ws, "b", two_pages())
        for pid, page, quote, color in [
            ("a", 1, "相同证据", "blue"),
            ("b", 2, "evaluation", "pink"),
        ]:
            text = browser.get(f"/api/papers/{pid}/reader").json()["pages"][page - 1]["text"]
            response = browser.post(
                f"/api/papers/{pid}/notes",
                json={
                    "anchors": [{"page": page, "quote": quote, "start": text.rindex(quote)}],
                    "topic": "  论文检索  ",
                    "color": color,
                    "comment": "复核原文",
                },
            )
            assert response.status_code == 201, response.text
    with client(tmp_path) as browser:
        yield browser


def test_upgrade_v3_notes_and_sources_are_preserved(tmp_path):
    with sqlite3.connect(tmp_path / "workspace.sqlite3") as db:
        db.executescript(INITIAL + NORMALIZED + ORGANIZATION)
        db.execute("INSERT INTO papers(id,metadata,text) VALUES ('p','{}','text')")
        db.execute("INSERT INTO paper_notes VALUES ('n','p','[]','结论','原有批注')")
        db.execute("INSERT INTO note_sources VALUES ('n','archived',2,'v1')")
        db.execute("PRAGMA user_version=3")
    for _ in range(2):
        with Store(tmp_path).connect() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 4
            assert tuple(db.execute("SELECT * FROM paper_notes").fetchone()) == (
                "n",
                "p",
                "[]",
                "结论",
                "原有批注",
            )
            assert tuple(db.execute("SELECT * FROM note_sources").fetchone()) == (
                "n",
                "archived",
                2,
                "v1",
            )
            assert db.execute("SELECT count(*) FROM note_labels").fetchone()[0] == 0
            assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_labels_survive_restart_and_match_filtered_exports(web):
    assert web.get("/api/notes/topics").json() == [{"name": TOPIC, "count": 2}]
    assert listing(web, topic=TOPIC)["total"] == 2
    assert listing(web, q="论文检索 Evaluation 复核")["total"] == 1
    assert listing(web, topic="")["total"] == 0
    filters = {"color": "blue", "topic": TOPIC, "paper_id": "a"}
    (item,) = listing(web, **filters)["items"]
    assert item["color"] == "blue"
    assert web.get("/api/papers/a/notes").json()[0]["topic"] == TOPIC
    assert item["anchors"][0]["start"] == TEXT.rindex("相同证据")
    content = export(web, filters=filters, format="json").json()
    (note,) = content["papers"][0]["notes"]
    assert note["topic"] == TOPIC and note["color"] == "blue"
    markdown = export(web, filters=filters).text
    assert TOPIC in markdown and "蓝色" in markdown and "粉色" not in markdown
    assert TOPIC not in web.get("/api/papers").text
    assert listing(web, category=TOPIC)["total"] == 0


def test_color_conflict_and_legacy_edits_keep_labels(web):
    item = listing(web, paper_id="b")["items"][0]
    path = "/api/papers/b/notes/" + item["id"]
    old = {k: item[k] for k in ("topic", "color", "claim", "comment")}
    assert web.patch(path, json={"color": "purple", "expected": old}).is_success
    assert web.patch(path, json={"topic": "覆盖", "expected": old}).status_code == 409
    assert web.request("DELETE", path, json=old).status_code == 409
    fresh = listing(web, color="purple")["items"][0]
    assert fresh["comment"] == old["comment"] and fresh["topic"] == TOPIC
    assert web.patch(path, json={"comment": "旧客户端"}).is_success
    assert listing(web, color="purple", topic=TOPIC)["items"][0]["comment"] == "旧客户端"
    assert web.delete(path).is_success
    with web.app.state.workspace.store.connect() as db:
        assert not db.execute("SELECT * FROM note_labels WHERE note_id=?", (item["id"],)).fetchall()


def test_bulk_topic_change_is_atomic_and_keeps_latest_comments_and_colors(web):
    b, a = listing(web)["items"]
    path = "/api/papers/a/notes/" + a["id"]
    change = {"topic": "  ＲＡＧ   调研 ", "previous": {b["id"]: TOPIC, a["id"]: TOPIC}}
    assert web.patch(path, json={"topic": "另一主题", "color": "yellow"}).is_success
    assert web.post("/api/notes/topic", json=change).status_code == 409
    assert listing(web, paper_id="b")["items"][0]["topic"] == TOPIC
    change["previous"][a["id"]] = "另一主题"
    assert web.post("/api/notes/topic", json=change).json() == {"updated": 2}
    updated = listing(web, topic="RAG 调研")["items"]
    assert [n["color"] for n in updated] == ["pink", "yellow"]
    assert all(n["comment"] == "复核原文" for n in updated)
    change["previous"] = {a["id"]: "RAG 调研"}
    change["topic"] = " "
    assert web.post("/api/notes/topic", json=change).is_success
    assert listing(web, topic="")["items"][0]["id"] == a["id"]
    assert (
        web.post("/api/notes/topic", json={"topic": "x", "previous": {"missing": ""}}).status_code
        == 409
    )


@pytest.mark.parametrize(
    "data",
    [
        {"color": "red"},
        {"color": "blue; background:url(x)"},
        {"topic": "a" * 61},
        {"topic": "a\x00b"},
    ],
)
def test_invalid_labels_never_mutate_saved_notes(web, data):
    item = listing(web)["items"][0]
    assert web.patch("/api/papers/b/notes/" + item["id"], json=data).status_code == 422
    assert listing(web)["items"][0] == item
    assert export(web, filters=data).status_code == 422
    assert web.post("/api/notes/topic", json={"topic": "x", "previous": {}}).status_code == 422


def search(web, q, **options):
    result = web.post("/api/search", json={"q": q, **options})
    assert result.is_success, result.text
    return result.json()


def test_finder_reads_only_public_completed_text_and_is_local(web, monkeypatch):
    monkeypatch.setattr(DocumentProcessor, "pages", lambda *a, **kw: pytest.fail("reparsed PDFs"))
    store = web.app.state.workspace.store
    sid = store.create_session()["id"]
    turn = store.add_job("chat", {"question": "怎么比较？", "other": "hidden-input"}, sid)
    hidden = store.add_job("chat", {"question": "hidden-question"}, sid)
    result = {
        "answer_html": '<p>比较<strong>论文检索</strong> A &amp; B <a href="hidden-url">引用</a></p><style>hidden-css</style>',
        "trace": {"private": "hidden-trace"},
    }
    with store.connect() as db:
        db.execute(
            "UPDATE jobs SET status='completed',result=? WHERE id=?", (json.dumps(result), turn)
        )
        db.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (hidden,))
    data = search(web, "论文检索")
    assert len(data["notes"]["items"]) == 2
    (matched,) = data["turns"]["items"]
    assert (matched["session_id"], matched["job_id"], matched["field"]) == (sid, turn, "answer")
    assert "比较论文检索 A & B" in matched["snippet"]
    assert "hidden" not in str(data)
    assert not search(web, "hidden", kind="turns")["turns"]["items"]
    assert search(web, "怎么比较")["turns"]["items"][0]["field"] == "question"
    assert search(web, "RAG 检索")["papers"]["items"][0]["paper_id"] == "a"
    assert search(web, "EVALUATION")["papers"]["items"][0]["paper_id"] == "b"
    assert "note_id" in search(web, "evaluation")["notes"]["items"][0]
    assert not search(web, "%_")["papers"]["items"]


def test_finder_paginates_without_repeating_the_first_result(web):
    first = search(web, TOPIC, kind="notes", limit=1)
    second = search(web, TOPIC, kind="notes", limit=1, offset=1)
    assert list(first) == ["notes"] and first["notes"]["more"] and not second["notes"]["more"]
    assert first["notes"]["items"][0]["note_id"] != second["notes"]["items"][0]["note_id"]
    for invalid in ({"q": " "}, {"q": "a", "kind": "traces"}, {"q": "a", "limit": 0}):
        assert web.post("/api/search", json=invalid).status_code == 422


def test_finder_displays_notes_when_original_is_unavailable(web):
    with web.app.state.workspace.store.connect() as db:
        db.execute("UPDATE papers SET original=NULL WHERE id='a'")
    found = search(web, "相同证据")["notes"]["items"]
    assert found[0]["topic"] == TOPIC and found[0]["color"] == "blue"
    assert not found[0]["can_locate"]


def test_in_document_search_preserves_offsets_and_refuses_stale_versions(web):
    for pid, query, expected in [
        ("a", "相同证据", [(1, TEXT.index("相同证据")), (1, TEXT.rindex("相同证据"))]),
        ("a", "FIRST 相同证据", [(1, TEXT.index("ﬁrst"))]),
        ("a", "RAG 检索", [(1, TEXT.index("ＲＡＧ"))]),
        ("b", "opening sentence", []),
        ("a", "证据。 第二段", [(1, TEXT.index("证据"))]),
    ]:
        path = f"/api/papers/{pid}/reader"
        reader = web.get(path).json()
        if pid == "b":
            expected = [(p["page"], p["text"].index(query)) for p in reader["pages"]]
        payload = {"q": query, "version": reader["document_version"]}
        result = web.post(path + "/find", json=payload)
        assert result.is_success, result.text
        matches = result.json()["locations"]
        assert [(m["page"], m["start"]) for m in matches] == expected
        assert not result.json()["more"] and not result.json()["first_term"]
        assert web.post(path + "/find", json={**payload, "version": "old"}).status_code == 409
    payload = {"version": web.get("/api/papers/b/reader/manifest").json()["document_version"]}
    path = "/api/papers/b/reader"
    assert web.post(path + "/find", json={**payload, "q": "opening evaluation"}).json()[
        "first_term"
    ]
    assert (
        web.post(path + "/find", json={**payload, "q": "opening nonexistent"}).json()["locations"]
        == []
    )


def test_in_document_search_is_bounded_for_common_terms(web):
    ws = web.app.state.workspace
    import_paper(ws, "long", "alpha\n" * 350)
    path = "/api/papers/long/reader"
    version = web.get(path + "/manifest").json()["document_version"]
    response = web.post(path + "/find", json={"q": "ALPHA", "version": version}).json()
    assert len(response["locations"]) == 200 and response["more"]


def test_keyword_pages_match_export_and_clip_after_deletion(web):
    filters = {"q": "复核", "topic": TOPIC, "sort": "paper"}
    first = listing(web, page_size=1, **filters)
    second = listing(web, page=2, page_size=1, **filters)
    assert (first["page"], second["page"], second["pages"], second["total"]) == (1, 2, 2, 2)
    assert [first["items"][0]["paper_id"], second["items"][0]["paper_id"]] == ["a", "b"]
    assert [p["title"] for p in export(web, format="json", filters=filters).json()["papers"]] == [
        "Paper a",
        "Paper b",
    ]
    assert web.delete("/api/papers/b/notes/" + second["items"][0]["id"]).is_success
    clipped = listing(web, page_size=1, page=2, **filters)
    assert clipped["page"] == 1 and clipped["items"] == first["items"]
