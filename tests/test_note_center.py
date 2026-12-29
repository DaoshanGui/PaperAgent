"""Offline note center, compatibility with stored notes and portable downloads."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.support import WEB_HEADERS
from tests.test_provenance import two_pages
from web.app import create_app
from web.documents import DocumentProcessor


def client(root):
    config = {"model": "fixture", "retrieval": {"corpus_dir": str(root / "corpus")}}
    app = create_app(
        config, root / "data", pipeline_factory=lambda _: pytest.fail("unexpected model")
    )
    return TestClient(app, headers=WEB_HEADERS)


@pytest.fixture
def notes(tmp_path, monkeypatch):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        text = "😀内容重复 摘录 100%_ 内容重复"
        one = tmp_path / "one.txt"
        one.write_text(text, encoding="utf-8")
        ws.library.import_file(one, one.name, metadata={"paper_id": "a", "title": "Ａgent 手册"})
        ws.library.documents.organize(
            "a", {"category": "检索", "tags": ["RAG", "精读"], "favorite": True}
        )
        for quote, start in [("内容重复", text.rindex("内容重复")), ("100%_", text.index("100%_"))]:
            result = web.post(
                "/api/papers/a/notes",
                json={
                    "anchors": [{"page": 1, "start": start, "quote": quote}],
                    "claim": "个人结论" if quote == "内容重复" else "",
                },
            )
            assert result.status_code == 201, result.text

        pdf = tmp_path / "two.pdf"
        pdf.write_bytes(two_pages())
        ws.library.import_file(
            pdf,
            pdf.name,
            metadata={
                "paper_id": "b",
                "title": "B [论文]",
                "source_url": "https://example.org/paper",
            },
        )
        pages = web.get("/api/papers/b/reader").json()["pages"]
        anchors = [
            {"page": n, "start": p["text"].index(word), "quote": word}
            for n, (p, word) in enumerate(zip(pages, ["training", "evaluation"], strict=True), 1)
        ]
        # A saved citation must be readable even if its conversation no longer exists.
        with ws.store.connect() as db:
            db.execute(
                "INSERT INTO paper_notes VALUES (?,?,?,?,?)",
                ("c", "b", json.dumps(anchors), "跨页结论", "复核\n<img> ![x](file:///tmp/a)"),
            )
            db.execute("INSERT INTO note_sources VALUES ('c','private-job',2,'old-hash')")
    with client(tmp_path) as web:
        monkeypatch.setattr(
            DocumentProcessor, "pages", lambda *_a, **_k: pytest.fail("reparsed source")
        )
        yield web


def listing(web, **query):
    result = web.get("/api/notes", params=query)
    assert result.status_code == 200, result.text
    return result.json()


def export(web, **data):
    return web.post("/api/notes/export", json=data)


def test_empty_center(tmp_path):
    with client(tmp_path) as web:
        assert listing(web) == {"total": 0, "page": 1, "pages": 1, "items": [], "papers": []}
        assert export(web).status_code == 404


def test_searches_all_pages_titles_and_annotations_literally(notes):
    result = listing(notes, q="  论文   TRAINING evaluation 复核 结论 ")
    assert result["total"] == 1 and result["items"][0]["id"] == "c"
    assert len(result["papers"]) == 2
    (manual,) = listing(notes, q="agent 重复 个人")["items"]
    assert manual["source"] == "highlight"
    assert manual["anchors"] == [
        {"page": 1, "start": len("😀内容重复 摘录 100%_ "), "quote": "内容重复"}
    ]
    assert listing(notes, q="%_")["total"] == 1
    assert listing(notes, q="' OR 1=1 --")["total"] == 0
    assert listing(notes, q="private-job")["total"] == 0


def test_combines_organization_and_note_filters(notes):
    filters = dict(category="检索", tag="rag", favorite=True, source="highlight", annotated=False)
    assert listing(notes, **filters)["total"] == 2
    assert listing(notes, paper_id="b", **filters)["total"] == 0
    assert listing(notes, tag="RA")["total"] == 0
    assert listing(notes, source="citation", annotated=True, category="")["total"] == 1
    assert notes.patch("/api/papers/b/organization", json={"category": "检索"}).is_success
    assert listing(notes, category="检索")["total"] == 3
    assert listing(notes, category="")["total"] == 0


def test_stable_pages_and_source_order(notes):
    data = listing(notes, page_size=1, page=900)
    assert (data["page"], data["pages"], data["total"]) == (3, 3, 3)
    assert data["items"] == listing(notes, sort="oldest", page_size=1)["items"]
    newest = listing(notes)["items"]
    assert newest[0]["id"] == "c"
    assert newest == [listing(notes, page_size=1, page=i)["items"][0] for i in range(1, 4)]
    assert [n["anchors"][0]["quote"] for n in listing(notes, sort="paper")["items"]] == [
        "100%_",
        "内容重复",
        "training",
    ]


def test_export_all_matches_or_exact_subset_across_pages(notes, tmp_path):
    result = export(notes, format="json", expected_count=3)
    assert result.headers["content-disposition"].endswith('.json"')
    assert all(
        value not in result.text
        for value in [str(tmp_path), "private-job", "old-hash", "local:", "file_path"]
    )
    assert result.json()["count"] == 3
    paper, manual = result.json()["papers"]
    assert paper["title"] == "B [论文]" and paper["source"] == "https://example.org/paper"
    assert paper["notes"][0]["source"] == "citation"
    assert paper["notes"][0]["anchors"] == listing(notes)["items"][0]["anchors"]
    assert manual["category"] == "检索" and manual["tags"] == ["RAG", "精读"]
    assert manual["source"] == ""
    last = listing(notes, page=3, page_size=1)["items"][0]
    selected = export(notes, note_ids=[last["id"], "c"], expected_count=2)
    assert selected.headers["content-disposition"].endswith('.md"')
    assert "共 2 条笔记" in selected.text and "100%" not in selected.text
    assert "第 2 页" in selected.text and "> evaluation" in selected.text
    assert "复核\n&lt;img&gt;" in selected.text and "![x]" not in selected.text
    assert "个人结论" in selected.text and "跨页结论" in selected.text
    filters = {"q": "agent", "tag": "精读", "source": "highlight"}
    filtered = export(notes, format="json", filters=filters).json()
    assert (
        filtered["papers"] == [manual]
        and filtered["count"] == listing(notes, **filters)["total"] == 2
    )


@pytest.mark.parametrize(
    "body",
    [
        {"note_ids": []},
        {"note_ids": None},
        {"note_ids": ["c", "c"]},
        {"note_ids": [""]},
        {"filters": {"page": 1}},
        {"format": "html"},
        {"filters": {"wrong_name": "b"}},
    ],
)
def test_invalid_exports_cannot_expand_selection(notes, body):
    assert export(notes, **body).status_code == 422


def test_rejects_outdated_or_mismatched_selections(notes):
    assert export(notes, expected_count=4).status_code == 409
    assert export(notes, note_ids=["missing", "c"]).status_code == 409
    assert export(notes, filters={"paper_id": "a"}, note_ids=["c"]).status_code == 409
    for invalid in ({"source": "unknown"}, {"page": 0}, {"page_size": 51}, {"paper": "a"}):
        assert notes.get("/api/notes", params=invalid).status_code == 422


def test_conflicting_edits_and_deletes_leave_saved_version_intact(notes):
    path = "/api/papers/b/notes/c"
    item = listing(notes)["items"][0]
    old = {key: item[key] for key in ["claim", "comment"]}
    new = {"claim": old["claim"], "comment": "新批注"}
    assert notes.patch(path, json={**new, "expected": old}).is_success
    assert notes.patch(path, json={"comment": "覆盖", "expected": old}).status_code == 409
    assert notes.request("DELETE", path, json=old).status_code == 409
    assert notes.get("/api/notes/recent").json()[0]["text"] == "新批注"
    assert listing(notes, q="新批注")["items"][0]["anchors"] == item["anchors"]
    assert "新批注" in export(notes, note_ids=["c"]).text
    assert notes.delete("/api/papers/a/notes/c").status_code == 404
    assert notes.request("DELETE", path, json=new).is_success
    assert listing(notes, source="citation")["total"] == 0
    assert export(notes, note_ids=["c"]).status_code == 409


def test_unavailable_document_and_legacy_notes(notes):
    with notes.app.state.workspace.store.connect() as db:
        db.execute("UPDATE papers SET original=NULL WHERE id='b'")
        db.execute("INSERT INTO paper_notes VALUES ('legacy','b','[]','','早期笔记')")
    result = listing(notes, paper_id="b")
    assert not next(p for p in result["papers"] if p["id"] == "b")["has_original"]
    assert result["total"] == 2 and result["items"][0]["anchors"] == []
    assert notes.get("/api/notes/recent").json()[0]["id"] == "c"
    assert notes.patch("/api/papers/b/notes/legacy", json={"comment": "仅保留文本"}).is_success
    assert "仅保留文本" in export(notes, filters={"paper_id": "b"}).text
