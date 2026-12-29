"""A saved comparison must not infer sources or need a live model."""

import csv
import json
from io import StringIO
from pathlib import Path

import pytest

from pipeline.citations import bind_answer
from tests.test_knowledge import import_paper
from tests.test_note_center import client
from tests.test_provenance import two_pages
from web.citation_views import claim_text
from web.documents import DocumentProcessor
from web.presentation import answer_html

SCOPE = ["passages", "context", "hybrid"]
QUESTION = "这三篇论文如何评估检索效果？"
QUOTES = ["We measure passage recall at rank 10.", "We also report latency for each query."]
TITLES = ["Passage Retrieval at Scale", "Evaluating Long Context", "Hybrid Search in Practice"]


def example(ws, *, scope=SCOPE):
    tables = [
        {
            "authors": ["Wei Chen", "Kim, Alice"],
            "publication_type": "conference",
            "venue": "Workshop on Retrieval",
            "published": "2024-03",
            "doi": "10.1234/demo",
            "source_url": "https://example.org/retrieval",
        },
        {
            "authors": ["Lin Zhao"],
            "publication_type": "journal",
            "venue": "Example Journal",
            "published": "2025",
            "source": "/private/doc.pdf",
        },
        {"source_url": "https://arxiv.org/abs/2401.12345v2"},
    ]
    for i, pid in enumerate(SCOPE):
        path = ws.root / (pid + (".pdf" if i == 1 else ".txt"))
        if i == 1:
            path.write_bytes(two_pages())
        else:
            path.write_text(
                "😀  " + "\n".join(QUOTES) if not i else "No other data", encoding="utf-8"
            )
        ws.library.import_file(
            path,
            path.name,
            metadata={
                "paper_id": pid,
                "title": TITLES[i],
                "private": "private_metadata",
                **tables[i],
            },
        )
    references = [
        {"number": n, "title": TITLES[n - 1], "paper_id": pid, "has_original": True}
        for n, pid in enumerate(SCOPE[:2], 1)
    ]
    texts = [
        "以排名前十的段落召回率衡量检索效果 [passages/chunk_one]。",
        "同时报告每次查询的延迟 [passages/chunk_two]。",
        "训练和评估分别在两个段落中介绍 [context/chunk_pdf]。",
    ]
    answer = "\n\n".join(texts)
    audit = {
        "action": "partial_answer",
        "valid": True,
        "all_claims_covered": True,
        "claims": [{"text": t, "kind": "paper", "supported": True} for t in texts],
    }
    bound = bind_answer(answer, audit)
    citations = []
    for i, c in enumerate(bound.citations):
        paper = ws.library.paper(c.paper_id)
        pages = DocumentProcessor.pages(paper)
        quotes = (
            [QUOTES[i]]
            if i != 2
            else [
                "Only training is discussed in this passage.",
                "Only evaluation is discussed in this passage.",
            ]
        )
        locations = []
        for page, quote in zip(pages, quotes, strict=True):
            start = page["text"].index(quote)
            locations.append({"page": page["page"], "start": start, "end": start + len(quote)})
        citations.append(
            {
                "id": c.id,
                "paper_id": c.paper_id,
                "claim_id": c.claim.id,
                "number": c.number,
                "claim": claim_text(c.claim.text),
                "precision": "span",
                "document_version": DocumentProcessor.identity(paper).document_version,
                "locations": locations,
            }
        )
    result = {
        "references": references,
        "citations": citations,
        "answer_html": answer_html(bound.body, references, bound.citations),
        "action": "partial_answer",
        "trace": {"stages": []},
        "usage": None,
    }
    trace = {
        "turn_index": 1,
        "user_message": QUESTION,
        "status": "completed",
        "plan": {
            "tasks": [
                {
                    "paper_id": "hybrid",
                    "target": "Hybrid Search",
                    "question": "使用了哪些指标？",
                    "verified": [],
                }
            ]
        },
        "stages": [
            {
                "stage": "Generate",
                "input": {},
                "duration_ms": 1,
                "status": "ok",
                "output": {
                    "answer": answer,
                    "grounding_validation": audit,
                    "private": "trace_secret",
                },
            }
        ],
    }
    session = ws.store.create_session(scope)
    job = ws.store.add_job("chat", {"question": QUESTION}, session["id"])
    ws.store.update_job(job, "completed", result=result)
    with ws.store.connect() as db:
        db.execute("UPDATE sessions SET title=? WHERE id=?", (QUESTION, session["id"]))
        db.execute("INSERT INTO job_traces(job_id,trace) VALUES (?,?)", (job, json.dumps(trace)))
    return job, result, trace


@pytest.fixture
def saved(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        job, result, trace = example(ws)
        yield web, ws, "/api/jobs/" + job + "/evidence", result, trace


def export(web, url, fmt):
    response = web.post(url + "/export", json={"format": fmt})
    assert response.status_code == 200, response.text
    assert response.headers["content-disposition"].startswith("attachment;")
    return response.text


def test_saved_comparison_and_portable_exports(saved, monkeypatch):
    web, ws, url, result, _ = saved
    calls = []
    original = DocumentProcessor.pages

    def read(row, **kw):
        calls.append((row["id"], kw["page_number"]))
        return original(row, **kw)

    monkeypatch.setattr(DocumentProcessor, "pages", staticmethod(read))
    bib = export(web, url, "bibtex")
    assert not calls
    assert bib.count("@") == 2 and "@article" in bib and "@inproceedings" in bib
    assert "year = {2024}" in bib and "author = {Wei Chen and Kim, Alice}" in bib
    assert "doi = {10.1234/demo}" in bib and "arXiv" not in bib
    preview = web.get(url)
    assert calls == [("passages", 1), ("context", 1), ("context", 2)]
    first, second, gap = preview.json()["papers"]
    assert [p["title"] for p in (first, second, gap)] == TITLES
    assert [e["passages"][0]["quote"] for e in first["entries"]] == QUOTES
    assert all(e["verified"] for p in (first, second) for e in p["entries"])
    assert [p["page"] for p in second["entries"][0]["passages"]] == [1, 2]
    assert gap["notice"] == "尚缺证据" and gap["gaps"] == ["使用了哪些指标？"]
    md = export(web, url, "markdown")
    assert all(word in md for word in [QUESTION, *TITLES, *QUOTES, "第 1、2 页", "尚缺证据"])
    table = export(web, url, "csv")
    rows = list(csv.reader(StringIO(table.lstrip("\ufeff"))))
    assert [r[3] for r in rows[1:5]] == ["1", "1", "1", "2"]
    assert rows[3][4].startswith("Only training") and rows[4][4].startswith("Only evaluation")
    for text in [preview.text, bib, md, table]:
        for forbidden in [
            "private_metadata",
            "trace_secret",
            "/private/",
            "chunk_",
            "document_version",
            "job_id",
            "task_ids",
            "paper_id",
        ]:
            assert forbidden not in text
    assert ws.store.job(url.split("/")[3])["result"] == result


def test_old_paper_only_answer_and_unresolved_target(tmp_path):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        job, result, trace = example(ws, scope=None)
        result.pop("citations")
        result["references"][0]["locations"] = [{"page": 1, "start": 3, "end": 90}]
        result["answer_html"] = "<p>Old [1]</p>"
        ws.store.update_job(job, "completed", result=result)
        trace["plan"]["tasks"].append({"target": "Fourth", "question": "Metrics?"})
        with ws.store.connect() as db:
            db.execute("UPDATE job_traces SET trace=? WHERE job_id=?", (json.dumps(trace), job))
        url = f"/api/jobs/{job}/evidence"
        papers = web.get(url).json()["papers"]
        assert [p["title"] for p in papers] == TITLES + ["Fourth"]
        assert [p["notice"] for p in papers] == ["仅定位到论文"] * 2 + ["尚缺证据"] * 2
        assert not any(p["entries"] for p in papers)
        assert QUOTES[0] not in export(web, url, "markdown")


@pytest.mark.parametrize("mismatch", ["missing", "invalid", "unsupported", "text", "claim_id"])
def test_position_and_approval_are_distinct(saved, mismatch):
    web, ws, url, result, trace = saved
    job = url.split("/")[3]
    audit = trace["stages"][0]["output"]["grounding_validation"]
    if mismatch == "unsupported":
        audit["claims"][0]["supported"] = False
    if mismatch == "invalid":
        audit["valid"] = False
    if mismatch == "text":
        result["citations"][0]["claim"] = "different"
    if mismatch == "claim_id":
        result["citations"][0]["claim_id"] = 2
    ws.store.update_job(job, "completed", result=result)
    with ws.store.connect() as db:
        db.execute(
            "UPDATE job_traces SET trace=? WHERE job_id=?",
            (json.dumps(trace if mismatch != "missing" else {}), job),
        )
    first, second = web.get(url).json()["papers"][0]["entries"]
    assert not first["verified"] and first["passages"][0]["quote"] == QUOTES[0]
    assert first["verified"] is (False if mismatch == "unsupported" else None)
    assert second["verified"] is (None if mismatch in {"invalid", "missing"} else True)
    assert ("未通过核验" if mismatch == "unsupported" else "无核验记录") in export(
        web, url, "markdown"
    )


def test_stale_original_and_invalid_second_range_never_yield_partial_text(saved):
    web, ws, url, result, _ = saved
    Path(ws.library.paper("passages")["original"]).write_text("replaced with other text" * 10)
    result["citations"][2]["locations"][1]["end"] = 10000
    ws.store.update_job(url.split("/")[3], "completed", result=result)
    first, second, _ = web.get(url).json()["papers"]
    assert first["entries"][0]["notice"] == "原文版本已变化"
    assert second["entries"][0]["notice"] == "原文位置不可用"
    for p in (first, second):
        assert all(not e["passages"] for e in p["entries"])
    for fmt in ["markdown", "csv"]:
        text = export(web, url, fmt)
        assert not any(q in text for q in ["replaced", "Only training", *QUOTES])


def test_scope_hidden_controls_and_incomplete_jobs(saved):
    web, ws, url, result, trace = saved
    job = url.split("/")[3]
    session = ws.store.job(job)["session_id"]
    trace["plan"]["tasks"].append({"paper_id": "other", "target": "private_target"})
    with ws.store.connect() as db:
        db.execute("UPDATE job_traces SET trace=? WHERE job_id=?", (json.dumps(trace), job))
    result["answer_html"] = result["answer_html"].replace('data-citation="1"', "")
    result["citations"][1]["paper_id"] = "other"
    ws.store.update_job(job, "completed", result=result)
    assert web.get(url).json()["papers"][0]["entries"] == []
    assert "private_target" not in export(web, url, "markdown")
    assert (
        web.post(url + "/export", json={"format": "bibtex", "paper_ids": ["other"]}).status_code
        == 422
    )
    result["references"][0]["paper_id"] = "other"
    ws.store.update_job(job, "completed", result=result)
    assert web.get(url).status_code == 409
    assert web.post(url + "/export", json={"format": "markdown"}).status_code == 409
    for kind, code in [("chat", 409), ("index", 404)]:
        other = ws.store.add_job(kind, {}, session)
        assert web.get(f"/api/jobs/{other}/evidence").status_code == code
    assert web.get("/api/jobs/missing/evidence").status_code == 404


def test_bibtex_selection_missing_fields_special_characters_and_formula_safety(saved):
    web, ws, url, result, _ = saved
    for pid in ["one", "two"]:
        import_paper(ws, pid, pid + " text")
        meta = {"title": "标题 {A_B} 50% & #1", "source_url": "javascript:alert(1)"}
        with ws.store.connect() as db:
            db.execute("UPDATE papers SET metadata=? WHERE id=?", (json.dumps(meta), pid))

    def bib(ids):
        return web.post("/api/papers/bibtex", json={"paper_ids": ids})

    assert bib([]).status_code == 422
    assert bib(["one", "removed"]).status_code == 409
    content = bib(["one", "one", "two", "hybrid"]).text
    assert content.count("@misc") == 3 and "year =" not in content and "author =" not in content
    assert "javascript" not in content and "eprint = {2401.12345v2}" in content
    assert r"\{A\_B\} 50\% \& \#1" in content
    assert len({s for s in content.splitlines() if s.startswith("@misc")}) == 3
    assert content.startswith(bib(["one"]).text)
    result["citations"][0]["claim"] = " =1+2 | <img src=x>"
    ws.store.update_job(url.split("/")[3], "completed", result=result)
    assert "' =1+2" in export(web, url, "csv")
    assert r"\| &lt;img src=x&gt;" in export(web, url, "markdown")


def test_selected_papers_without_any_citations_still_show_missing_evidence(saved):
    web, ws, url, result, _ = saved
    result.update({"references": [], "citations": [], "answer_html": "<p>未找到相关证据</p>"})
    ws.store.update_job(url.split("/")[3], "completed", result=result)
    papers = web.get(url).json()["papers"]
    assert [p["title"] for p in papers] == TITLES
    assert all(p["notice"] == "尚缺证据" and not p["entries"] for p in papers)
    assert web.post(url + "/export", json={"format": "bibtex"}).status_code == 422
    assert all(title in export(web, url, "markdown") for title in TITLES)


def test_unavailable_audit_and_damaged_scope_fail_safely(saved):
    web, ws, url, _, _ = saved
    job = url.split("/")[3]
    with ws.store.connect() as db:
        db.execute("DELETE FROM job_traces WHERE job_id=?", (job,))
    assert web.get(url).json()["papers"][0]["entries"][0]["verified"] is None
    with ws.store.connect() as db:
        db.execute("UPDATE sessions SET paper_ids='[]'")
    assert web.get(url).status_code == 409
    for fmt in ("bibtex", "markdown", "csv"):
        assert web.post(url + "/export", json={"format": fmt}).status_code == 409


def test_multi_source_claim_keeps_joint_support_and_separate_passages(saved):
    web, ws, url, result, trace = saved
    job = url.split("/")[3]
    text = "两篇论文分别介绍检索和评估 [passages/chunk_one][context/chunk_pdf]。"
    output = trace["stages"][0]["output"]
    output["answer"] = text
    audit = output["grounding_validation"]
    audit["claims"] = [{"text": text, "kind": "paper", "supported": True}]
    bound = bind_answer(text, audit)
    result["answer_html"] = answer_html(bound.body, result["references"], bound.citations)
    result["citations"].pop(1)
    for item, citation in zip(result["citations"], bound.citations, strict=True):
        item.update(
            id=citation.id, claim_id=citation.claim.id, claim=claim_text(citation.claim.text)
        )
    ws.store.update_job(job, "completed", result=result)
    with ws.store.connect() as db:
        db.execute("UPDATE job_traces SET trace=? WHERE job_id=?", (json.dumps(trace), job))
    a, b, _ = web.get(url).json()["papers"]
    first, second = a["entries"][0], b["entries"][0]
    assert first["verified"] and second["verified"]
    assert first["joint"] == second["joint"] == "共同引用 [1] [2]"
    assert len(first["passages"]) == 1 and len(second["passages"]) == 2
    assert export(web, url, "markdown").count("共同引用") == 2
    assert export(web, url, "csv").count("共同引用") == 3


def test_plan_gap_does_not_discard_an_earlier_positive_audit(saved):
    web, ws, url, result, trace = saved
    assert result["action"] == "partial_answer"
    trace["stages"][0]["output"]["grounding_validation"]["action"] = "answer"
    with ws.store.connect() as db:
        db.execute(
            "UPDATE job_traces SET trace=? WHERE job_id=?", (json.dumps(trace), url.split("/")[3])
        )
    first, second, gap = web.get(url).json()["papers"]
    assert all(e["verified"] for p in (first, second) for e in p["entries"])
    assert gap["notice"] == "尚缺证据"
    result["action"] = "refuse"
    ws.store.update_job(url.split("/")[3], "completed", result=result)
    assert web.get(url).json()["papers"][0]["entries"][0]["verified"] is None


@pytest.mark.parametrize("scope", [None, ["passages", "context"]])
def test_non_planned_comparison_uses_only_explicit_names_and_saved_titles(tmp_path, scope):
    with client(tmp_path) as web:
        ws = web.app.state.workspace
        job, result, trace = example(ws, scope=scope)
        result["references"][0]["title"] = "Cedar-RAG: Retrieval with a Gate"
        ws.store.update_job(job, "completed", result=result)
        trace.pop("plan")
        trace["stages"].insert(
            0,
            {
                "stage": "NLU",
                "status": "ok",
                "output": {
                    "comparison_targets": ["Cedar-RAG", "Birch-RAG", "Birch-RAG", "hidden_target"]
                },
            },
        )
        with ws.store.connect() as db:
            db.execute("UPDATE job_traces SET trace=? WHERE job_id=?", (json.dumps(trace), job))
            db.execute(
                "UPDATE jobs SET input=? WHERE id=?",
                (json.dumps({"question": "Compare Cedar-RAG and Birch-RAG"}), job),
            )
        url = f"/api/jobs/{job}/evidence"
        papers = web.get(url).json()["papers"]
        assert len(papers) == (2 if scope else 3)
        if not scope:
            assert papers[-1]["title"] == "Birch-RAG"
            assert papers[-1]["notice"] == "未匹配到引用"
            assert "未匹配到引用" in export(web, url, "markdown")
            assert "Birch" not in export(web, url, "bibtex")
        assert "hidden_target" not in str(papers)
