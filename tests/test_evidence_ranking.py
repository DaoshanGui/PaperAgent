"""Invariants of the opt-in ranking and its paired release checks."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

import retrieval.hybrid_search as service
from eval.checkpoints import fingerprint
from eval.datasets import read_jsonl, write_jsonl
from eval.ranking_quality import (
    ROOT,
    changes,
    compare_controls,
    development_digest,
    events,
    score,
)
from pipeline.orchestrator import ResearchPipeline
from pipeline.trace import TurnTrace
from providers import AssistantTurn
from retrieval.config import RetrievalConfig
from retrieval.evidence_ranking import EVIDENCE_MODE, STANDARD_MODE, cover_comparison, rank_evidence
from retrieval.rerank import blend_ranks
from tests.test_local_evidence_loop import FixtureSearcher, fixture_workspace, inputs


def passages():
    return {
        cid: {
            "chunk_id": cid,
            "chunk_index": i,
            "title": "Study",
            "text": "body " + cid,
            "section": section,
            "paper_id": "other" if cid == "e" else "study",
        }
        for (i, cid, section) in [
            (10, "a", "Introduction"),
            (11, "b", "Method"),
            (12, "c", "Results"),
            (4, "d", "Abstract"),
            (0, "e", "Abstract"),
            (1, "f", "Abstract"),
        ]
    }


@pytest.mark.parametrize(
    "query", ["主要贡献", "What are its key contributions?", "总结论文的核心思想"]
)
def test_overview_includes_earliest_available_abstract_of_leading_paper(query):
    chunks = passages()
    before = deepcopy(chunks)
    ranked = rank_evidence(query, chunks, list(chunks))
    assert [c for c, _ in ranked[:2]] == ["a", "f"]
    assert set(dict(ranked)) == chunks.keys()
    assert all(a[1] >= b[1] for a, b in zip(ranked, ranked[1:]))
    assert chunks == before


@pytest.mark.parametrize(
    "query",
    [
        "比较两篇论文的贡献",
        "结果有哪些不足？",
        "performance of abstract representations",
        "Which method is used?",
        "对比实验的摘要",
        "准确率和贡献之间的关系",
    ],
)
def test_no_abstract_override_for_specific_or_comparative_requests(query):
    chunks = passages()
    assert rank_evidence(query, chunks, list(chunks)) == blend_ranks(chunks, chunks, 0.2)
    assert rank_evidence(query, {}, []) == []


def test_comparison_reserves_only_available_requested_hits_and_keeps_rank_order():
    rows = list(passages().values())
    ids = ["study", "other"]
    assert [r["chunk_id"] for r in cover_comparison("A vs B", rows, ids, 3)] == ["a", "b", "e"]
    assert cover_comparison("比较它们", rows, ids, 1) == rows[:1]
    assert cover_comparison("What changed?", rows, ids, 3) == rows[:3]
    assert cover_comparison("比较", rows[:4], ids, 3) == rows[:3]
    assert cover_comparison("比较", rows, [], 3) == rows[:3]
    assert cover_comparison("比较", rows, ids, 9) == rows


def test_original_semantic_query_english_bm25_and_explicit_scope(monkeypatch, tmp_path):
    engine = service.HybridSearcher(RetrievalConfig(corpus_dir=tmp_path))
    engine._chunks = passages()
    calls = []

    def lookup(channel, query, k, **kwargs):
        assert kwargs["allowed_ids"] == {"a", "b", "c", "d", "f"}
        calls.append((channel, query, k))
        return [(c, 10 - i) for i, c in enumerate(engine.chunks)]

    def cross(query, passages, k, **kwargs):
        calls.append(("cross", query, k))
        assert {cid for cid, _ in passages} == {"a", "b", "c", "d", "f"}
        assert all("Title:" in text and "Section:" in text for _, text in passages)
        return [(cid, 5 - i) for i, (cid, _) in enumerate(passages)]

    monkeypatch.setattr(service, "search_dense", lambda *a, **kw: lookup("dense", *a, **kw))
    monkeypatch.setattr(service, "search_sparse", lambda *a, **kw: lookup("bm25", *a, **kw))
    monkeypatch.setattr(service, "rerank", cross)
    for mode in (STANDARD_MODE, EVIDENCE_MODE):
        hits = engine.search(
            "主要贡献",
            2,
            mode=mode,
            filters={"paper_ids": ["study"]},
            sparse_query="main contributions",
        )
        assert len(hits) == 2 and all(h["paper_id"] == "study" for h in hits)
        assert hits[1]["chunk_id"] == ("b" if mode == STANDARD_MODE else "f")
        assert calls[-3:] == [
            ("dense", "主要贡献", 20),
            ("bm25", "main contributions", 20),
            ("cross", "主要贡献" if mode == EVIDENCE_MODE else "main contributions", 5),
        ]
        assert engine.search("x", filters={"paper_ids": ["missing"]}, mode=mode) == []
    assert len(calls) == 6


@pytest.mark.parametrize(
    "tool_mode,actual",
    [
        (None, EVIDENCE_MODE),
        ("hybrid_rerank", EVIDENCE_MODE),
        ("dense", "dense"),
        ("hybrid", "hybrid"),
    ],
)
def test_formal_tool_invocation_routes_only_requested_reranking(
    tmp_path, monkeypatch, tool_mode, actual
):
    _, config = fixture_workspace(tmp_path, "stop")
    searcher = FixtureSearcher(config)
    calls = []
    ordinary = searcher.search

    def observe(*args, **kwargs):
        calls.append(kwargs)
        return ordinary(*args, **kwargs)

    monkeypatch.setattr(searcher, "search", observe)
    pipeline = ResearchPipeline.with_native_provider(
        {"model": "fixture", "ranking": EVIDENCE_MODE}, searcher=searcher
    )
    nlu, _ = inputs()
    trace = TurnTrace(0, nlu["standalone_query"])

    def stream(**request):
        if not any(m["role"] == "tool" for m in request["messages"]):
            args = {"query": nlu["standalone_query"]}
            if tool_mode:
                args["mode"] = tool_mode
            yield AssistantTurn("", [{"name": "search_papers", "id": "s", "input": args}], 6, 1)
        else:
            yield AssistantTurn(
                json.dumps({"action": "answer", "reason": "read", "evidence_ids": ["mica-0"]}),
                [],
                8,
                1,
            )

    monkeypatch.setattr("pipeline.client.stream", stream)
    result = pipeline.evidence_loop.run(nlu, {}, [], trace, pipeline._emit)
    assert result.reflection["action"] == "answer"
    assert [c["mode"] for c in calls] == [actual]
    assert calls[0]["filters"]["paper_ids"] == ["mica"]
    assert (
        next(s for s in trace.stages if s.stage == "EvidenceTool").input["applied_mode"] == actual
    )


def test_default_and_invalid_ranking():
    assert ResearchPipeline({}).evidence_loop.ranking == STANDARD_MODE
    assert (
        ResearchPipeline({"ranking": EVIDENCE_MODE}, strategy="planned").evidence_loop.ranking
        == EVIDENCE_MODE
    )
    with pytest.raises(ValueError, match="ranking"):
        ResearchPipeline({"ranking": "unknown"})
    with pytest.raises(ValueError, match="ranking"):
        ResearchPipeline({"ranking": EVIDENCE_MODE}, strategy="legacy")


def test_comparison_requires_identical_controls_and_paired_denominators():
    run = {
        "index_manifest": {
            "corpus_fingerprint": "c",
            "chunk_count": 8,
            "index_version": 2,
            "model_revisions": {"m": "v"},
        },
        "retrieval_config": {"dense_top_k": 20, "corpus_dir": "before"},
    }
    after = deepcopy(run)
    after["retrieval_config"]["corpus_dir"] = "after"
    compare_controls(run, after)
    after["retrieval_config"]["dense_top_k"] = 40
    with pytest.raises(ValueError):
        compare_controls(run, after)
    after["index_manifest"]["corpus_fingerprint"] = "bad"
    with pytest.raises(ValueError, match="Index"):
        compare_controls(run, after)
    assert changes({"a": True, "b": False}, {"a": False, "b": True}) == {
        "requested": 2,
        "before": 1,
        "after": 1,
        "gained": ["b"],
        "lost": ["a"],
    }
    with pytest.raises(ValueError):
        changes({"a": True}, {"b": True})
    row = {
        "id": "x",
        "ground_truth_chunk_ids": ["a", "b"],
        "retrieved_chunk_ids": ["a"],
        "sources": [{"quote_rank": 1, "paper_rank": 1}, {"quote_rank": None, "paper_rank": 2}],
    }
    measures = events([row])
    assert measures["hit@5"]["x"] and measures["paper_all@5"]["x"]
    assert not measures["chunk_all@5"]["x"] and not measures["quote_all@5"]["x"]


def test_holdout_requires_complete_same_policy_development_before_index_access(tmp_path):
    with pytest.raises(ValueError, match="before opening"):
        score("holdout", None, None, tmp_path / "candidate", None)
    with pytest.raises(FileExistsError):
        score("holdout", None, None, tmp_path, None)
    qs = read_jsonl(ROOT / "data/R.jsonl")
    rows = [
        {
            "id": q["id"],
            "ground_truth_chunk_ids": q["ground_truth_chunk_ids"],
            "retrieved_chunk_ids": [str(n) for n in range(10)],
            "mode": EVIDENCE_MODE,
            "status": "ok",
        }
        for q in qs
    ]
    run = {
        "suite": "R",
        "policy_sha256": "p",
        "dataset_sha256": fingerprint(qs),
        "top10_sha256": fingerprint({r["id"]: r["retrieved_chunk_ids"] for r in rows}),
    }
    (tmp_path / "run_config.json").write_text(json.dumps(run))
    write_jsonl(tmp_path / "per_sample.jsonl", rows)
    assert len(development_digest(tmp_path, "p")) == 64
    with pytest.raises(ValueError):
        development_digest(tmp_path, "new-policy")
    write_jsonl(tmp_path / "per_sample.jsonl", rows[:-1])
    with pytest.raises(ValueError):
        development_digest(tmp_path, "p")


@pytest.mark.parametrize("entry", ["nano_claude", "web.__main__"])
def test_cli_ranking_is_discoverable_and_applied(tmp_path, monkeypatch, capsys, entry):
    import importlib
    import sys

    module = importlib.import_module(entry)
    monkeypatch.setattr(sys, "argv", [entry, "--help"])
    with pytest.raises(SystemExit) as help_exit:
        module.main()
    assert help_exit.value.code == 0
    text = capsys.readouterr().out
    assert "--ranking" in text and EVIDENCE_MODE in text

    monkeypatch.setattr("config.load_config", lambda: {"model": "fixture"})
    monkeypatch.setattr("config.has_api_key", lambda _: True)
    calls = []
    if entry == "nano_claude":
        monkeypatch.setattr(module, "repl", lambda cfg, **kwargs: calls.append(cfg))
    else:
        monkeypatch.setattr("web.app.create_app", lambda cfg, directory: calls.append(cfg))
        monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: None)
        monkeypatch.setenv("HF_HUB_VERBOSITY", "error")
        monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    args = [entry, "--ranking", EVIDENCE_MODE, "--data-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    module.main()
    assert calls[0]["ranking"] == EVIDENCE_MODE
    monkeypatch.setattr(sys, "argv", [*args, "--strategy", "legacy"])
    with pytest.raises(SystemExit) as bad_option:
        module.main()
    assert bad_option.value.code == 2 and len(calls) == 1


def test_provider_pair_is_explicit_and_only_ranking_may_differ(tmp_path, monkeypatch):
    from eval import compare_release
    from eval.provider_sample import CASES, PUBLIC

    dirs = [tmp_path / arm for arm in ("before", "after")]
    for folder, mode in zip(dirs, (STANDARD_MODE, EVIDENCE_MODE), strict=True):
        folder.mkdir()
        metadata = {
            "cases": list(CASES),
            "max_requests": 30,
            "public": PUBLIC,
            "runtime": {"model": "fixture", "ranking": mode},
        }
        (folder / "manifest.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="controls"):
        compare_release.compare_provider(dirs)
    with pytest.raises(ValueError, match="ordered"):
        compare_release.compare_provider(dirs[::-1], ranking=True)
    monkeypatch.setattr(compare_release, "provider_rows", lambda *_: [])
    monkeypatch.setattr("eval.compare_agents.summarize", lambda _: {})
    assert compare_release.compare_provider(dirs, ranking=True)["rankings"] == [
        STANDARD_MODE,
        EVIDENCE_MODE,
    ]
    metadata["runtime"]["model"] = "different"
    (dirs[1] / "manifest.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="controls"):
        compare_release.compare_provider(dirs, ranking=True)


def test_semantic_comparison_reports_both_denominators(monkeypatch):
    from eval import ranking_quality

    def judged(cases, root, meta):
        yes = {"status": "ok", "items": [{"verdict": "supported"}]}
        no = {"status": "ok", "items": [{"verdict": "insufficient"}]}
        missing = {"status": "failed"}
        rows = [yes, no, missing] if root == "before" else [yes, yes, yes]
        return [{"id": str(i), **r} for i, r in enumerate(rows)], {}

    monkeypatch.setattr(ranking_quality, "replay", judged)
    monkeypatch.setattr(ranking_quality, "inputs", lambda *_: {})
    totals = ranking_quality.semantic_pairs(
        "R", None, [(STANDARD_MODE, None, "before"), (EVIDENCE_MODE, None, "after")]
    )
    assert totals["all_requested"]["requested"] == 3
    assert totals["all_requested"]["gained"] == ["1", "2"]
    assert totals["jointly_valid"]["requested"] == 2
    assert totals["jointly_valid"]["gained"] == ["1"]


@pytest.mark.parametrize(
    "query,translation,body,adaptive,expected",
    [
        ("检索问题", None, "English body", True, (30, 10)),
        ("检索问题", None, "中文摘要", True, (20, 20)),
        ("检索问题", None, "mixed 中文", True, (20, 20)),
        ("检索问题", None, "2019 / 2020", True, (20, 20)),
        ("检索问题", "search question", "English body", True, (20, 20)),
        ("search question", None, "English body", True, (20, 20)),
        ("检索问题", None, "English body", False, (20, 20)),
    ],
)
def test_channel_shift_is_bounded_and_uses_only_eligible_text(
    monkeypatch, tmp_path, query, translation, body, adaptive, expected
):
    engine = service.HybridSearcher(RetrievalConfig(corpus_dir=tmp_path))
    engine._chunks = {
        str(i): {"chunk_id": str(i), "paper_id": "x", "section": "Abstract", "text": body}
        for i in range(50)
    }
    engine._chunks["elsewhere"] = {"chunk_id": "elsewhere", "paper_id": "y", "text": "另一种语言"}
    calls = []

    def lookup(kind, _, limit, **kwargs):
        assert "elsewhere" not in kwargs["allowed_ids"]
        calls.append(kind)
        start = 0 if kind == "vectors" else 30
        return [(str(i), 1.0) for i in range(start, start + limit)]

    monkeypatch.setattr(service, "search_dense", lambda *a, **kw: lookup("vectors", *a, **kw))
    monkeypatch.setattr(service, "search_sparse", lambda *a, **kw: lookup("lexical", *a, **kw))
    hits = engine.candidates(
        query, filters={"paper_ids": ["x"]}, sparse_query=translation, adapt_channels=adaptive
    )
    assert calls == ["vectors", "lexical"]
    assert len(hits) == len({r["chunk_id"] for r in hits}) == 40
    assert (
        sum(r["dense_score"] is not None for r in hits),
        sum(r["sparse_score"] is not None for r in hits),
    ) == expected


def test_small_custom_budget_does_not_grow_or_expand_scope(monkeypatch, tmp_path):
    config = RetrievalConfig(corpus_dir=tmp_path, dense_top_k=4, sparse_top_k=3, rerank_top_n=6)
    engine = service.HybridSearcher(config)
    engine._chunks = {
        str(i): {
            "chunk_id": str(i),
            "paper_id": "x",
            "section": "Methods",
            "title": "Title",
            "text": "English paragraph",
        }
        for i in range(8)
    }
    observed = []

    def lookup(query, limit, **kw):
        observed.append(limit)
        return (
            [(str(i), 1.0) for i in range(limit)]
            if len(observed) == 1
            else [(str(5 + i), 1.0) for i in range(limit)]
        )

    monkeypatch.setattr(service, "search_dense", lookup)
    monkeypatch.setattr(service, "search_sparse", lookup)
    monkeypatch.setattr(
        service, "rerank", lambda query, rows, count, **kw: [(cid, 1.0) for cid, _ in rows[:count]]
    )
    hits = engine.search("研究贡献", 10, mode=EVIDENCE_MODE)
    assert observed == [5, 2] and len(hits) == 6
    assert not engine.search("研究贡献", 10, mode=EVIDENCE_MODE, filters={"sections": ["missing"]})
    assert observed == [5, 2]
