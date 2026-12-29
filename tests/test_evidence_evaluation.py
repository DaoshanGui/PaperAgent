"""Negative controls for evidence coverage, blind judging and paper leakage."""

import json
from copy import deepcopy

import pytest

from eval.checkpoints import fingerprint
from eval.evidence import catalogue, source_metrics, targets, trace_sources
from eval.holdout import frozen_inputs, load_questions, validate_split
from eval.judge_evidence import cited_cases, collect, identity, replay
from eval.run_evaluation import retrieve_questions, summarize_predictions
from eval.semantic import make_case, parse_judgment, summarize
from eval.verify_evidence import check_ranking, public_data


@pytest.fixture
def example():
    chunks = catalogue(
        [
            {"chunk_id": cid, "paper_id": pid, "text": text}
            for cid, pid, text in [
                ("a1", "A", "This is the entire original quote."),
                ("b1", "B", "This is the entire original quote."),
                ("a2", "A", "Overlap: entire original quote."),
                ("a3", "A", "entire original"),
                ("a4", "A", "quote."),
                ("c1", "C", "A second paper gives a different finding."),
            ]
        ]
    )
    question = {
        "id": "R-001",
        "query": "What happened?",
        "ground_truth_chunk_ids": ["a1"],
        "support_quote": "entire original quote.",
        "reference_answer": "Testing a claim",
    }
    ranked = ["b1", "a3", "a4", "a2", "c1", "a1"]
    prediction = {
        "id": "R-001",
        "status": "ok",
        "retrieved_chunk_ids": ranked,
        "ground_truth_chunk_ids": ["a1"],
        "task": "retrieval",
        "mode": "dense",
        "sources": trace_sources(question, ranked, chunks),
    }
    return question, chunks, prediction


def test_overlap_requires_one_complete_quote_in_same_paper(example):
    q, chunks, row = example
    assert row["sources"] == [
        {
            "target": "a1",
            "paper_id": "A",
            "paper_rank": 2,
            "quote_rank": 4,
            "chunk_id": "a2",
            "start": 9,
            "end": 31,
        }
    ]
    assert trace_sources(q, row["retrieved_chunk_ids"][:3], chunks)[0]["quote_rank"] is None
    stats = summarize_predictions([row])
    assert stats["sources_dense"]["quote_all@5"] == 1
    assert stats["retrieval_dense"]["hit@5"] == 0
    assert stats["sources_dense"]["paper_hit@1"] == 0


def test_missing_and_failed_count_in_requested(example):
    _, _, row = example
    scores = source_metrics(
        [row, {"status": "failed"}, {**row, "sources": []}, {"status": "skipped"}]
    )
    assert scores["status_counts"]["unevaluable"] == 1
    assert scores["evaluated"] == 1
    assert scores["quote_hit@5"] == 1
    assert scores["quote_hit@5_all_requested"] == 0.25
    assert source_metrics([])["quote_hit@5"] is None


def test_two_paper_question_needs_both_sources(example):
    q, chunks, row = example
    q["evidence"] = [
        *targets(q, chunks),
        {"paper_id": "C", "chunk_id": "c1", "quote": "different finding.", "claim": "other"},
    ]
    q["ground_truth_chunk_ids"].append("c1")
    row["ground_truth_chunk_ids"] = ["a1", "c1"]
    row["sources"] = trace_sources(q, row["retrieved_chunk_ids"], chunks)
    scores = source_metrics([row], ks=(4,))
    assert (scores["quote_hit@4"], scores["quote_fraction@4"], scores["quote_all@4"]) == (1, 0.5, 0)
    case, owners = make_case(q, row, chunks, k=4)
    assert owners[1] == []
    first = support()
    first["evidence"][0]["passage"] = owners[0].index("a3") + 1
    with pytest.raises(ValueError, match="outside"):
        parse_judgment(judgments(first, support(2)), case, owners)


def test_bad_source_and_duplicate_results_cannot_pass(example):
    q, chunks, row = example
    with pytest.raises(ValueError):
        trace_sources(q, ["a1", "a1"], chunks)
    with pytest.raises(ValueError):
        targets({**q, "support_quote": "changed"}, chunks)
    with pytest.raises(ValueError):
        catalogue([chunks["a1"], chunks["a1"]])
    with pytest.raises(ValueError):
        targets({**q, "evidence": [{**targets(q, chunks)[0], "paper_id": "B"}]}, chunks)
    with pytest.raises(ValueError):
        check_ranking([q], chunks, [row, row])
    with pytest.raises(ValueError):
        check_ranking([q], chunks, [row])
    for i in range(4):
        chunks[str(i)] = {**chunks["a1"], "chunk_id": str(i)}
        row["retrieved_chunk_ids"].append(str(i))
    check_ranking([q], chunks, [row])
    row["sources"][0]["start"] += 1
    with pytest.raises(ValueError, match="trace"):
        check_ranking([q], chunks, [row])


def test_retrieval_does_not_receive_labels(example):
    q, chunks, _ = example
    calls = []

    class Search:
        def search(self, query, top_k, mode):
            calls.append((query, top_k, mode))
            return [chunks["a2"]] if mode == "dense" else [{"chunk_id": "missing"}]

    searcher = Search()
    searcher.chunks = chunks
    rows = retrieve_questions([q], searcher, ("dense", "hybrid"))
    assert calls == [(q["query"], 10, "dense"), (q["query"], 10, "hybrid")]
    assert summarize_predictions(rows)["sources_hybrid"]["status_counts"]["failed"] == 1


def support(item=1):
    return {
        "item": item,
        "verdict": "supported",
        "reason": "Explicit text",
        "evidence": [{"passage": 1, "quote": "entire original"}],
    }


def judgments(*items):
    return json.dumps({"items": items})


def test_judge_ignores_foreign_chunks_gold_and_rank(example):
    q, chunks, row = example
    case, owners = make_case(q, row, chunks)
    assert set(owners[0]) == {"a3", "a4", "a2"}
    assert set(case) == {"question", "items"}
    assert set(case["items"][0]) == {"claim", "item", "passages"}
    changed = {**row, "retrieved_chunk_ids": list(reversed(row["retrieved_chunk_ids"][:5]))}
    changed.pop("sources")
    assert make_case(q, changed, chunks) == (case, owners)


@pytest.mark.parametrize(
    "change",
    [
        {"quote": "a fabricated quote"},
        {"quote": "a"},
        {"passage": 0},
        {"passage": True},
        {"passage": 2},
        {"quote": None},
    ],
)
def test_unlocatable_semantic_quote_is_invalid(example, change):
    q, chunks, row = example
    case, owners = make_case(q, row, chunks, k=2)
    item = support()
    item["evidence"][0].update(change)
    with pytest.raises(ValueError):
        parse_judgment(judgments(item), case, owners)


def test_judge_counts_conflicts_and_incomplete_samples(example):
    q, chunks, row = example
    case, owners = make_case(q, row, chunks, k=2)
    assert parse_judgment(judgments(support()), case, owners)[0]["spans"] == [
        {"chunk_id": "a3", "start": 0, "end": 15}
    ]
    conflict = {**support(), "verdict": "contradicted"}
    items = parse_judgment(judgments(conflict), case, owners)
    for invalid in (
        [],
        [support(), support()],
        [{**support(), "verdict": "insufficient"}],
        [{**support(), "item": True}],
        [{**support(), "reason": ""}],
    ):
        with pytest.raises(ValueError):
            parse_judgment(judgments(*invalid), case, owners)
    stats = summarize(
        [
            {"status": "ok", "items": [support(), *items]},
            {"status": "ok", "items": [support()]},
            {"status": "failed"},
        ]
    )
    assert stats["claim_verdicts"]["contradicted"] == 1
    assert stats["support_rate"] == 0.5
    assert stats["support_all_requested"] == 1 / 3


def test_no_paid_retry_and_offline_replay_checks_inputs(tmp_path, example):
    q, chunks, row = example
    cases = {q["id"]: make_case(q, row, chunks, k=2)}
    meta = identity(cases, "R", "dense")
    with pytest.raises(ValueError, match="cap"):
        collect(cases, tmp_path, meta, 0, None)
    (tmp_path / "manifest.json").write_text(json.dumps({**meta, "max_requests": 1}))
    assert replay(cases, tmp_path, meta)[1]["statuses"] == {"skipped": 1}
    (tmp_path / "request-01.json").write_text(json.dumps({"case": q["id"], "number": 1}))
    assert replay(cases, tmp_path, meta)[1]["statuses"] == {"failed": 1}
    record = {
        "id": q["id"],
        "model": meta["settings"]["model"],
        "raw": judgments(support()),
        "input": fingerprint(cases[q["id"]][0]),
    }
    file = tmp_path / "R-001.json"
    file.write_text(json.dumps(record))
    assert replay(cases, tmp_path, meta)[1]["all_supported"] == 1
    with pytest.raises(ValueError):
        replay(cases, tmp_path, {**meta, "mode": "hybrid"})
    file.write_text(json.dumps({**record, "input": "tampered"}))
    with pytest.raises(ValueError):
        replay(cases, tmp_path, meta)
    (tmp_path / "request-02.json").write_text("{}")
    with pytest.raises(ValueError):
        replay(cases, tmp_path, meta)


def test_holdout_is_frozen_and_separate_from_main(tmp_path):
    manifest, questions = frozen_inputs()
    assert len(manifest["papers"]) == 8 and len(questions) == 28
    assert sum(len(q["evidence"]) == 2 for q in questions) == 4
    (tmp_path / "chunks.jsonl").write_text("private text")
    with pytest.raises(ValueError):
        load_questions(tmp_path)
    with pytest.raises(ValueError):
        public_data("R", tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("paper_id", "D.P.R"),
        ("title", "Dense Passage Retrieval for Open-Domain Question Answering"),
        ("arxiv", "2004.04906v1"),
    ],
)
def test_holdout_rejects_alias_leakage(field, value):
    manifest, questions = frozen_inputs()
    old = {"paper_id": "older", "title": "unrelated", field: value}
    with pytest.raises(ValueError, match="overlapping"):
        validate_split(manifest["papers"], questions, [old], [])


def test_holdout_rejects_reused_questions_and_missing_papers():
    manifest, rows = frozen_inputs()
    with pytest.raises(ValueError, match="question"):
        validate_split(manifest["papers"], rows, [], [{"query": rows[0]["query"].upper() + "!"}])
    with pytest.raises(ValueError):
        validate_split(manifest["papers"], rows[:1], [], [])
    broken = deepcopy(rows)
    broken[0]["evidence"][0]["paper_id"] = "other"
    with pytest.raises(ValueError):
        validate_split(manifest["papers"], broken, [], [])


def test_entity_papers_are_sealed_and_disjoint_from_both_prior_sets(tmp_path):
    manifest, questions = frozen_inputs(entity=True)
    old, earlier = frozen_inputs()
    assert len(manifest["papers"]) == 8 and len(questions) == 4
    assert len({e["paper_id"] for q in questions for e in q["evidence"]}) == 8
    assert not {q["id"] for q in questions}.intersection(q["id"] for q in earlier)
    assert not {p["arxiv"].split("v")[0] for p in manifest["papers"]}.intersection(
        p["arxiv"].split("v")[0] for p in old["papers"]
    )
    (tmp_path / "chunks.jsonl").write_text("local paper")
    with pytest.raises(ValueError, match="Wrong holdout corpus"):
        public_data("entity", tmp_path)


def test_old_and_new_holdout_cannot_share_a_manifest(tmp_path):
    from eval.provider_sample import holdout_public, paper_controls

    assert holdout_public("entity_v1") != holdout_public("holdout_v1")
    for fname in ("faiss.index", "bm25.pkl", "chunk_ids.json", "index_manifest.json"):
        (tmp_path / fname).write_bytes(b"fixture")
    old = paper_controls(tmp_path, [], holdout="holdout_v1")
    new = paper_controls(tmp_path, [], holdout="entity_v1")
    assert old["protocol"] != new["protocol"]


def test_citation_judge_reconstructs_only_public_passages(example):
    question, chunks, _ = example
    row = {
        "id": question["id"], "status": "ok", "predicted_citations": ["b1", "a2"],
        "answer": "private answer", "trace": {"question": "private prompt"},
    }
    cases = cited_cases([question], chunks, [row])
    case, owners = cases[question["id"]]
    assert owners == [["a2"]]
    assert case["items"][0]["passages"][0]["text"] == chunks["a2"]["text"]
    assert "private" not in json.dumps(case)
    assert identity(cases, "entity", "cited")["k"] == "all_citations"
    failed = {**row, "status": "failed"}
    assert cited_cases([question], chunks, [failed])[question["id"]][1] == [[]]
    for cids in (["unlisted"], ["a2", "a2"]):
        with pytest.raises(ValueError, match="Citations"):
            cited_cases([question], chunks, [{**row, "predicted_citations": cids}])
    with pytest.raises(ValueError, match="Mismatched"):
        cited_cases([question], chunks, [{**row, "id": "wrong"}])


def test_citation_judge_must_not_use_the_rest_of_the_chunk(example):
    question, chunks, _ = example
    part = dict(paper_id="A", chunk_id="a1", start=12, end=27)
    validation = {"valid": True, "source_ranges": [part]}
    row = {
        "id": question["id"],
        "status": "ok",
        "predicted_citations": ["a1"],
        "answer": "Answer [A/a1]",
        "trace": {
            "stages": [{"stage": "Generate", "output": {"grounding_validation": validation}}]
        },
    }
    case, owners = cited_cases([question], chunks, [row])[question["id"]]
    assert case["items"][0]["passages"] == [{"passage": 1, "text": "entire original"}]
    verdict = {
        "item": 1,
        "verdict": "supported",
        "reason": "exact",
        "evidence": [{"passage": 1, "quote": "original"}],
    }
    (item,) = parse_judgment(json.dumps({"items": [verdict]}), case, owners)
    assert item["spans"] == [{"chunk_id": "a1", "start": 19, "end": 27}]
    for change in ({"end": 1000}, {"start": False}, {"chunk_id": "b1"}, {"paper_id": "B"}):
        validation["source_ranges"] = [{**part, **change}]
        with pytest.raises(ValueError, match="Invalid citation range"):
            cited_cases([question], chunks, [row])
