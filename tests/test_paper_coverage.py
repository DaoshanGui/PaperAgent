"""Receipt checks must distinguish retrieval, verification and exact source coverage."""

from __future__ import annotations

import json

import pytest

from eval.compare_release import request_cases
from eval.paper_coverage import paper_coverage, validate_controls
from eval.provider_sample import MODEL, PUBLIC, paper_controls


OWNERS = {"a": "maple", "b": "oak", "c": "oak"}
CASE = {"id": "P-001", "query": "Maple 训练？ Oak 评价？", "ground_truth_chunk_ids": ["a", "b"]}


def receipt():
    tools, claims, tasks = [], [], []
    for tid, question, cid in (("1", "Maple 训练", "a"), ("2", "Oak 评价", "b")):
        pid = OWNERS[cid]
        tools.append(
            {
                "stage": "EvidenceTool",
                "status": "ok",
                "input": {"filters": {"paper_ids": [pid]}},
                "output": [{"paper_id": pid, "chunk_id": cid}],
            }
        )
        claims.append(
            {"kind": "paper", "supported": True, "task_ids": [tid], "text": f"[{pid}/{cid}]"}
        )
        tasks.append(
            {
                "id": tid,
                "paper_id": pid,
                "question": question,
                "acquired": [cid],
                "selected": [cid],
                "verified": [cid],
            }
        )
    generation = {"grounding_validation": {"valid": True, "claims": claims}}
    return {
        "trace": {
            "plan": {"tasks": tasks},
            "stages": [*tools, {"stage": "Generate", "output": generation}],
        },
        "predicted_citations": ["a", "b"],
        "valid_evidence_chunk_ids": ["a", "b"],
        "status": "ok",
        "predicted_action": "answer",
        "routing_ok": True,
        "retrieval_ok": True,
        "answer_or_refusal_ok": True,
        "citations_ok": True,
    }


def test_tool_hits_and_alternative_verified_sources_are_distinct():
    row = receipt()
    assert all(paper_coverage(row, CASE, OWNERS).values())
    row["retrieval_ok"] = row["citations_ok"] = False
    alternative = {**CASE, "ground_truth_chunk_ids": ["a", "c"]}
    metrics = paper_coverage(row, alternative, OWNERS)
    assert metrics["both_verified"] and not metrics["strict_success"] and not metrics["gold_cited"]
    row["trace"]["plan"]["tasks"][1]["verified"] = []
    metrics = paper_coverage(row, CASE, OWNERS)
    assert metrics["gold_read"] and not metrics["both_verified"]


def test_paired_questions_must_be_assigned_to_the_correct_paper():
    row = receipt()
    row["trace"]["plan"]["tasks"][1]["question"] = "Maple 训练"
    metrics = paper_coverage(row, CASE, OWNERS)
    assert not metrics["assigned"] and not metrics["both_verified"]


@pytest.mark.parametrize("damage", ["scope", "owner", "claim", "selected", "unread", "citation"])
def test_broken_chains_are_rejected(damage):
    row = receipt()
    stages = row["trace"]["stages"]
    task = row["trace"]["plan"]["tasks"][0]
    if damage == "scope":
        stages[0]["input"]["filters"]["paper_ids"] = ["oak"]
    elif damage == "owner":
        task["acquired"].append("b")
    elif damage == "claim":
        stages[-1]["output"]["grounding_validation"]["claims"][0]["task_ids"] = ["2"]
    elif damage == "selected":
        task["selected"].clear()
    elif damage == "unread":
        stages[0]["status"] = "error"
    else:
        row["predicted_citations"] = ["b"]
    with pytest.raises(ValueError):
        paper_coverage(row, CASE, OWNERS)


def test_paired_controls_allow_only_source_changes(tmp_path, monkeypatch):
    monkeypatch.setattr("eval.paper_coverage.paper_cases", lambda *a, **kw: [CASE])
    paths = [tmp_path / name for name in ("old", "new")]
    for filename in ("faiss.index", "bm25.pkl", "chunk_ids.json", "index_manifest.json"):
        (tmp_path / filename).write_bytes(b"fixture")
    for path in paths:
        path.mkdir()
        manifest = {
            "cases": [CASE["id"]],
            "pipeline": {"planning.py": path.name},
            "public": PUBLIC,
            "max_requests": 18,
            "sdk_retries": 0,
            "runtime": {
                "model": MODEL,
                "evidence_strategy": "planned",
                "thinking": False,
                "online_enabled": False,
                "temperature": 0,
            },
            "controls": paper_controls(tmp_path, [CASE]),
        }
        (path / "manifest.json").write_text(json.dumps(manifest))
    assert validate_controls(paths, tmp_path, holdout=False) == ([CASE], 18)
    (tmp_path / "bm25.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="controls"):
        validate_controls(paths, tmp_path, holdout=False)


def test_request_sequence_above_99_is_numeric(tmp_path):
    for i in range(1, 103):
        (tmp_path / f"request-{i:02}.json").write_text(json.dumps({"number": i, "case": "P-001"}))
    assert request_cases(tmp_path, 102) == ["P-001"] * 102
    (tmp_path / "request-99.json").unlink()
    with pytest.raises(ValueError, match="Missing"):
        request_cases(tmp_path, 102)
