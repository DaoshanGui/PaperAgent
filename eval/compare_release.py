"""Compare independent runs without treating a missing archived draft as a good refusal."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from eval.datasets import read_jsonl
from eval.provider_sample import CASES, PUBLIC
from eval.replay_agent import DATA, digest, load_cases


def metrics(rows, questions):
    conditions = Counter(r["condition"] for r in rows)
    latency = sorted(r["latency_ms"] for r in rows)
    gold = [
        (set(q["ground_truth_chunk_ids"]), set(r["returned"]))
        for r, q in zip(rows, questions, strict=True)
        if q["ground_truth_chunk_ids"]
    ]
    usable = [
        (r, q)
        for r, q in zip(rows, questions, strict=True)
        if r["condition"] not in {"unavailable", "missing_evidence"}
    ]
    return {
        "requested": len(rows),
        "conditions": dict(conditions),
        "with_gold": len(gold),
        "any_gold": sum(bool(g & hits) for g, hits in gold),
        "all_gold": sum(g <= hits for g, hits in gold),
        "comparable_actions": len(usable),
        "expected_actions": sum(r["action"] == q["expected_action"] for r, q in usable),
        "calls": sum(len(r["calls"]) for r in rows),
        "estimated_input_tokens": sum(r["estimated_input_tokens"] for r in rows),
        "latency_ms_p50": latency[math.ceil(len(rows) * 0.5) - 1],
        "latency_ms_p95": latency[math.ceil(len(rows) * 0.95) - 1],
    }


def validate_replay(rows, cases):
    if [r["id"] for r in rows] != [q["id"] for q, _, _ in cases]:
        raise ValueError("Missing, duplicate or out-of-order replay cases")
    for r, (_, record, hashes) in zip(rows, cases, strict=True):
        stages = {
            s["stage"]: s["output"] for s in record["trace"]["stages"] if s["status"] != "skipped"
        }
        key = r["id"]
        expected = ["Guardrails"]
        draft = stages["Generate"]
        condition = "no_search"
        if "NLU" in stages:
            expected += ["NLU", "Evidence", "Evidence"]
            if draft["source"] == "safe_fallback":
                condition = "unavailable"
            elif record["action"] == "refuse":
                condition = "recorded_refusal"
            elif r["condition"] == "matched":
                condition = "matched"
                expected += ["Generate", "Grounding"]
            else:
                condition = "missing_evidence"
        if (
            r["status"] != "ok"
            or r["call_errors"]
            or r["calls"] != expected
            or r["condition"] != condition
        ):
            raise ValueError(f"Unexpected replay path: {key}")
        returned = set(r["returned"])
        if (
            len(returned) != len(r["returned"])
            or len(returned) > 5
            or (condition == "no_search" and returned)
        ):
            raise ValueError(f"Invalid tool results: {key}")
        if condition == "matched":
            if (
                not r["citations"]
                or r["citations"] != draft["citations"]
                or not set(r["citations"]) <= returned.intersection(hashes)
            ):
                raise ValueError(f"Unbound replay citations: {key}")
        elif r["citations"]:
            raise ValueError(f"Unexpected replay citations: {key}")
        action = "refuse" if condition in {"missing_evidence", "unavailable"} else record["action"]
        if r["action"] != action:
            raise ValueError(f"Unexpected replay action: {key}")
        if (
            r["estimated_input_tokens"] <= 0
            or not math.isfinite(r["latency_ms"])
            or r["latency_ms"] < 0
        ):
            raise ValueError(f"Invalid replay usage: {key}")


def compare_replay(paths, recordings):
    _, cases = load_cases(recordings)
    controls = [json.loads((p / "manifest.json").read_text())["controls"] for p in paths]
    if (
        controls[0] != controls[1]
        or controls[0]["inputs"] != digest(cases)
        or controls[0]["protocol"] != "public-E-one-search-v1"
    ):
        raise ValueError("Different replay controls or stale recordings")
    arms = [read_jsonl(path / "per_sample.jsonl") for path in paths]
    for rows in arms:
        validate_replay(rows, cases)
    changes = {}
    for old, new in zip(*arms, strict=True):
        fields = sorted(k for k in old if k != "latency_ms" and new[k] != old[k])
        if fields:
            changes[old["id"]] = fields
    questions = [case[0] for case in cases]
    return {
        "before": metrics(arms[0], questions),
        "after": metrics(arms[1], questions),
        "changes": changes,
    }


def request_cases(folder, limit):
    """Validate the contiguous, numeric HTTP attempt sequence, including attempt 100."""
    paths = set(folder.glob("request-*.json"))
    expected = [folder / f"request-{i:02}.json" for i in range(1, len(paths) + 1)]
    if len(paths) > limit or set(expected) != paths:
        raise ValueError("Missing or over-budget requests")
    cases = []
    for i, path in enumerate(expected, 1):
        receipt = json.loads(path.read_text())
        if receipt["number"] != i:
            raise ValueError("Request number does not match receipt")
        cases.append(receipt["case"])
    return cases


def provider_rows(folder, limit, *, cases=None):
    from eval.run_evaluation import _pipeline_checks
    from pipeline.trace import TurnTrace
    from pipeline.usage import summarize_usage

    questions = {q["id"]: q for q in (cases if cases is not None else read_jsonl(DATA))}
    attempts = request_cases(folder, limit)
    used = []
    rows = []
    for key in (questions if cases is not None else CASES):
        row = json.loads((folder / f"{key}.json").read_text())
        if row["id"] != key or row["requests"] != len(row["calls"]):
            raise ValueError(f"Unmatched request count for {key}")
        used.extend([key] * row["requests"])
        result = SimpleNamespace(**row)
        result.trace = TurnTrace.from_dict(row["trace"])
        result.usage = summarize_usage(row["calls"])
        state = SimpleNamespace(retrieval_state={"needs_retrieval": row["needs_retrieval"]})
        rows.append(
            {
                "id": key,
                "usage": result.usage,
                "latency_ms": row["latency_ms"],
                **_pipeline_checks(questions[key], result, state),
            }
        )
    if used != attempts:
        raise ValueError("Receipt sequence does not match measured requests")
    return rows


def compare_provider(paths, *, ranking=False):
    from eval.compare_agents import summarize

    manifests = [json.loads((p / "manifest.json").read_text()) for p in paths]
    if ranking:
        arms = [manifest["runtime"].pop("ranking", None) for manifest in manifests]
        if arms != ["hybrid_rerank", "evidence_rerank"]:
            raise ValueError("Expected two explicitly ordered ranking runs")
    meta = manifests[0]
    if (
        meta != manifests[1]
        or meta["public"] != PUBLIC
        or meta["cases"] != list(CASES)
        or not 0 < meta["max_requests"] <= 30
    ):
        raise ValueError("Different or invalid provider controls")
    result = {"rankings": arms} if ranking else {}
    for name, folder in zip(("before", "after"), paths, strict=True):
        rows = provider_rows(folder, meta["max_requests"])
        keys = (
            "id",
            "status",
            "predicted_action",
            "routing_ok",
            "retrieval_ok",
            "answer_or_refusal_ok",
            "citations_ok",
            "grounding_passed",
            "latency_ms",
        )
        result[name] = {**summarize(rows), "cases": [{k: r[k] for k in keys} for r in rows]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recordings", type=Path)
    mode.add_argument("--provider", action="store_true")
    mode.add_argument("--paper-tasks", action="store_true")
    mode.add_argument("--paper-holdout", action="store_const", const="holdout_v1")
    mode.add_argument("--entity-holdout", dest="paper_holdout", action="store_const", const="entity_v1")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    mode.add_argument("--provider-ranking", action="store_true")
    parser.add_argument("--require-identical", action="store_true")
    args = parser.parse_args()
    paths = [args.before, args.after]
    if paths[0].samefile(paths[1]):
        parser.error("Choose two independent runs")
    if not args.recordings and args.require_identical:
        parser.error("Identical results can only be required for deterministic replay")
    if args.recordings:
        report = compare_replay(paths, args.recordings)
    elif args.paper_tasks or args.paper_holdout:
        from eval.paper_coverage import summarize_papers, validate_controls

        cases, limit = validate_controls(paths, args.corpus_dir, holdout=args.paper_holdout)
        report = {
            arm: summarize_papers(
                provider_rows(path, limit, cases=cases), cases, args.corpus_dir,
                holdout=args.paper_holdout,
            )
            for arm, path in zip(("before", "after"), paths, strict=True)
        }
    else:
        report = compare_provider(paths, ranking=args.provider_ranking)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_identical and report["changes"]:
        raise SystemExit("Replay changed")


if __name__ == "__main__":
    main()
