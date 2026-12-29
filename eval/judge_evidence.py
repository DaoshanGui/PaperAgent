"""Score frozen public rankings or cited passages. Default is offline receipt verification."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from eval.checkpoints import fingerprint
from eval.datasets import read_jsonl, write_jsonl
from eval.evidence import cited_ranges
from eval.holdout import ENTITY_SHA256, MANIFEST_SHA256
from eval.provider_sample import MODEL, RequestLimit
from eval.semantic import SYSTEM, make_case, parse_judgment, summarize
from eval.verify_evidence import check_ranking, public_data
from local_env import load_local_env

SETTINGS = {
    "model": MODEL,
    "temperature": 0,
    "thinking": {"type": "disabled"},
    "response_format": {"type": "json_object"},
    "max_tokens": 1024,
}
ENDPOINT = "https://api.deepseek.com/chat/completions"


def cited_cases(questions, chunks, rows):
    """Reconstruct the judge input from sealed text. Never send a saved answer or trace."""
    result = {}
    for question, row in zip(questions, rows, strict=True):
        if row["id"] != question["id"]:
            raise ValueError("Mismatched citation receipt")
        ids = row["predicted_citations"]
        if len(ids) != len(set(ids)) or not set(ids) <= chunks.keys():
            raise ValueError("Citations outside the frozen corpus")
        # Missing citations and unsuccessful turns keep their place in the denominator.
        if row["status"] != "ok":
            ids = []
        prediction = {
            "id": question["id"], "ground_truth_chunk_ids": question["ground_truth_chunk_ids"],
            "retrieved_chunk_ids": ids, "status": "ok",
        }
        result[row["id"]] = make_case(
            question, prediction, chunks, k=len(ids), ranges=cited_ranges(row, chunks)
        )
    return result


def inputs(suite, corpus, predictions, mode):
    questions, chunks = public_data(suite, corpus)
    if mode == "cited":
        if suite not in {"holdout", "entity"}:
            raise ValueError("Cited mode requires a paper-disjoint comparison suite")
        from eval.compare_release import provider_rows
        from eval.paper_coverage import paper_coverage
        from eval.provider_sample import paper_cases

        cases = paper_cases(corpus, holdout="entity_v1" if suite == "entity" else "holdout_v1")
        rows = provider_rows(predictions, len(cases) * 18, cases=cases)
        owners = {cid: chunk["paper_id"] for cid, chunk in chunks.items()}
        for row, case in zip(rows, cases, strict=True):
            paper_coverage(row, case, owners)
        targets = {q["id"]: q for q in questions}
        return cited_cases([targets[case["id"]] for case in cases], chunks, rows)
    selected = [
        row
        for row in read_jsonl(predictions / "per_sample.jsonl")
        if row["task"] == "retrieval" and row["mode"] == mode
    ]
    check_ranking(questions, chunks, selected, require_trace=False)
    cases = {}
    for q, r in zip(questions, selected, strict=True):
        cases[q["id"]] = make_case(q, r, chunks)
    return cases


def identity(cases, suite, mode):
    return {
        "suite": suite,
        "mode": mode,
        "k": "all_citations" if mode == "cited" else 5,
        "settings": SETTINGS,
        "system_sha256": fingerprint(SYSTEM),
        "cases_sha256": fingerprint(cases),
        "case_ids": list(cases),
        "holdout_sha256": {"holdout": MANIFEST_SHA256, "entity": ENTITY_SHA256}.get(suite),
    }


def collect(cases, root, meta, cap, env_file):
    import httpx

    if type(cap) is not int or cap < len(cases):
        raise ValueError("Request cap must cover all cases")
    load_local_env(env_file)
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("Missing DeepSeek key")
    root.mkdir(parents=True, exist_ok=False)
    (root / "manifest.json").write_text(json.dumps({**meta, "max_requests": cap}))
    limit = RequestLimit(root, cap)
    with httpx.Client(
        follow_redirects=False,
        timeout=60,
        event_hooks={"request": [limit.reserve], "response": [limit.observe]},
    ) as http:
        for number, (qid, (case, _)) in enumerate(cases.items(), 1):
            if limit.stopped:
                break
            limit.case = qid
            record = {"id": qid, "input": fingerprint(case)}
            request = {
                **SETTINGS,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(case, ensure_ascii=False)},
                ],
            }
            try:
                response = http.post(
                    ENDPOINT, headers={"Authorization": "Bearer " + key}, json=request
                )
                response.raise_for_status()
                data = response.json()
                record.update(
                    usage=data.get("usage"),
                    model=data["model"],
                    raw=data["choices"][0]["message"]["content"],
                )
            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
            ) as error:
                record["error"] = type(error).__name__
            (root / f"{qid}.json").write_text(json.dumps(record, ensure_ascii=False))
            if number % 10 == 0:
                print(f"{number}/{len(cases)}", flush=True)


def replay(cases, root, meta):
    saved = json.loads((root / "manifest.json").read_text())
    cap = saved.pop("max_requests")
    if meta != saved or type(cap) is not int or cap < len(cases):
        raise ValueError("Different judgment inputs, protocol or budget")
    receipts = sorted(root.glob("request-*.json"))
    expected = {f"request-{i:02}.json" for i in range(1, len(receipts) + 1)}
    if len(receipts) > min(cap, len(cases)) or {p.name for p in receipts} != expected:
        raise ValueError("Unexpected model requests")
    output = []
    for i, (qid, (case, owners)) in enumerate(cases.items(), 1):
        row = {"id": qid, "status": "failed"}
        output.append(row)
        receipt = root / f"request-{i:02}.json"
        path = root / f"{qid}.json"
        if not receipt.exists() and not path.exists():
            row["status"] = "skipped"
            continue
        if not receipt.exists() or json.loads(receipt.read_text()) != {"case": qid, "number": i}:
            raise ValueError("Unbound HTTP receipt")
        if not path.is_file():
            row["error"] = "Missing result"
            continue
        record = json.loads(path.read_text())
        if record.get("id") != qid or record.get("input") != fingerprint(case):
            raise ValueError("Result has the wrong prompt")
        usage = record.get("usage")
        if (
            isinstance(usage, dict)
            and type(usage.get("total_tokens")) is int
            and usage["total_tokens"] >= 0
        ):
            row["usage"] = usage
        if "error" in record:
            row["error"] = record["error"]
            continue
        try:
            if record.get("model") != meta["settings"]["model"]:
                raise ValueError("Unexpected judge model")
            row["items"] = parse_judgment(record["raw"], case, owners)
            row["status"] = "ok"
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            row["error"] = str(exc)
    result = {
        **summarize(output),
        "requests": len(receipts),
        "tokens_reported": sum((r.get("usage") or {}).get("total_tokens", 0) for r in output),
        "unreported": sum(not r.get("usage") for r in output if r["status"] != "skipped"),
    }
    return output, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("R", "holdout", "entity"), required=True)
    parser.add_argument("--mode", default="hybrid_rerank")
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    cases = inputs(args.suite, args.corpus_dir, args.predictions, args.mode)
    meta = identity(cases, args.suite, args.mode)
    if args.online:
        if not args.max_requests:
            parser.error("--online requires an explicit --max-requests")
        collect(cases, args.receipts, meta, args.max_requests, args.env_file)
    rows, result = replay(cases, args.receipts, meta)
    if args.online:
        write_jsonl(args.receipts / "scores.jsonl", rows)
        (args.receipts / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return int(result["evaluated"] != result["requested"])


if __name__ == "__main__":
    raise SystemExit(main())
