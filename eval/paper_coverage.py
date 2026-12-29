"""Recompute per-paper evidence coverage from the fixed public paired runs."""

from __future__ import annotations

import json

from eval.datasets import read_jsonl
from eval.evidence import catalogue, cited_ranges, targets, trace_sources
from eval.metrics import pipeline_success
from eval.provider_sample import MODEL, PUBLIC, paper_cases, paper_controls, holdout_public
from pipeline.citations import CITATION_PATTERN


def validate_controls(paths, corpus, *, holdout):
    cases = paper_cases(corpus, holdout=holdout)
    manifests = [json.loads((path / "manifest.json").read_text()) for path in paths]
    sources = [meta.pop("pipeline") for meta in manifests]
    meta = manifests[0]
    runtime = meta["runtime"]
    if (
        meta != manifests[1]
        or not all("planning.py" in source for source in sources)
        or meta["cases"] != [case["id"] for case in cases]
        or meta["public"] != (holdout_public(holdout) if holdout else PUBLIC)
        or meta["controls"] != paper_controls(corpus, cases, holdout=holdout)
        or not 0 < meta["max_requests"] <= len(cases) * 18
        or meta["sdk_retries"] != 0
        or runtime["model"] != MODEL
        or runtime["evidence_strategy"] != "planned"
        or runtime["online_enabled"]
        or runtime["thinking"]
        or runtime["temperature"] != 0
    ):
        raise ValueError("Different or invalid planned evidence controls")
    return cases, meta["max_requests"]


def assigned(tasks, case, owners):
    papers = [owners[cid] for cid in case["ground_truth_chunk_ids"]]
    questions = {t["paper_id"]: t["question"].strip("？? ") for t in tasks}
    if len(tasks) != len(papers) or set(questions) != set(papers):
        return False
    # In the paired independent questions each clause belongs to one paper, in order.
    parts = [part.strip() for part in case["query"].split("？") if part.strip()]
    if len(parts) == len(papers):
        return all(
            questions[pid] and questions[pid] in part
            for pid, part in zip(papers, parts, strict=True)
        )
    return all(questions.values())


def paper_coverage(row, case, owners):
    """Only count support from a successful audit of a selected, cited, observed passage."""
    trace = row["trace"]
    tasks = (trace.get("plan") or {}).get("tasks", [])
    tools = [s for s in trace["stages"] if s["stage"] == "EvidenceTool" and s["status"] == "ok"]
    seen = set()
    scoped = set()
    for stage in tools:
        scope = stage["input"].get("filters", {}).get("paper_ids", [])
        for hit in stage["output"]:
            pid, cid = hit["paper_id"], hit["chunk_id"]
            if owners.get(cid) != pid or (scope and pid not in scope):
                raise ValueError(f"Tool result outside the paper scope for {case['id']}")
            seen.add(cid)
            if scope == [pid]:
                scoped.add(pid)
    generation = next((s["output"] for s in trace["stages"] if s["stage"] == "Generate"), {})
    audit = generation.get("grounding_validation", {})
    cited = set(row["predicted_citations"])
    selected = set(row["valid_evidence_chunk_ids"])
    if not cited <= selected <= seen:
        raise ValueError(f"Evidence or citation outside the retrieved set for {case['id']}")
    verified = set()
    for task in tasks:
        pid = task["paper_id"]
        acquired, chosen, supported = (set(task[k]) for k in ("acquired", "selected", "verified"))
        if (
            not supported <= chosen <= acquired <= seen
            or not chosen <= selected
            or not supported <= cited
            or any(owners[cid] != pid for cid in acquired)
        ):
            raise ValueError(f"Invalid task evidence chain for {case['id']}")
        if not supported:
            continue
        claims = {
            cid
            for claim in audit.get("claims", [])
            if claim["supported"] is True
            and claim["kind"] == "paper"
            and task["id"] in claim.get("task_ids", [])
            for paper, cid in CITATION_PATTERN.findall(claim["text"])
            if paper == pid
        }
        if not audit.get("valid") or not supported <= claims:
            raise ValueError(f"Unsupported task verification for {case['id']}")
        verified.add(pid)
    gold = set(case["ground_truth_chunk_ids"])
    papers = {owners[cid] for cid in gold}
    complete = assigned(tasks, case, owners)
    answered = row["status"] == "ok" and row["predicted_action"] == "answer"
    return {
        "assigned": complete,
        "scoped_reads": papers <= scoped,
        "both_read": papers <= {owners[cid] for cid in seen},
        "gold_read": gold <= seen,
        "both_verified": answered and complete and papers <= verified,
        "gold_cited": gold <= cited,
        "strict_success": pipeline_success([row])["success_rate_all_requested"] == 1,
    }


def summarize_papers(rows, cases, corpus, *, holdout=False):
    from eval.compare_agents import summarize

    chunks = catalogue(read_jsonl(corpus / "chunks.jsonl"))
    owners = {cid: r["paper_id"] for cid, r in chunks.items()}
    results = [paper_coverage(row, case, owners) for row, case in zip(rows, cases, strict=True)]
    if holdout:
        from eval.holdout import load_questions

        questions = {q["id"]: q for q in load_questions(corpus, entity=holdout == "entity_v1")}
        for row, item in zip(rows, results, strict=True):
            sources = trace_sources(questions[row["id"]], row["predicted_citations"], chunks)
            item["quotes_cited"] = bool(sources) and all(s["quote_rank"] for s in sources)
            ranges = cited_ranges(row, chunks)
            if ranges is not None:
                item["quotes_in_excerpts"] = all(
                    any(
                        chunks[cid]["paper_id"] == target["paper_id"]
                        and target["quote"] in chunks[cid]["text"][a:b]
                        for cid, spans in ranges.items()
                        for a, b in spans
                    )
                    for target in targets(questions[row["id"]], chunks)
                )
    return {
        **summarize(rows),
        "totals": {
            key: sum(item.get(key, False) for item in results)
            for key in dict.fromkeys(k for item in results for k in item)
        },
        "cases": [
            {"id": row["id"], "status": row["status"], "action": row["predicted_action"], **item}
            for row, item in zip(rows, results, strict=True)
        ],
    }
