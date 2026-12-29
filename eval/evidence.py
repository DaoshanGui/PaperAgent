"""Evidence recovered from the indexed text, independent of the legacy ID hit metric."""

from __future__ import annotations

from collections import Counter

from eval.metrics import EVALUATION_STATUSES
from pipeline.citations import CITATION_PATTERN


def cited_ranges(row, chunks):
    """Check ordered occurrences before slicing any text from the sealed corpus."""
    stages = row.get("trace", {}).get("stages", [])
    output = next((s["output"] for s in stages if s["stage"] == "Generate"), {})
    audit = output.get("grounding_validation", {})
    if "source_ranges" not in audit or row["status"] != "ok":
        return None
    pairs = CITATION_PATTERN.findall(row["answer"])
    if (
        not audit.get("valid")
        or list(dict.fromkeys(cid for _, cid in pairs)) != row["predicted_citations"]
    ):
        raise ValueError("Citations do not match the approved answer")
    result = {}
    for (pid, cid), source in zip(pairs, audit["source_ranges"], strict=True):
        start, end = source["start"], source["end"]
        if (
            source["paper_id"] != pid
            or source["chunk_id"] != cid
            or cid not in chunks
            or chunks[cid]["paper_id"] != pid
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(chunks[cid]["text"])
        ):
            raise ValueError("Invalid citation range")
        result.setdefault(cid, set()).add((start, end))
    return {cid: sorted(spans) for cid, spans in result.items()}


def catalogue(chunks):
    by_id = {}
    for chunk in chunks:
        cid = chunk["chunk_id"]
        if not cid or cid in by_id or not chunk["paper_id"] or not chunk["text"].strip():
            raise ValueError(f"Invalid or duplicate chunk {cid!r}")
        by_id[cid] = chunk
    return by_id


def targets(question, chunks):
    """R has one labelled quote. Never assign a single quote to multiple papers."""
    ids = question["ground_truth_chunk_ids"]
    evidence = question.get("evidence")
    if evidence is None and len(ids) == 1 and question.get("support_quote"):
        evidence = [
            {
                "chunk_id": ids[0],
                "quote": question["support_quote"],
                "claim": question.get("reference_answer"),
            }
        ]
    if not evidence:
        return []
    if [part["chunk_id"] for part in evidence] != ids or len(set(ids)) != len(ids):
        raise ValueError("Evidence must cover each labelled ID exactly once")
    result = []
    for part in evidence:
        gold = chunks[part["chunk_id"]]
        quote = part["quote"]
        if not isinstance(quote, str) or not quote.strip() or quote not in gold["text"]:
            raise ValueError(f"Invalid source quote for {part['chunk_id']}")
        if part.get("paper_id", gold["paper_id"]) != gold["paper_id"]:
            raise ValueError("Source belongs to another paper")
        result.append({**part, "paper_id": gold["paper_id"]})
    return result


def trace_sources(question, ranked, chunks):
    """Match full, case-sensitive substrings in one same-paper chunk. Offsets are Unicode."""
    if len(set(ranked)) != len(ranked):
        raise ValueError("Duplicate retrieval result")
    hits = [chunks[cid] for cid in ranked]
    matches = []
    for item in targets(question, chunks):
        trace = {
            "target": item["chunk_id"],
            "paper_id": item["paper_id"],
            "paper_rank": None,
            "quote_rank": None,
        }
        for rank, hit in enumerate(hits, 1):
            if hit["paper_id"] != item["paper_id"]:
                continue
            trace["paper_rank"] = trace["paper_rank"] or rank
            start = hit["text"].find(item["quote"])
            if start >= 0:
                trace.update(
                    quote_rank=rank,
                    chunk_id=hit["chunk_id"],
                    start=start,
                    end=start + len(item["quote"]),
                )
                break
        matches.append(trace)
    return matches


def source_metrics(rows, ks=(1, 5, 10)):
    """Report both conditional and all-request rates. No annotation is not a miss."""
    counts = Counter({status: 0 for status in EVALUATION_STATUSES})
    totals = Counter()
    for row in rows:
        status = row.get("status")
        if status != "ok":
            counts[status if status in counts else "failed"] += 1
            continue
        traces = row.get("sources")
        if not traces or [r["target"] for r in traces] != row["ground_truth_chunk_ids"]:
            counts["unevaluable"] += 1
            continue
        counts["ok"] += 1
        for k in ks:
            for field in ("paper", "quote"):
                hits = sum(
                    t[field + "_rank"] is not None and 1 <= t[field + "_rank"] <= k for t in traces
                )
                totals[f"{field}_hit@{k}"] += hits > 0
                totals[f"{field}_all@{k}"] += hits == len(traces)
                totals[f"{field}_fraction@{k}"] += hits / len(traces)
            totals[f"chunk_all@{k}"] += set(row["ground_truth_chunk_ids"]).issubset(
                row["retrieved_chunk_ids"][:k]
            )
    result = {"requested": len(rows), "evaluated": counts["ok"], "status_counts": dict(counts)}
    for k in ks:
        for key in (
            "paper_hit",
            "paper_all",
            "paper_fraction",
            "quote_hit",
            "quote_all",
            "quote_fraction",
            "chunk_all",
        ):
            name = f"{key}@{k}"
            result[name] = totals[name] / counts["ok"] if counts["ok"] else None
            result[name + "_all_requested"] = totals[name] / len(rows) if rows else None
    return result
