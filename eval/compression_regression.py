"""Offline storage and projection checks for all long-memory turns, without a QA judge."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from eval.datasets import read_jsonl
from eval.long_memory_data import DEFAULT_DATA, validate
from eval.run_long_memory import VARIANTS, replay_write
from pipeline.context_budget import ContextBudget
from pipeline.memory import ResearchMemory
from pipeline.memory_compression import SemanticMemoryCompressor
from retrieval.config import RetrievalConfig


def quote(text):
    """Remove only replay_write's redundant title. Paper identity stays in provenance."""
    return text.partition("》：")[2] if text.startswith("《") and "》：" in text else text


class VerbatimCompressor:
    """A deterministic provider substitute. Exercise proposal, audit, commit and retry logic."""

    model = "offline-verbatim"

    def complete(self, stage, prompt):
        if stage == "MemoryCompress":
            inputs = json.loads(prompt.rsplit("\nInputs: ", 1)[1])
            papers = defaultdict(list)
            for item in inputs:
                papers[tuple(item["source_paper_ids"])].append(item)
            result = {
                "summaries": [
                    {
                        "text": "\n".join(quote(r["text"]) for r in rows),
                        "input_ids": [r["id"] for r in rows],
                    }
                    for rows in papers.values()
                ]
            }
        elif stage == "MemoryCompressAudit":
            raw, proposal = prompt.rsplit("\nOriginal inputs: ", 1)[1].split(
                "\nProposed replacement: ", 1
            )
            inputs = {i["id"]: i for i in json.loads(raw)}
            summaries = []
            preserved = set()
            for index, group in enumerate(json.loads(proposal)["summaries"]):
                items = [inputs[k] for k in group["input_ids"]]
                exact = len({tuple(i["source_paper_ids"]) for i in items}) == 1 and group[
                    "text"
                ].splitlines() == [line for i in items for line in quote(i["text"]).splitlines()]
                summaries.append(
                    {"index": index, "supported": exact, "qualifiers_preserved": exact}
                )
                if exact:
                    preserved.update(group["input_ids"])
            result = {
                "summaries": summaries,
                "inputs": [{"id": key, "preserved": key in preserved} for key in inputs],
            }
        else:
            raise ValueError(stage)
        return json.dumps(result, ensure_ascii=False)


def retained(ref, context):
    return any(
        ref["support_quote"] in item["text"]
        and item["source_paper_ids"] == [ref["paper_id"]]
        and ref["chunk_id"] in item["source_chunk_ids"]
        for key in ("facts", "summary")
        for item in context.get(key, [])
    )


def exercise(rows, variant):
    mode = "compressed" if variant in ("rules", "semantic") else variant
    compressor = SemanticMemoryCompressor(VerbatimCompressor())
    budget = ContextBudget()
    counts = Counter()
    probes = {}
    failures = Counter()
    sessions = {}
    for row in rows:
        memory, history, prior = sessions.setdefault(
            row["conversation_id"],
            (ResearchMemory(mode, compression_token_threshold=512, recent_fact_limit=4), [], []),
        )
        counts["turns"] += 1
        if row["probe"]:
            view = budget.select(history, memory, query=row["query"])
            refs = row["references"]
            if any(
                r["support_quote"] in m["content"] or r["chunk_id"] in m["content"]
                for r in refs
                for m in view.history
            ):
                raise ValueError(f"Target leaked into recent messages: {row['id']}")
            probes[row["id"]] = all(retained(ref, view.memory) for ref in refs)
            history.extend(
                [
                    {"role": "user", "content": row["query"]},
                    {"role": "assistant", "content": "记忆探针已执行，结果单独记录。"},
                ]
            )
        else:
            prior.extend(row["references"])
            replay_write(memory, row, history)
            counts["rule_changes"] += int(memory.last_compression.get("changed", False))
            if variant == "semantic":
                compressor.run(memory, turn_number=row["turn"])
                report = memory.last_semantic_compression
                counts[report["status"]] += 1
                counts["compression_calls"] += report["calls"]
                if report["status"] == "failed":
                    failures[report["reason"]] += 1
                if report["status"] == "applied":
                    counts["recompressed"] += any(
                        i.startswith("summary:") for i in report["input_ids"]
                    )
        # Reopen each snapshot. Probe references never enter stored memory.
        restored = ResearchMemory.from_dict(json.loads(json.dumps(memory.to_dict())), mode)
        sessions[row["conversation_id"]] = restored, history, prior
        context = restored.context()
        if mode == "off":
            if context:
                raise ValueError("Memory disabled but context was exposed")
        else:
            if not all(retained(ref, context) for ref in prior):
                raise ValueError(f"Source or quotation lost at {row['id']}")
            if not all(retained(ref, {"facts": context["facts"]}) for ref in prior[-4:]):
                raise ValueError(f"Protected fact replaced at {row['id']}")
        counts["above_512"] += int(restored.estimated_tokens() > 512)

    return {
        **counts,
        "failures": dict(failures),
        "probes": len(probes),
        "visible": sum(probes.values()),
        "missing": [k for k, v in probes.items() if not v],
        "final_estimated_tokens": sum(m.estimated_tokens() for m, _, _ in sessions.values()),
    }


def evaluate():
    rows = read_jsonl(DEFAULT_DATA)
    stats = validate(rows, {r["chunk_id"]: r for r in read_jsonl(RetrievalConfig().chunks_path)})
    arms = {name: exercise(rows, name) for name in VARIANTS}
    return {"dataset": stats, "protocol": "verbatim-projection-v1", "arms": arms}


def main():
    result = evaluate()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    arms = result["arms"]
    if any(
        a["visible"] != (0 if name == "off" else result["dataset"]["probes"]) or a["failures"]
        for name, a in arms.items()
    ):
        raise SystemExit("Unexpected projection or failed compression")
    if not arms["semantic"].get("applied") or (
        arms["semantic"]["final_estimated_tokens"] >= arms["rules"]["final_estimated_tokens"]
    ):
        raise SystemExit("No effective compression")


if __name__ == "__main__":
    main()
