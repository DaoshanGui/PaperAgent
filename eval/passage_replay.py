"""Replay only the initial tool phase on frozen, scoped multi-paper questions. No model API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.evidence import trace_sources
from eval.holdout import load_questions
from eval.provider_sample import paper_cases, paper_controls
from pipeline.budget import BudgetedClient, TurnBudget
from pipeline.evidence_loop import LocalEvidenceLoop
from pipeline.passages import SourceBook
from pipeline.planning import ResearchPlan
from pipeline.trace import TurnTrace
from providers import AssistantTurn
from retrieval.config import RetrievalConfig
from retrieval.evidence_ranking import EVIDENCE_MODE
from retrieval.hybrid_search import HybridSearcher


class RecordedSearches:
    """Replay frozen search hits. Only direct chunk reads access the local index."""

    def __init__(self, library, record, reads):
        self.config = library.config
        self.chunks = library.chunks
        self.passages = library.passages
        self.queries = {}
        self.sections = {}
        self.initial = {}
        for stage in record["trace"]["stages"]:
            if not stage["meta"].get("initial"):
                continue
            task = stage["meta"]["task_id"]
            query = stage["input"]["query"]
            papers = stage["input"]["filters"]["paper_ids"]
            ids = [r["chunk_id"] for r in stage["output"]]
            key = query, tuple(papers)
            acquired = reads["planned"][task]
            if (
                len(papers) != 1
                or key in self.initial
                or ids != reads["first"][task]
                or acquired[: len(ids)] != ids
                or len(acquired) != len(set(acquired))
                or any(self.chunks[i]["paper_id"] != papers[0] for i in acquired)
            ):
                raise ValueError("Ambiguous or changed initial search")
            self.initial[key] = ids
            self.sections[key] = acquired[len(ids) :]

    def search(self, query, top_k, *, filters, sparse_query, mode):
        key = query, tuple(filters["paper_ids"])
        if mode != EVIDENCE_MODE or key not in self.initial:
            raise ValueError("Unrecorded search")
        if filters == {"paper_ids": list(key[1])}:
            if top_k != self.config.result_top_k or key in self.queries:
                raise ValueError("Changed or repeated first search")
            self.queries[key] = sparse_query
            ids = self.initial[key]
        else:
            # The previous run stored acquired IDs, not scores. Its only section
            # search was an unseen abstract, with no overlap with the first hits.
            ids = self.sections.pop(key, [])
            sections = filters.get("sections", [])
            if (
                set(filters) != {"sections", "paper_ids"}
                or len(sections) != 1
                or sections[0].casefold() not in {"abstract", "摘要"}
                or key not in self.queries
                or self.queries[key] != sparse_query
                or top_k != 2
                or not ids
                or len(ids) > top_k
                or any(self.chunks[i]["section"] in sections for i in self.initial[key])
                or any(self.chunks[i]["section"] not in sections for i in ids)
            ):
                raise ValueError("No matching section search receipt")
        return [self.chunks[i] for i in ids]


class StopAfterReads:
    config = {"model": "offline"}

    def metered_stream(self, stage, **kwargs):
        yield AssistantTurn(
            json.dumps(
                {
                    "action": "refuse",
                    "evidence_ids": [],
                    "reason": "measurement only",
                    "missing_information": "no model judgment requested",
                }
            ),
            [],
            0,
            0,
            usage_reported=False,
        )


def measure_reads(record, searcher):
    """Re-run the archived task inputs. Do not feed any reference answers to the pipeline."""
    original = record["trace"]
    nlu = next(s["input"]["nlu"] for s in original["stages"] if s["stage"] == "Generate")
    plan = ResearchPlan.build(nlu, "evidence", TurnBudget({}))
    trace = TurnTrace(1, original["user_message"])
    meter = BudgetedClient(StopAfterReads(), plan.budget)
    loop = LocalEvidenceLoop(searcher, meter, ranking=EVIDENCE_MODE)
    result = loop.run(nlu, {}, [], trace, lambda *_a, **_kw: None, plan=plan)
    if result.reflection["source"] != "evidence_loop" or not plan.multi_paper:
        raise ValueError("No planned multi-paper run")
    before = [s for s in original["stages"] if s["meta"].get("initial")]
    tools = [s.to_dict() for s in trace.stages if s.stage == "EvidenceTool"]
    if not before or any(s["status"] != "ok" for s in before + tools):
        raise ValueError("Incomplete tool phase")
    for old, new in zip(before, tools[: len(before)], strict=True):
        if old["meta"]["tool"] != "search_papers" or any(
            old[k] != new[k] for k in ("input", "output", "meta")
        ):
            raise ValueError("Changed first search or paper assignment")
    initial = {s["meta"]["task_id"]: [r["chunk_id"] for r in s["output"]] for s in before}
    naive = {tid: list(ids) for tid, ids in initial.items()}
    for read in tools[len(before) :]:
        tid = read["meta"]["task_id"]
        if read["meta"]["tool"] == "retrieve_chunk":
            if read["input"]["applied_context"] and read["input"]["chunk_id"] not in initial[tid]:
                raise ValueError("Expanded an unread passage")
        elif not read["input"]["filters"].get("sections"):
            raise ValueError("Unexpected unrestricted search")
        naive[tid].extend(r["chunk_id"] for r in searcher.passages(initial[tid][0], 1))
    actual = {t.id: t.acquired for t in plan.tasks}
    if any(
        not set(initial[t.id]) <= set(t.acquired)
        or any(searcher.chunks[cid]["paper_id"] != t.paper_id for cid in t.acquired)
        for t in plan.tasks
    ):
        raise ValueError("First read lost or paper scope violated")
    if plan.budget.model_calls != 1 or plan.budget.estimated_calls != 1:
        raise ValueError("Expected one simulated decision prompt")
    return {"first": initial, "top_neighbor": naive, "planned": actual}, {
        "extra_tools": len(tools) - len(before),
        "extra_searches": sum(s["meta"]["tool"] == "search_papers" for s in tools[len(before) :]),
        "estimated_input_tokens": plan.budget.input_tokens,
        "decisions": next(
            (s.output["decisions"] for s in trace.stages if s.stage == "EvidenceBudget"), {}
        ),
    }


def scores(case, reads, chunks):
    ids = list(dict.fromkeys(cid for values in reads.values() for cid in values))
    gold = set(case["ground_truth_chunk_ids"])
    result = {"both": gold <= set(ids), "hits": len(gold.intersection(ids)), "read": len(ids)}
    if "evidence" in case:
        result["quotes"] = all(s["quote_rank"] for s in trace_sources(case, ids, chunks))
    return result


def check_offsets(reads, chunks):
    """Test every possible sentence marker, without predicting which one a model would cite."""
    rows = [chunks[cid] for cid in dict.fromkeys(cid for ids in reads.values() for cid in ids)]
    book = SourceBook(rows, {tid: {"ids": ids} for tid, ids in reads.items()}, 2400)
    split = 0
    for block in book.blocks:
        for sentence in block["sentences"]:
            marker, text = sentence["cite"], sentence["text"]
            _, parts = book.expand(marker)
            if not parts or any(
                p["paper_id"] != block["paper_id"]
                or any(p["chunk_id"] not in reads[tid] for tid in block["tasks"])
                for p in parts
            ):
                raise ValueError("Incorrect source assignment")
            if text != "".join(chunks[p["chunk_id"]]["text"][p["start"] : p["end"]] for p in parts):
                raise ValueError("Source text failed to round-trip")
            split += len(parts) > 1
    return {"markers": len(book.markers), "cross_chunk": split}


def replay(corpus, cache, recordings, suite, *, frozen_reads=None):
    holdout = {"public": False, "holdout": True, "entity": "entity_v1"}[suite]
    cases = paper_cases(corpus, holdout=holdout)
    manifest = json.loads((recordings / "manifest.json").read_text())
    if (
        manifest["controls"] != paper_controls(corpus, cases, holdout=holdout)
        or manifest["cases"] != [q["id"] for q in cases]
        or manifest["runtime"]["ranking"] != EVIDENCE_MODE
    ):
        raise ValueError("Changed question set, index or ranking policy")
    if holdout:
        data = {q["id"]: q for q in load_questions(corpus, entity=suite == "entity")}
        cases = [data[q["id"]] for q in cases]
    library = HybridSearcher(RetrievalConfig(corpus_dir=corpus, cache_dir=cache))
    frozen = None
    if frozen_reads is not None:
        frozen = json.loads(frozen_reads.read_text())["cases"]
        if [r["id"] for r in frozen] != manifest["cases"]:
            raise ValueError("Changed frozen case order or count")
    results = []
    for index, q in enumerate(cases):
        record = json.loads((recordings / (q["id"] + ".json")).read_text())
        if record["id"] != q["id"] or record["trace"]["user_message"] != q["query"]:
            raise ValueError("Mismatched recording")
        searcher = library
        if frozen is not None:
            searcher = RecordedSearches(library, record, frozen[index]["reads"])
        arms, counts = measure_reads(record, searcher)
        results.append(
            {
                "id": q["id"],
                **counts,
                **check_offsets(arms["planned"], searcher.chunks),
                **{name: scores(q, reads, searcher.chunks) for name, reads in arms.items()},
                "reads": arms,
            }
        )
    fields = ("extra_tools", "extra_searches", "estimated_input_tokens", "markers", "cross_chunk")
    summary = {k: sum(r[k] for r in results) for k in fields}
    for name in ("first", "top_neighbor", "planned"):
        summary[name] = {key: sum(row[name][key] for row in results) for key in results[0][name]}
    return {
        "searches": "recorded" if frozen is not None else "live_index",
        "questions": len(cases),
        "summary": summary,
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("public", "holdout", "entity"), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache-dir", type=Path, help="Recompute rankings with local models")
    source.add_argument("--frozen-reads", type=Path, help="Reuse search hits without inference")
    for name in ("corpus-dir", "recordings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = replay(
        args.corpus_dir, args.cache_dir, args.recordings, args.suite, frozen_reads=args.frozen_reads
    )
    with args.output.open("x") as f:
        json.dump(data, f, indent=2)
    print(args.suite, data["summary"])
