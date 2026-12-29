"""Opt-in paid smoke test. Run with -I, a trusted checkout and the frozen public corpus only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

CASES = ("E-030", "E-008", "E-001", "E-028", "E-003", "E-029")
MODEL = "deepseek-flash"
DATA = Path(__file__).resolve().with_name("data") / "E.jsonl"
PUBLIC = {
    "E.jsonl": "2b5d8280e1c7f9a7425488c7d868cc57527de8de25433ff792d4dc5754ad4e3a",
    "chunks.jsonl": "0b5037ca72c06d166584c17967e22aedf830137ca0713652d86d7bb16235c719",
    "papers_meta.jsonl": "59f1c2eb17d2b3d5ea454a5ba3273cf470eea27990788ceed414d10859a2110a",
}


def public_cases(corpus):
    for name, checksum in PUBLIC.items():
        path = DATA if name == DATA.name else corpus / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Expected the frozen public {name}")
    questions = {item["id"]: item for item in map(json.loads, DATA.read_text().splitlines())}
    return [questions[key] for key in CASES]


class RequestLimit:
    """Reserve each HTTP attempt on disk before transmission. No redirect or SDK retry."""

    def __init__(self, root, limit):
        self.root = root
        self.limit = limit
        self.used = 0
        self.stopped = False

    def reserve(self, request):
        if (
            self.stopped
            or self.used >= self.limit
            or request.method != "POST"
            or str(request.url) != "https://api.deepseek.com/chat/completions"
        ):
            self.stopped = True
            raise RuntimeError("Outside the permitted endpoint or request budget")
        self.used += 1
        with (self.root / f"request-{self.used:02}.json").open("x") as receipt:
            json.dump({"case": self.case, "number": self.used}, receipt)

    def observe(self, response):
        if response.status_code != 200:
            self.stopped = True
            print("HTTP", response.status_code, flush=True)


MULTI_CASES = ("E-029", "E-032", "E-035", "E-038", "E-042", "E-046", "E-069")
R_PAIRS = ((2, 7), (32, 52), (62, 67), (82, 97))
R_SHA = "ef21387fa1fe5b632576662856cd7f59355ce55dab64db7a374f7a6f19159f89"


def paper_cases(corpus, *, holdout=False):
    """Keep the paper-disjoint final test separate from all development questions."""
    if holdout:
        from eval.holdout import load_questions

        return [
            {
                "id": row["id"], "query": row["query"], "history": [],
                "intent": "new_search", "needs_retrieval": True, "expected_action": "answer",
                "ground_truth_chunk_ids": row["ground_truth_chunk_ids"],
            }
            for row in load_questions(corpus, entity=holdout == "entity_v1")
            if len({part["paper_id"] for part in row["evidence"]}) > 1
        ]
    public_cases(corpus)
    path = DATA.with_name("R.jsonl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != R_SHA:
        raise ValueError("Expected the frozen R questions")
    rows = {r["id"]: r for r in map(json.loads, DATA.read_text().splitlines())}
    cases = [rows[key] for key in MULTI_CASES]
    questions = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    for i, pair in enumerate(R_PAIRS, 1):
        parts = [questions[f"R-{number:03}"] for number in pair]
        cases.append({
            "id": f"P-{i:03}", "intent": "new_search", "history": [],
            "needs_retrieval": True, "expected_action": "answer",
            "query": " ".join(row["query"] for row in parts),
            "ground_truth_chunk_ids": [q["ground_truth_chunk_ids"][0] for q in parts],
        })
    return cases


def paper_controls(corpus, cases, *, holdout=False):
    return {
        "protocol": (
            "planned-entity-v1" if holdout == "entity_v1"
            else "planned-holdout-v1" if holdout else "planned-papers-v1"
        ),
        "questions": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        "index": {
            name: hashlib.sha256((corpus / name).read_bytes()).hexdigest()
            for name in ("faiss.index", "bm25.pkl", "chunk_ids.json", "index_manifest.json")
        },
    }


def holdout_public(holdout=True):
    from eval.holdout import ENTITY_SHA256, MANIFEST_SHA256

    if holdout == "entity_v1":
        return {"entity_v1/manifest.json": ENTITY_SHA256}
    return {"holdout_v1/manifest.json": MANIFEST_SHA256}


def run(args):
    # Pin the evaluation package to this driver even when replaying an older checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import eval as evaluation

    if Path(evaluation.__file__).resolve().parent != DATA.parent.parent:
        raise ValueError("Wrong evaluation package")
    sys.path[0] = str(args.source_root.resolve())
    planned = args.paper_tasks or args.paper_holdout
    if planned:
        rows = paper_cases(args.corpus_dir, holdout=args.paper_holdout)
    else:
        rows = public_cases(args.corpus_dir)
    if args.only:
        rows = [row for row in rows if row["id"] == args.only]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import httpx
    import openai

    from agent import AgentState
    from local_env import load_local_env
    from pipeline.orchestrator import ResearchPipeline
    from providers import get_api_key
    from retrieval.config import RetrievalConfig
    from retrieval.hybrid_search import HybridSearcher

    if Path(sys.modules[ResearchPipeline.__module__].__file__).resolve().parents[1] != args.source_root.resolve():
        raise ValueError("Unexpected pipeline checkout")
    load_local_env(args.env_file)
    if not get_api_key("deepseek", {}):
        raise ValueError("Missing DeepSeek key")
    cfg = RetrievalConfig(corpus_dir=args.corpus_dir, cache_dir=args.cache_dir, device="cpu")
    runtime = {
        "model": MODEL,
        "online_enabled": False,
        "temperature": 0,
        "thinking": False,
        "max_tokens": 4096,
        "retrieval": {"corpus_dir": str(cfg.corpus_dir), "cache_dir": str(cfg.cache_dir)},
    }
    if args.ranking:
        runtime["ranking"] = args.ranking
    if planned:
        runtime["evidence_strategy"] = "planned"
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    limit = RequestLimit(root, args.max_requests)
    metadata = {
        "cases": [row["id"] for row in rows],
        "public": holdout_public(args.paper_holdout) if args.paper_holdout else PUBLIC,
        "runtime": runtime,
        "max_requests": limit.limit,
        "sdk_retries": 0,
    }
    if planned:
        metadata["controls"] = paper_controls(args.corpus_dir, rows, holdout=args.paper_holdout)
        metadata["pipeline"] = {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted((args.source_root / "pipeline").glob("*.py"))
        }
    (root / "manifest.json").write_text(json.dumps(metadata, indent=2))
    searcher = HybridSearcher(cfg)
    searcher.search("agent evaluation")
    factory = openai.OpenAI

    with httpx.Client(
        follow_redirects=False,
        timeout=75,
        event_hooks={"request": [limit.reserve], "response": [limit.observe]},
    ) as http:

        def client(**kwargs):
            return factory(**kwargs, max_retries=0, http_client=http, timeout=75)

        with patch.object(openai, "OpenAI", client):
            for row in rows:
                if limit.used >= limit.limit or limit.stopped:
                    break
                limit.case = row["id"]
                before = limit.used
                state = AgentState(messages=deepcopy(row["history"]), memory_mode="compressed")
                pipeline = ResearchPipeline.with_native_provider(runtime, searcher=searcher)
                started = time.perf_counter()
                try:
                    result = pipeline.run(row["query"], state)
                    record = {
                        "action": result.action,
                        "intent": result.intent,
                        "answer": result.answer,
                        "citations": result.citations,
                        "evidence": result.evidence,
                        "needs_retrieval": state.retrieval_state.get("needs_retrieval", False),
                        "trace": result.trace.to_dict(),
                        "status": result.trace.status,
                    }
                except Exception as exc:
                    record = {"status": "failed", "error_type": type(exc).__name__}
                calls = pipeline.client.usage_calls
                record.update(
                    id=limit.case,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    requests=limit.used - before,
                    calls=calls,
                )
                (root / f"{limit.case}.json").write_text(json.dumps(record, ensure_ascii=False))
                print(limit.case, record["status"], record.get("action"), limit.used, flush=True)
                if any(c["status"] == "error" for c in calls):
                    limit.stopped = True
    if limit.stopped or not all((root / f"{key}.json").exists() for key in metadata["cases"]):
        raise SystemExit(
            "Incomplete run. Inspect receipts and results before any further requests."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "corpus-dir", "cache-dir", "output-dir", "env-file"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--max-requests", type=int, required=True)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--entity-holdout", dest="paper_holdout", action="store_const", const="entity_v1",
                       help="Use the sealed, paper-disjoint entity suite")
    suite.add_argument("--paper-holdout", action="store_const", const="holdout_v1",
                       help="Final paired check on the separate public multi-paper H questions")
    suite.add_argument("--paper-tasks", action="store_true",
                        help="Run the public planned comparison suite instead of the six-case smoke test")
    parser.add_argument("--ranking", choices=("hybrid_rerank", "evidence_rerank"),
                        help="Use an explicit arm of the controlled ranking comparison")
    parser.add_argument("--only", choices=CASES, help="Single-case follow-up, excluded from paired scoring")
    if not sys.flags.isolated:
        parser.error("Run with python -I -B eval/provider_sample.py")
    args = parser.parse_args()
    cap = 18 * (len(MULTI_CASES) + len(R_PAIRS)) if args.paper_tasks else 30
    if args.paper_holdout:
        cap = 18 * 4
    if not 1 <= args.max_requests <= cap or ((args.paper_tasks or args.paper_holdout) and args.only):
        parser.error(f"Use a budget of 1..{cap} and reserve --only for the smoke suite")
    run(args)


if __name__ == "__main__":
    main()
