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


def run(args):
    rows = public_cases(args.corpus_dir)
    if args.only:
        rows = [row for row in rows if row["id"] == args.only]
    sys.path.insert(0, str(args.source_root.resolve()))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import httpx
    import openai

    from agent import AgentState
    from local_env import load_local_env
    from pipeline.orchestrator import ResearchPipeline
    from providers import get_api_key
    from retrieval.config import RetrievalConfig
    from retrieval.hybrid_search import HybridSearcher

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
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    limit = RequestLimit(root, args.max_requests)
    metadata = {
        "cases": [row["id"] for row in rows],
        "public": PUBLIC,
        "runtime": runtime,
        "max_requests": limit.limit,
        "sdk_retries": 0,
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
    parser.add_argument("--max-requests", type=int, required=True, choices=range(1, 31))
    parser.add_argument("--ranking", choices=("hybrid_rerank", "evidence_rerank"),
                        help="Use an explicit arm of the controlled ranking comparison")
    parser.add_argument("--only", choices=CASES, help="Single-case follow-up, excluded from paired scoring")
    if not sys.flags.isolated:
        parser.error("Run with python -I -B eval/provider_sample.py")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
