"""Run the public E set with the checkout's production Agent and a recorded transport.

Run as an isolated script (-I). Only the provider is replaced. Historical drafts
came from a controlled-evidence experiment and cannot measure model quality.
"""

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

DATA = Path(__file__).resolve().parent / "data" / "E.jsonl"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load_cases(recordings):
    manifest = json.loads((recordings / "manifest.json").read_text())
    fixture = json.loads((recordings / "fixture.json").read_text())
    if digest(fixture) != manifest["fixture_sha256"]:
        raise ValueError("Recording fixture checksum mismatch")
    inputs = {r["id"]: r for r in fixture["rows"]}
    cases = []
    for line in DATA.read_text().splitlines():
        row = json.loads(line)
        key = row["source_turn_id"]
        record = json.loads((recordings / "optimized" / f"{key}.json").read_text())
        if (
            record["id"] != key
            or record["trace"]["user_message"] != row["query"]
            or inputs[key]["question"] != row["query"]
        ):
            raise ValueError(f"Unmatched recording for {key}")
        hashes = {
            p["chunk_id"]: digest([p["paper_id"], p["text"]]) for p in inputs[key]["evidence"]
        }
        cases.append((row, record, hashes))
    return manifest, cases


class RecordedTransport:
    """A fixed one-search policy. Never put fixture passages or labels in a tool result."""

    def __init__(self, record, hashes):
        self.stages = {s["stage"]: s["output"] for s in record["trace"]["stages"]}
        self.action = record["action"]
        self.hashes = hashes
        self.passages = {}
        self.condition = "no_search"
        self.draft = self.stages.get("Generate", {})

    def decision(self, passages):
        self.passages = {p["chunk_id"]: digest([p["paper_id"], p["text"]]) for p in passages}
        citations = self.draft.get("citations", [])
        if self.draft.get("source") == "safe_fallback":
            self.condition = "unavailable"
        elif self.action == "refuse":
            self.condition = "recorded_refusal"
        elif not citations or not all(
            c in self.hashes and self.passages.get(c) == self.hashes[c] for c in citations
        ):
            self.condition = "missing_evidence"
        else:
            self.condition = "matched"
        matched = self.condition == "matched"
        reflect = self.stages.get("Reflect", {})
        return {
            "action": self.action if matched else "refuse",
            "evidence_ids": citations if matched else [],
            "reason": self.condition,
            "missing_information": reflect.get("missing_information", "")
            if matched
            else self.condition,
            "answerable_information": reflect.get("answerable_information", "") if matched else "",
        }

    def __call__(self, system, messages, **request):
        from providers import AssistantTurn

        stage = (
            "Evidence"
            if "Collect evidence" in system
            else system.split("Execute only the ")[1].split(" contract")[0]
        )
        tools = []
        if stage == "Guardrails":
            value = dict(self.stages[stage])
            if value.get("assistant_request"):
                value["action"] = value["assistant_request"]
        elif stage == "NLU":
            value = self.stages[stage]
        elif stage == "Evidence" and not any(m["role"] == "tool" for m in messages):
            query = self.stages["NLU"]["standalone_query"]
            value = ""
            tools = [{"id": "read", "name": "search_papers", "input": {"query": query}}]
        elif stage == "Evidence":
            value = self.decision(json.loads(messages[-1]["content"])["passages"])
        elif stage == "Generate" and self.condition == "matched":
            value = self.draft["answer"]
        elif stage == "Grounding" and self.condition == "matched":
            audit = self.draft["grounding_validation"]
            value = {
                "action": audit["action"],
                "claims": [
                    {k: v for k, v in claim.items() if k in {"id", "kind", "supported", "reason"}}
                    for claim in audit["claims"]
                ],
            }
        else:
            raise ValueError(f"Unrecorded stage {stage} ({self.condition})")
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        yield AssistantTurn(text, tools, 0, 0, usage_reported=False)


def run_case(pipeline, row, record, hashes):
    from agent import AgentState

    transport = RecordedTransport(record, hashes)
    state = AgentState(messages=deepcopy(row["history"]), memory_mode="compressed")
    start = len(pipeline.client.usage_calls)
    with patch("pipeline.client.stream", transport):
        now = time.perf_counter()
        result = pipeline.run(row["query"], state)
        elapsed = (time.perf_counter() - now) * 1000
    calls = pipeline.client.usage_calls[start:]
    return {
        "id": row["id"],
        "condition": transport.condition,
        "action": result.action,
        "intent": result.intent,
        "status": result.trace.status,
        "returned": list(transport.passages),
        "citations": result.citations,
        "calls": [c["stage"] for c in calls],
        "call_errors": sum(c["status"] != "completed" for c in calls),
        "estimated_input_tokens": sum(c["estimated_input_tokens"] for c in calls),
        "latency_ms": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "corpus-dir", "cache-dir", "recordings", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("Run with python -I -B eval/replay_agent.py to isolate the source checkout")
    root = args.source_root.resolve()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(root))
    from pipeline.orchestrator import ResearchPipeline
    from retrieval.config import RetrievalConfig
    from retrieval.hybrid_search import HybridSearcher

    manifest, cases = load_cases(args.recordings)
    cfg = RetrievalConfig(corpus_dir=args.corpus_dir, cache_dir=args.cache_dir, device="cpu")
    config = {k: manifest[k] for k in ("model", "temperature", "thinking", "max_tokens")}
    retrieval = cfg.to_dict()
    for name in ("source_dir", "corpus_dir", "cache_dir"):
        retrieval[name] = str(getattr(cfg, name))
    config.update(online_enabled=False, retrieval=retrieval)
    searcher = HybridSearcher(cfg)
    pipeline = ResearchPipeline.with_native_provider(config, searcher=searcher)
    files = [
        cfg.chunks_path,
        cfg.dense_ids_path,
        cfg.dense_index_path,
        cfg.sparse_index_path,
        cfg.papers_meta_path,
    ]
    sources = [
        p
        for folder in ("", "domain", "retrieval", "pipeline")
        for p in (root / folder).glob("*.py")
    ]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    identity = {
        "source": digest({str(p.relative_to(root)): p.read_text() for p in sources}),
        "controls": {
            "protocol": "public-E-one-search-v1",
            "config": config,
            "inputs": digest(cases),
            "driver": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "corpus": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(identity, indent=2) + "\n")
    searcher.search("agent evaluation")
    with (args.output_dir / "per_sample.jsonl").open("x") as out:
        for row, record, hashes in cases:
            sample = run_case(pipeline, row, record, hashes)
            print(json.dumps(sample, ensure_ascii=False), file=out, flush=True)
            if sample["call_errors"] or sample["status"] != "ok":
                print(sample, flush=True)


if __name__ == "__main__":
    main()
