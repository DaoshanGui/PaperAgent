"""Paired agent runs. The default suite is local and never loads provider credentials."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from agent import AgentState
from config import has_api_key, load_config
from eval.agent_fixtures import FixtureEnvironment, fixture_cases
from eval.checkpoints import experiment_identity, fingerprint
from eval.datasets import read_jsonl, validate_datasets
from eval.metrics import pipeline_success, status_counts
from eval.run_evaluation import _runtime_config, evaluate_turn, require_index
from pipeline.budget import DEFAULTS
from pipeline.client import NativeProviderClient
from pipeline.evidence import EvidenceStrategy
from pipeline.evidence_loop import TOOL_LIMIT
from pipeline.orchestrator import ResearchPipeline
from pipeline.usage import summarize_usage
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher


def run_pair(cases, config, searcher=None, strategies=tuple(EvidenceStrategy)):
    """Recreate state and client per arm; rotate run order across cases."""
    for index, row in enumerate(cases):
        offset = index % len(strategies)
        for strategy in strategies[offset:] + strategies[:offset]:
            fixture = FixtureEnvironment(row) if searcher is None else None
            client = NativeProviderClient(config, transport=fixture.transport if fixture else None)
            state = AgentState(messages=deepcopy(row["history"]), memory_mode="compressed")
            agent = ResearchPipeline.build(
                config, client=client, searcher=fixture or searcher, strategy=strategy
            )
            started = perf_counter()
            try:
                checks = evaluate_turn(row, agent, state)
            except Exception as exc:
                checks = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                }
            usage = summarize_usage(client.usage_calls)
            yield {
                "id": row["id"],
                "task": "e2e",
                "strategy": str(strategy),
                "expected_action": row["expected_action"],
                **checks,
                "usage": usage,
            }


def summarize(rows, rates=None):
    """Keep failed rows in denominators and report missing usage rather than charging zero."""
    latency = sorted(r["latency_ms"] for r in rows)
    usage = [r["usage"] for r in rows]
    complete = all(item["reported_calls"] == item["call_count"] for item in usage)
    in_tokens = sum(item["input_tokens"] for item in usage) if complete else None
    out_tokens = sum(item["output_tokens"] for item in usage) if complete else None
    answers = [r for r in rows if r["expected_action"] in {"answer", "partial_answer"}]
    refusals = [r for r in rows if r["expected_action"] == "refuse"]
    return {
        "requested": len(rows),
        **status_counts(rows),
        "pipeline_success_all_requested": pipeline_success(rows)["success_rate_all_requested"],
        "expected_answers": len(answers),
        "false_refusals": sum(
            r["status"] == "ok" and r["predicted_action"] == "refuse" for r in answers
        ),
        "expected_refusals": len(refusals),
        "false_answers": sum(
            r["status"] == "ok" and r["predicted_action"] in {"answer", "partial_answer"}
            for r in refusals
        ),
        "audited": sum(r.get("grounding_passed") is not None for r in rows),
        "audit_passes": sum(r.get("grounding_passed") is True for r in rows),
        "tool_calls": sum(r.get("tool_call_count", 0) for r in rows),
        "successful_tool_calls": sum(r.get("successful_tool_calls", 0) for r in rows),
        "model_calls": sum(item["call_count"] for item in usage),
        "unreported_calls": sum(item["call_count"] - item["reported_calls"] for item in usage),
        "estimated_input_tokens": sum(
            c["estimated_input_tokens"] for item in usage for c in item["calls"]
        ),
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "estimated_cost": (rates[0] * in_tokens + rates[1] * out_tokens) / 1e6
        if rates and complete
        else None,
        "latency_ms_p50": latency[math.ceil(len(rows) * 0.5) - 1],
        "latency_ms_p95": latency[math.ceil(len(rows) * 0.95) - 1],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        action="store_true",
        help="Run the full E set with the configured paid provider.",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--rates", type=float, nargs=2, metavar=("INPUT_PER_M", "OUTPUT_PER_M"))
    args = parser.parse_args(argv)
    if args.rates and any(not math.isfinite(x) or x < 0 for x in args.rates):
        parser.error("Expected finite non-negative prices per million tokens")
    if args.provider and not args.output_dir:
        parser.error("Choose --output-dir for the paid E suite")
    if args.output_dir and args.output_dir.exists():
        parser.error("Choose a new --output-dir to preserve all prior results")
    searcher = None
    config = {"model": "scripted", "online_enabled": False}
    cases = fixture_cases()
    if args.provider:
        retrieval = RetrievalConfig(device="cpu", cache_dir=args.cache_dir)
        require_index(retrieval)
        validate_datasets(Path("eval/data"), retrieval.chunks_path)
        cases = read_jsonl(Path("eval/data/E.jsonl"))
        config = _runtime_config(
            load_config(), retrieval, online_enabled=False, temperature=0, thinking=False
        )
        if not has_api_key(config):
            parser.error("Provider credentials required")
        searcher = HybridSearcher(retrieval)
    meta = {
        "suite": "E" if args.provider else "scripted",
        "model": config["model"],
        "cases_sha256": fingerprint(cases),
        "cost_rates_per_million": args.rates,
        "semantic_review": "not_evaluated",
        "strategies": list(EvidenceStrategy),
        "planned_limits": {key: asdict(value) for key, value in DEFAULTS.items()},
        "tools_max_calls": TOOL_LIMIT,
        "configured_caps": config.get("agent_budget", {}),
    }
    if args.provider:
        meta.update(
            temperature=config["temperature"],
            thinking=config["thinking"],
            max_tokens=config.get("max_tokens"),
            legacy_retries=retrieval.max_second_retrievals,
        )
        meta["experiment_id"] = experiment_identity(retrieval, meta)
    if args.output_dir:
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "run_config.json").write_text(json.dumps(meta, indent=2))
    rows = []
    for row in run_pair(cases, config, searcher):
        rows.append(row)
        if args.output_dir:
            with (args.output_dir / "per_sample.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        s.value: summarize([r for r in rows if r["strategy"] == s], args.rates)
        for s in EvidenceStrategy
    }
    print(json.dumps({**meta, "summary": summary}, indent=2))
    if args.output_dir:
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return int(any(r["status"] != "ok" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
