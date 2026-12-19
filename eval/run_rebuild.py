"""Resumable real-model experiments for the frozen 20-paper corpus.

Independent dialogues run concurrently; turns within a dialogue remain ordered.
Only public paper excerpts and test questions are sent to the selected provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from eval import reflection
from eval.checkpoints import experiment_identity, fingerprint, prepare_run
from eval.datasets import read_jsonl, validate_datasets, write_jsonl
from eval.execution import checked_prediction
from eval.metrics import pipeline_success
from eval.tool_cache import collect_turn, evidence_turn
from eval.run_evaluation import (
    MEMORY_MODES,
    RETRIEVAL_MODES,
    _failure,
    _runtime_config,
    _token_delta,
    _token_snapshot,
    require_index,
    run_boundary,
    run_dialogue,
    run_intent,
    run_reflect_case,
    run_rewrite,
    summarize_predictions,
    write_results,
)
from local_env import load_local_env
from pipeline.client import NativeProviderClient
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.model_versions import MODEL_REVISIONS

MODEL_CONFIG = {
    "model": "deepseek-flash",
    "max_tokens": 2048,
    "temperature": 0,
    "thinking": False,
}


class CachedClient(NativeProviderClient):
    """Persist successful stage calls so interruptions do not repeat paid work."""

    def __init__(self, directory):
        super().__init__(MODEL_CONFIG)
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def metered_stream(self, stage, **request):
        invoke = super().metered_stream
        if stage != "Evidence":
            yield from invoke(stage, **request)
            return
        turn, usage, cached = evidence_turn(
            self.directory, MODEL_CONFIG, request,
            lambda: collect_turn(invoke(stage, **request), self.usage_calls),
        )
        if cached:
            self.usage_calls.append({**usage, "cached": True})
            self.input_tokens += usage["input_tokens"] or 0
            self.output_tokens += usage["output_tokens"] or 0
        yield turn

    def complete(self, stage, prompt):
        key = hashlib.sha256(
            json.dumps([MODEL_CONFIG, stage, prompt], ensure_ascii=False).encode()
        ).hexdigest()
        path = self.directory / f"{key}.json"
        if path.exists():
            value = json.loads(path.read_text())
            self.usage_calls.append({**value["usage"], "cached": True})
            self.input_tokens += value["input_tokens"]
            self.output_tokens += value["output_tokens"]
            return value["text"]
        before = _token_snapshot(self)
        text = super().complete(stage, prompt)
        path.write_text(
            json.dumps({"text": text, "usage": self.usage_calls[-1], **_token_delta(self, before)}, ensure_ascii=False)
        )
        return text


class CachedSearcher:
    """Serialize CPU model inference and reuse identical retrieval requests."""

    def __init__(self, config):
        self.base = HybridSearcher(config)
        self.lock = threading.RLock()
        self.cache = {}

    def candidates(self, query, **kwargs):
        key = ("candidates", query, json.dumps(kwargs, sort_keys=True))
        with self.lock:
            if key not in self.cache:
                self.cache[key] = self.base.candidates(query, **kwargs)
            return [dict(x) for x in self.cache[key]]

    def rerank_candidates(self, query, candidates, top_k=None):
        key = ("rerank", query, tuple(x["chunk_id"] for x in candidates), top_k)
        with self.lock:
            if key not in self.cache:
                self.cache[key] = self.base.rerank_candidates(query, candidates, top_k)
            return [dict(x) for x in self.cache[key]]

    @property
    def chunks(self):
        with self.lock:
            return self.base.chunks

    @property
    def config(self):
        return self.base.config

    def passages(self, chunk_id, context=0):
        with self.lock:
            return self.base.passages(chunk_id, context)

    def search(self, query, top_k=10, mode="hybrid_rerank", **kwargs):
        key = ("search", query, top_k, mode, fingerprint(kwargs))
        with self.lock:
            if key not in self.cache:
                self.cache[key] = self.base.search(query, top_k, mode=mode, **kwargs)
            return [dict(row) for row in self.cache[key]]

    def catalogue(self, excluded_titles):
        with self.lock:
            return self.base.catalogue(excluded_titles)


def execute_unit(unit, output, config, searcher, e_by_source, experiment_id=None, strategy="tools"):
    name, kind, rows, mode = unit
    experiment_id = experiment_id or experiment_identity(config, {**MODEL_CONFIG, "strategy": strategy})
    unit_id = fingerprint([experiment_id, strategy, unit, e_by_source])
    target = output / "checkpoints" / f"{name}.json"
    if target.exists():
        checkpoint = json.loads(target.read_text())
        if (
            isinstance(checkpoint, dict)
            and checkpoint.get("experiment_id") == experiment_id
            and checkpoint.get("unit_id") == unit_id
        ):
            return checkpoint_predictions(checkpoint, target)
    client = CachedClient(output / "calls" / unit_id) if kind != "retrieval" else None
    if kind in {"intent", "rewrite", "boundary"}:
        data = output / "inputs" / name
        filename = {"intent": "I", "rewrite": "M", "boundary": "B"}[kind]
        write_jsonl(data / f"{filename}.jsonl", rows)
        predictions = {
            "intent": run_intent,
            "rewrite": run_rewrite,
            "boundary": run_boundary,
        }[kind](client, data)
    elif kind == "dialogue":
        predictions = run_dialogue(
            rows,
            mode,
            client,
            searcher,
            _runtime_config(MODEL_CONFIG, config),
            e_by_source,
            strategy=strategy,
        )
    elif kind == "retrieval":
        row = rows[0]
        try:
            hits = searcher.search(row["query"], top_k=10, mode=mode)
            predictions = [
                {
                    "id": row["id"],
                    "task": "retrieval",
                    "mode": mode,
                    "status": "ok",
                    "ground_truth_chunk_ids": row["ground_truth_chunk_ids"],
                    "retrieved_chunk_ids": [h["chunk_id"] for h in hits],
                }
            ]
        except Exception as exc:  # noqa: BLE001 - count failures and continue independent probes
            predictions = [
                _failure(
                    row,
                    "retrieval",
                    exc,
                    mode=mode,
                    ground_truth_chunk_ids=row["ground_truth_chunk_ids"],
                )
            ]
    elif kind == "reflect":
        predictions = [
            run_reflect_case(
                rows[0], mode, _runtime_config(MODEL_CONFIG, config), client, searcher
            )
        ]
    else:
        raise ValueError(f"unknown unit kind: {kind}")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".tmp")
    pending.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "unit_id": unit_id,
                "predictions": predictions,
                "predictions_sha256": fingerprint(predictions),
            },
            ensure_ascii=False,
        )
    )
    pending.replace(target)
    return predictions


def checkpoint_predictions(checkpoint, path):
    rows = checkpoint.get("predictions")
    if not rows or checkpoint.get("predictions_sha256") != fingerprint(rows):
        raise ValueError(f"Incomplete or corrupt checkpoint: {path}")
    return [checked_prediction(row) for row in rows]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=["components", "retrieval", "reflect", "pipeline", "all"],
        default="all",
    )
    parser.add_argument("--strategy", choices=("tools", "legacy", "planned"), default="tools")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("eval/results/rebuild-20261019")
    )
    args = parser.parse_args(argv)
    if args.suite != "retrieval":
        load_local_env()
    stats = validate_datasets(Path("eval/data"), Path("corpus/chunks.jsonl"))
    config = RetrievalConfig(cache_dir=args.cache_dir, batch_size=8, device=args.device)
    if args.suite != "components":
        require_index(config)
    experiment_id = experiment_identity(config, {**MODEL_CONFIG, "strategy": args.strategy})
    prepare_run(args.output_dir, experiment_id)
    searcher = CachedSearcher(config) if args.suite != "components" else None
    datasets = {
        n: read_jsonl(Path("eval/data") / f"{n}.jsonl")
        for n in ["M", "I", "R", "B", "E"]
    }
    e_by_source = {r["source_turn_id"]: r for r in datasets["E"]}
    units = []
    if args.suite in {"components", "all"}:
        for name, rows in [
            ("intent", datasets["I"]),
            ("rewrite", [r for r in datasets["M"] if r["requires_rewrite"]]),
            ("boundary", datasets["B"]),
        ]:
            units.extend((f"{name}-{r['id']}", name, [r], None) for r in rows)
    if args.suite in {"retrieval", "all"}:
        for mode in RETRIEVAL_MODES:
            units.extend(
                (f"retrieval-{mode}-{r['id']}", "retrieval", [r], mode)
                for r in datasets["R"]
            )
    if args.suite in {"pipeline", "all"}:
        groups = defaultdict(list)
        for row in datasets["M"]:
            groups[row["conversation_id"]].append(row)
        for mode in MEMORY_MODES:
            units.extend(
                (f"dialogue-{mode}-{key}", "dialogue", rows, mode)
                for key, rows in groups.items()
            )
    if args.suite in {"reflect", "pipeline", "all"}:
        probes = reflection.select_probes(datasets["M"])
        for mode in reflection.MODES:
            units.extend(
                (f"reflect-{mode}-{r['id']}", "reflect", [r], mode) for r in probes
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    requested = set()
    for _, kind, rows, mode in units:
        for row in rows:
            task = "memory" if kind == "dialogue" else kind
            requested.add((task, mode, row["id"]))
            if kind == "dialogue" and mode == "compressed" and row["id"] in e_by_source:
                requested.add(("e2e", None, e_by_source[row["id"]]["id"]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                execute_unit,
                u,
                args.output_dir,
                config,
                searcher,
                e_by_source,
                experiment_id,
                args.strategy,
            ): u[0]
            for u in units
        }
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 10 == 0 or index == len(units):
                print(f"{args.suite}: {index}/{len(units)} units", flush=True)
    # Include completed suites when invoked separately, retaining one row per task/mode/id.
    all_rows = []
    seen = set()
    for path in sorted((args.output_dir / "checkpoints").glob("*.json")):
        checkpoint = json.loads(path.read_text())
        if (
            isinstance(checkpoint, dict)
            and checkpoint.get("experiment_id") == experiment_id
        ):
            for row in checkpoint_predictions(checkpoint, path):
                key = row["task"], row.get("mode"), row["id"]
                if key in seen:
                    raise ValueError(f"Duplicate prediction {key} in {path}")
                seen.add(key)
                all_rows.append(row)
    if missing := requested - seen:
        raise ValueError(f"Missing predictions for requested units: {sorted(missing)}")
    summary = summarize_predictions(all_rows)
    for mode in MEMORY_MODES:
        rows = [r for r in all_rows if r["task"] == "memory" and r["mode"] == mode]
        if rows:
            summary[f"memory_answer_{mode}"] = {
                "turns": len(rows),
                "action_accuracy": sum(
                    r["status"] == "ok" and r["answer_or_refusal_ok"] for r in rows
                )
                / len(rows),
                "pipeline_success": pipeline_success(rows)[
                    "success_rate_all_requested"
                ],
                "turns_after_compression": sum(
                    r.get("compression_count", 0) > 0 for r in rows
                ),
            }
    memory_rows = [
        r
        for r in all_rows
        if r["task"] == "memory" and r["mode"] in {"on", "compressed"}
    ]
    memory_tokens = {
        mode: sum(
            r.get("input_tokens", 0) + r.get("output_tokens", 0)
            for r in memory_rows
            if r["mode"] == mode
        )
        for mode in ("on", "compressed")
    }
    if (
        all(memory_tokens.values())
        and all(r["status"] == "ok" for r in memory_rows)
        and {r["id"] for r in memory_rows if r["mode"] == "on"}
        == {r["id"] for r in memory_rows if r["mode"] == "compressed"}
        == {r["id"] for r in datasets["M"]}
    ):
        summary["compression_tokens"] = {
            **memory_tokens,
            "saving_vs_uncompressed": 1
            - memory_tokens["compressed"] / memory_tokens["on"],
        }
    run_config = {
        "experiment_id": experiment_id,
        "suite": args.suite,
        "timestamp": datetime.now(UTC).isoformat(),
        "model": MODEL_CONFIG,
        "evidence_strategy": args.strategy,
        "dataset_stats": stats,
        "dataset_provenance": "model-assisted; verbatim spans checked; human review pending",
        "retrieval_config": config.to_dict(),
        "model_revisions": MODEL_REVISIONS,
        "dataset_sha256": {
            name: hashlib.sha256(
                (Path("eval/data") / f"{name}.jsonl").read_bytes()
            ).hexdigest()
            for name in datasets
        },
        "corpus_selection_sha256": hashlib.sha256(
            Path("corpus/selection.json").read_bytes()
        ).hexdigest(),
        "e2e_protocol": "70 scored turns in 30 continuous four-turn dialogues",
        "reflect_protocol": "fixed annotated Query, bypass Guardrails/NLU only for component ablation; off / reflect without retry / reflect with one retry; first-pass gold-paper removal on 24 probes",
        "token_accounting": "logical input/output tokens, replayed calls included; call files retain provider usage",
    }
    write_results(args.output_dir, all_rows, summary, run_config)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return int(any(row["status"] != "ok" for row in all_rows))


if __name__ == "__main__":
    raise SystemExit(main())
