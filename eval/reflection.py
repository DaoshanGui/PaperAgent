"""Controlled reflection ablation shared by the resumable and one-shot runners."""

from __future__ import annotations

from pipeline.orchestrator import ResearchPipeline
from pipeline.trace import TurnTrace

MODES = ("off", "no_retry", "on")


def select_probes(rows):
    return [
        row
        for row in rows
        if row["requires_second_retrieval"]
        or row["refusal_reason"] == "insufficient_evidence"
    ]


class FirstPassRemoval:
    """Controlled retry probe: hide the gold paper only in the first retrieval."""

    def __init__(self, searcher, excluded):
        self.searcher = searcher
        self.excluded = set(excluded)
        self.calls = 0
        self.removed_ids = []

    def candidates(self, query, **kwargs):
        self.calls += 1
        hits = self.searcher.candidates(query, **kwargs)
        if self.calls != 1 or not self.excluded:
            return hits
        self.removed_ids = [
            h["chunk_id"] for h in hits if h["paper_id"] in self.excluded
        ]
        return [h for h in hits if h["paper_id"] not in self.excluded]

    def rerank_candidates(self, *args, **kwargs):
        return self.searcher.rerank_candidates(*args, **kwargs)


class NoReflection:
    def run(self, query, evidence, attempt=1, max_second_retrievals=0, *, context=None):
        sufficient = bool(evidence)
        return {
            "sufficient": sufficient,
            "action": "answer" if sufficient else "refuse",
            "missing_information": "" if sufficient else "no evidence",
            "rewritten_query": "",
            "reason": "Reflect disabled for ablation",
            "source": "ablation",
        }


class ComponentGuard:
    """Hold routing fixed when isolating retrieval and reflection effects."""

    def run(self, user_message, memory, history=()):
        return {
            "action": "allow",
            "reason": "controlled component experiment",
            "source": "experiment_control",
        }


class ComponentNLU:
    def __init__(self, row):
        self.row = row

    def run(
        self, user_message, history, memory, *, request_scope=None, online_enabled=False
    ):
        return {
            "intent": self.row["intent"],
            "standalone_query": self.row["standalone_query"],
            "resolved_references": self.row["resolved_references"],
            "constraints": self.row["required_constraints"],
            "comparison_targets": self.row["comparison_targets"],
            "needs_retrieval": True,
            "reason": "fixed annotated Query for component ablation",
            "source": "experiment_control",
        }


def controlled_pipeline(runtime, client, searcher, row, mode):
    if mode not in MODES:
        raise ValueError(f"unknown reflection mode: {mode}")
    excluded = (
        {cid.split(":")[0] for cid in row["ground_truth_chunk_ids"]}
        if row["requires_second_retrieval"]
        else set()
    )
    probe = FirstPassRemoval(searcher, excluded)
    pipeline = ResearchPipeline.build(runtime, client=client, searcher=probe, strategy="legacy")
    pipeline.guardrails = ComponentGuard()
    pipeline.nlu = ComponentNLU(row)
    pipeline.refiner.max_second_retrievals = int(mode == "on")
    if mode == "off":
        pipeline.refiner.reflect = NoReflection()
    return pipeline, probe


def path_error(trace: TurnTrace, mode: str, calls: int) -> str | None:
    """A completed job alone is insufficient evidence that the intervention ran."""
    if mode not in MODES:
        return f"unknown reflection mode: {mode}"
    stages = [s for s in trace.stages if s.status == "ok"]
    for name in ("Guardrails", "NLU"):
        if not any(
            s.stage == name and s.output.get("source") == "experiment_control"
            for s in stages
        ):
            return f"{name} did not run under experiment control"
    if not 1 <= calls <= (2 if mode == "on" else 1):
        return f"unexpected retrieval count for {mode}: {calls}"
    observed = [
        (s.stage, s.meta.get("attempt"))
        for s in stages
        if s.stage in {"Retrieve", "Rerank", "Reflect", "EvidenceTool"}
    ]
    expected = [
        (name, attempt)
        for attempt in range(1, calls + 1)
        for name in ("Retrieve", "Rerank", "Reflect")
    ]
    if observed != expected:
        return f"expected Retrieve/Rerank/Reflect per attempt, got {observed}"
    for stage in stages:
        if stage.stage != "Reflect":
            continue
        source = stage.output.get("source")
        allowed = {"ablation"} if mode == "off" else {"model", "rule", "policy"}
        if source not in allowed or stage.input["max_second_retrievals"] != int(
            mode == "on"
        ):
            return f"unexpected Reflect configuration for {mode}: {source}"
        if (stage.output["action"] == "retrieve_again") != (
            stage.meta["attempt"] < calls
        ):
            return "retrieval count does not match Reflect decisions"
    return None
