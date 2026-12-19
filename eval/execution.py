"""Interpret actual stage traces independently of the user-facing answer action."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval import reflection
from pipeline.trace import TurnTrace


def execution_record(trace: TurnTrace) -> dict[str, Any]:
    """Keep failure diagnostics even when a pipeline fallback produced a normal action."""
    stages = [stage for stage in trace.stages if stage.status != "skipped"]
    tools = [s for s in stages if s.stage == "EvidenceTool"]
    retrievals = [s for s in stages if s.stage == "Retrieve"]
    if tools or any(
        s.stage == "Reflect"
        and isinstance(s.output, Mapping)
        and s.output.get("source") in {"evidence_loop", "evidence_error"}
        for s in stages
    ):
        strategy = "PlannedEvidenceLoop" if trace.strategy == "planned" else "LocalEvidenceLoop"
    elif any("attempt" in s.meta for s in retrievals):
        strategy = "EvidenceRefiner"
    elif any(
        isinstance(s.input, Mapping) and s.input.get("mode") == "catalogue" for s in retrievals
    ):
        strategy = "catalogue"
    elif retrievals:
        strategy = "unknown"
    else:
        strategy = "none"

    errors = [s for s in stages if s.status not in {"ok", "degraded"}]
    degraded = [s for s in stages if s.status == "degraded"]
    if errors or trace.status not in {"ok", "degraded"}:
        status = "failed"
    elif degraded or trace.status == "degraded":
        status = "degraded"
    else:
        status = "ok"

    planned = trace.strategy == "planned"
    actual = {
        "tools": "LocalEvidenceLoop",
        "planned": "PlannedEvidenceLoop",
        "legacy": "EvidenceRefiner",
    }
    mismatch = trace.strategy is not None and (
        trace.strategy not in actual
        or (strategy not in {"none", "catalogue"} and strategy != actual[trace.strategy])
        or (planned and tools and not (trace.plan and trace.plan.get("tasks")))
    )
    if mismatch:
        status = "failed"
    generation = next(
        (s.output for s in stages if s.stage == "Generate" and isinstance(s.output, Mapping)), {}
    )
    record = {
        "status": status,
        "trace_status": trace.status,
        "configured_strategy": trace.strategy,
        "evidence_strategy": strategy,
        "tool_call_count": len(tools),
        "successful_tool_calls": sum(s.status == "ok" for s in tools),
        "grounding_passed": generation.get("grounding_validation", {}).get("valid"),
        "citation_valid": generation.get("citation_validation", {}).get("valid"),
        "retrieval_attempts": len(tools or retrievals),
        "tool_calls": [s.meta.get("tool") for s in tools],
    }
    if mismatch:
        record["error"] = "Configured and observed evidence strategies differ"
    elif errors or degraded:
        stage = (errors or degraded)[0]
        output = stage.output if isinstance(stage.output, dict) else {}
        reason = (
            stage.error or output.get("generation_error") or output.get("reason") or stage.status
        )
        record["error"] = f"{stage.stage}: {reason}"
    elif status != "ok":
        record["error"] = f"pipeline status: {trace.status}"
    return record


def checked_prediction(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Check saved receipts as well as fresh results. Never rewrite the source row."""
    if row.get("status") != "ok":
        return row
    if row.get("trace_status", "ok") != "ok":
        status = "degraded" if row["trace_status"] == "degraded" else "failed"
        return {**row, "status": status, "error": "inconsistent pipeline status"}
    if row.get("task") != "reflect":
        return row
    try:
        trace = TurnTrace.from_dict(row["trace"])
        execution = execution_record(trace)
        calls = row["candidate_calls"]
        if (
            type(calls) is not int
            or calls != row["retrieval_attempts"]
            or not row["expected_action"]
            or not row["predicted_action"]
            or row["answer_or_refusal_ok"] != (row["predicted_action"] == row["expected_action"])
            or row["evidence_strategy"] != "EvidenceRefiner"
            or any(row.get(key) != value for key, value in execution.items())
        ):
            raise ValueError("inconsistent reflection receipt")
        error = reflection.path_error(trace, row["mode"], calls)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        error = f"invalid reflection receipt: {exc}"
    if error:
        return {
            **row,
            "status": "failed",
            "error": error,
            "answer_or_refusal_ok": False,
        }
    return row
