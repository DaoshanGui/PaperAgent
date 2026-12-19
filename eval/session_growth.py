"""Reproducible offline Web-session replay using the same tools and SQLite store as a user turn."""

import json
import tempfile
from pathlib import Path

from domain.models import UserRequest
from eval.agent_fixtures import FixtureEnvironment, fixture_cases
from pipeline.client import NativeProviderClient
from pipeline.context_budget import ContextBudget
from pipeline.memory import ResearchMemory
from pipeline.orchestrator import ResearchPipeline
from providers import AssistantTurn
from web.app import Workspace
from web.check_sessions import inspect_workspace
from web.streaming import LiveJob

LIMIT = 1024
FACTS = 20


class Replay(FixtureEnvironment):
    """Keep the first nineteen results stale for hundreds of intervening turns."""

    def __init__(self, turn):
        super().__init__(fixture_cases()[1])
        self.query = f"Turn {turn:03d} — Explain Cedar-RAG, experiment {min(turn, FACTS)}"
        self.claim = (
            f"Experiment {min(turn, FACTS)} retrieves only after NEED [cedar/cedar-method]."
        )
        self.chunks["cedar-method"] = {
            **self.chunks["cedar-method"],
            "text": self.claim.split(" [")[0],
        }

    def transport(self, system, **kwargs):
        if "Execute only the Generate contract" in system:
            yield AssistantTurn(self.claim, [], 0, 0, usage_reported=False)
        else:
            yield from super().transport(system=system, **kwargs)


def replay(checkpoints=(100, 500)):
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        config = {
            "retrieval": {"corpus_dir": str(root / "corpus")},
            "context_budget_tokens": LIMIT,
            "model": "scripted",
        }

        def build(runtime):
            return ResearchPipeline.build(
                runtime,
                client=NativeProviderClient(runtime, transport=case.transport),
                searcher=case,
            )

        workspace = Workspace(config, root / "workspace", pipeline_factory=build)
        sid = workspace.store.create_session()["id"]
        with workspace.store.connect() as db:
            db.execute("UPDATE sessions SET state=? WHERE id=?", ('{"memory_mode":"on"}', sid))
        peak, previous, last_turn = 0, 0, 0
        for turn in range(1, max(checkpoints) + 1):
            case = Replay(turn)
            job = workspace.store.add_job("chat", {"question": case.query}, sid)
            workspace.live_jobs[job] = LiveJob()
            workspace.chat(job, sid, UserRequest(case.query), workspace.library.config)
            workspace.live_jobs.pop(job).finish()
            result = workspace.store.job(job)["result"]
            if result["action"] != "answer" or result["trace"]["status"] != "ok":
                raise RuntimeError(f"Turn {turn} failed: {result['trace']}")
            with workspace.store.connect() as db:
                saved = json.loads(
                    db.execute("SELECT trace FROM job_traces WHERE job_id=?", (job,)).fetchone()[0]
                )
                usage = saved["context_usage"]
                if usage["limit"] != LIMIT or usage["recent_messages"] > 6:
                    raise RuntimeError("Unexpected context allocation")
                peak = max(peak, usage["estimated_tokens"])
            if turn not in checkpoints:
                continue
            workspace.executor.shutdown()
            workspace = Workspace(config, root / "workspace", pipeline_factory=build)
            store = workspace.store
            state = json.loads(store.session(sid)["state"])
            facts = state["research_memory"]["facts"]
            expected = {Replay(i).claim for i in range(1, min(FACTS, turn) + 1)}
            if (
                {
                    f["text"]
                    for f in facts
                    if f["source_chunk_ids"] == ["cedar-method"]
                    and f["source_paper_ids"] == ["cedar"]
                }
                != expected
                or len(facts) != len(expected)
                or state["turn_count"] != turn
                or len(state["messages"]) != turn * 2
            ):
                raise RuntimeError("Conversation or qualified evidence did not survive restart")
            with store.connect() as db:
                count, size = db.execute(
                    "SELECT count(*), sum(length(CAST(trace AS BLOB))) FROM job_traces"
                ).fetchone()
                if count != turn:
                    raise RuntimeError("Missing trace")
            # A cold, explicit follow-up must actually bring the earliest result into budget.
            view = ContextBudget(LIMIT).select(
                state["messages"],
                ResearchMemory.from_dict(state["research_memory"], "on"),
                query="What did Cedar-RAG report in experiment 1?",
            )
            recalled = any(row["text"] == Replay(1).claim for row in view.memory["facts"])
            inventory = inspect_workspace(root / "workspace")
            results[str(turn)] = {
                "trace_bytes": size,
                "messages": len(state["messages"]),
                "facts_with_sources": len(facts),
                "peak_context_tokens": peak,
                "limit": LIMIT,
                "reopened": True,
                "first_fact_recalled": recalled,
                "inventory": inventory,
            }
            if (
                inventory["issues"]
                or not recalled
                or inventory["messages"] != turn * 2
                or inventory["research_facts"] != len(expected)
                or inventory["memory_snapshots"] != 2
                or not 0 < peak <= LIMIT
                or previous
                and size > previous * 1.1 * turn / last_turn
            ):
                raise RuntimeError(f"Session check failed: {results[str(turn)]}")
            last_turn = turn
            previous = size
        workspace.executor.shutdown()
    return results


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
