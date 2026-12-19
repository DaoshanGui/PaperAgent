"""Small policy probes with deterministic answers and a native tool transport.

The evidence selector deliberately claims completion when one requested paper is
missing. This isolates the guard against overclaiming; it is not a quality estimate.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from eval.run_conversation_checks import synthetic_papers
from providers import AssistantTurn

PAPERS = {
    paper["paper_id"]: {
        **paper,
        "chunk_id": paper["paper_id"] + "-method",
        "section": "Methods",
        "chunk_index": 0,
    }
    for paper in synthetic_papers()
}
TARGETS = ["Cedar-RAG", "Birch-RAG"]


def fixture_cases():
    scenarios = [
        ("general", "What is retrieval?", [], [], "answer"),
        ("single", "Explain Cedar-RAG retrieval", ["cedar"], [], "answer"),
        ("compare", "Compare Cedar-RAG and Birch-RAG", ["cedar", "birch"], TARGETS, "answer"),
        ("missing", "Compare Cedar-RAG and Birch-RAG", ["cedar"], TARGETS, "partial_answer"),
        ("unsupported", "What latency does Cedar-RAG report?", ["cedar"], [], "refuse"),
    ]
    return [
        {
            "id": name,
            "query": query,
            "history": [],
            "intent": "new_search",
            "needs_retrieval": bool(sources),
            "comparison_targets": targets,
            "sources": sources,
            "expected_action": action,
            "ground_truth_chunk_ids": [PAPERS[key]["chunk_id"] for key in sources]
            if action != "refuse"
            else [],
        }
        for name, query, sources, targets, action in scenarios
    ]


class FixtureEnvironment:
    config = SimpleNamespace(result_top_k=5)

    def __init__(self, case):
        self.query = case["query"]
        self.targets = case["comparison_targets"]
        self.chunks = {PAPERS[key]["chunk_id"]: PAPERS[key] for key in case["sources"]}

    def candidates(self, query, **kwargs):
        return list(self.chunks.values())

    def search(self, query, top_k, *, filters, **kwargs):
        scope = filters.get("paper_ids")
        return [r for r in self.chunks.values() if not scope or r["paper_id"] in scope][:top_k]

    def rerank_candidates(self, query, candidates, top_k):
        return candidates[:top_k]

    def transport(self, system, messages, **kwargs):
        tools = []
        if "Collect evidence" in system:
            stage = "Evidence"
        else:
            stage = system.split("Execute only the ")[1].split(" contract")[0]
        if stage == "Guardrails":
            value = {
                "action": "allow",
                "reason": "research",
                "request": {
                    "search_source": "unspecified",
                    "result_count": None,
                    "import_requested": False,
                },
            }
        elif stage == "NLU":
            value = {
                "intent": "new_search",
                "standalone_query": self.query,
                "reason": "research",
                "needs_retrieval": bool(self.chunks),
                "knowledge_mode": "paper" if self.chunks else "general",
                "comparison_targets": self.targets,
                "resolved_references": [],
                "constraints": [],
            }
        elif stage == "Evidence" and not any(m["role"] == "tool" for m in messages):
            value = ""
            tools = [{"id": "read", "name": "search_papers", "input": {"query": self.query}}]
        elif stage in {"Reflect", "Evidence"}:
            refusal = "latency" in self.query
            value = {
                "action": "refuse" if refusal else "answer",
                "sufficient": not refusal,
                "evidence_ids": [] if refusal else list(self.chunks),
                "reason": "checked the methods",
                "missing_information": "latency" if refusal else "",
                "rewritten_query": "",
            }
        elif stage == "Generate":
            lines = {
                "cedar": "Cedar-RAG uses a gate [cedar/cedar-method].",
                "birch": "Birch-RAG always retrieves [birch/birch-method].",
            }
            value = (
                "\n\n".join(lines[r["paper_id"]] for r in self.chunks.values())
                or "Retrieval finds relevant documents."
            )
        elif stage == "Grounding":
            value = {
                "action": "answer",
                "claims": [
                    {"kind": "paper", "id": i + 1, "supported": True}
                    for i in range(len(self.chunks))
                ],
            }
        else:
            raise ValueError(f"Unexpected call in fixture: {stage}")
        text = value if isinstance(value, str) else json.dumps(value)
        yield AssistantTurn(text, tools, 0, 0, usage_reported=False)
