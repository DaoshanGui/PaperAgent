"""Evidence decisions for the controlled reflection experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from domain.contracts import CompletionClient
from pipeline.evidence import _validated_records
from pipeline.prompt_context import _context_instruction, prompt_json
from pipeline.structured import (
    StageCompletionError,
    StageParseError,
    _required_string,
    _string_list,
    structured_completion,
)
from pipeline.understanding import _normalize_for_traceability
from retrieval.query import SPARSE_QUERY_INSTRUCTION, english_sparse_query

REFLECT_ACTIONS = frozenset({"answer", "partial_answer", "retrieve_again", "clarify", "refuse"})


def _reflect_schema(value: dict[str, Any]) -> dict[str, Any]:
    action = value.get("action")
    if action not in REFLECT_ACTIONS:
        raise ValueError(f"action must be one of {sorted(REFLECT_ACTIONS)}")
    sufficient = value.get("sufficient")
    if not isinstance(sufficient, bool):
        raise TypeError("sufficient must be boolean")
    if sufficient != (action == "answer"):
        raise ValueError("sufficient must be true exactly when action is answer")
    missing = value.get("missing_information")
    rewritten_query = value.get("rewritten_query")
    if not isinstance(missing, str):
        raise TypeError("missing_information must be a string")
    if not isinstance(rewritten_query, str):
        raise TypeError("rewritten_query must be a string")
    missing = missing.strip()
    rewritten_query = rewritten_query.strip()
    if action != "answer" and not missing:
        raise ValueError(f"{action} requires missing_information")
    if action == "retrieve_again" and not rewritten_query:
        raise ValueError("retrieve_again requires rewritten_query")
    if action != "retrieve_again" and rewritten_query:
        raise ValueError("rewritten_query is only allowed for retrieve_again")
    return {
        "sufficient": sufficient,
        "action": action,
        "missing_information": missing,
        "rewritten_query": rewritten_query,
        "sparse_query_en": english_sparse_query(rewritten_query, value.get("sparse_query_en"))
        if action == "retrieve_again"
        else "",
        "reason": _required_string(value.get("reason"), "reason"),
        "answerable_information": _required_string(
            value.get("answerable_information"), "answerable_information"
        )
        if action == "partial_answer"
        else "",
    }


def _reflect_refusal(reason: str, missing_information: str, **metadata: Any) -> dict[str, Any]:
    return {
        "sufficient": False,
        "action": "refuse",
        "missing_information": missing_information,
        "rewritten_query": "",
        "reason": reason,
        "source": "safe_fallback",
        **metadata,
    }


@dataclass
class ReflectStage:
    """Make a validated evidence decision under an explicit retrieval budget."""

    client: CompletionClient | None

    def run(
        self,
        query: str,
        evidence: list[dict[str, Any]],
        attempt: int,
        max_second_retrievals: int,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized_query = _required_string(query, "query")
        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt <= 0:
            raise ValueError("attempt must be a positive integer")
        if (
            not isinstance(max_second_retrievals, int)
            or isinstance(max_second_retrievals, bool)
            or max_second_retrievals < 0
        ):
            raise ValueError("max_second_retrievals must be a non-negative integer")
        validated_evidence = _validated_records(evidence, "Reflect input")
        if not validated_evidence:
            if attempt <= max_second_retrievals:
                return {
                    "sufficient": False,
                    "action": "retrieve_again",
                    "missing_information": "no evidence was retrieved",
                    "rewritten_query": normalized_query,
                    "reason": "retry the deterministic retrieval once within budget",
                    "source": "rule",
                }
            return _reflect_refusal(
                "retrieval budget exhausted without evidence",
                "supporting evidence",
                source="rule",
            )
        if self.client is None:
            return {
                "sufficient": True,
                "action": "answer",
                "missing_information": "",
                "rewritten_query": "",
                "reason": "evidence is present; semantic reflection is unavailable",
                "source": "fallback",
            }
        compact_evidence = [
            {
                "chunk_id": item["chunk_id"],
                "paper_id": item.get("paper_id", ""),
                "title": item.get("title", ""),
                "section": item.get("section", ""),
                "text": str(item.get("text", ""))[:1200],
            }
            for item in validated_evidence
        ]
        prompt = (
            "Decide the scope of an answer to the original research question. General domain knowledge may "
            "explain background concepts, but paper-specific claims, comparisons and measurements need evidence. "
            "Use answer when all requested paper facts are supported. Use retrieve_again for missing "
            "paper evidence while another retrieval is available. On the final attempt, use partial_answer "
            "if evidence supports a useful part of the request: identify that part in answerable_information "
            "and the remaining gap in missing_information. Use refuse if the requested paper fact has no "
            "support; generic background alone is not an answer to a missing experimental result. "
            "For evidence-provenance questions, check which supplied passages support the referenced "
            "claims. A previous assistant statement is not proof. If some claims lack support, use the "
            "normal retry/partial_answer/refuse policy instead of treating missing evidence as an "
            "unspecified user question. "
            "When a supplied paper passage contradicts an earlier answer, explaining the error with "
            "the correct cited fact answers the provenance question. Use answer (or partial_answer "
            "if other requested parts remain missing) for that correction, rather than refusing just "
            "because the earlier assertion was false. "
            "Return ONLY JSON with sufficient:boolean, missing_information:string, "
            "action:answer|partial_answer|retrieve_again|clarify|refuse, rewritten_query:string, "
            "answerable_information:string, and a non-empty reason. "
            "sufficient must be true exactly for answer. A non-answer requires missing_information. "
            "Only retrieve_again may provide rewritten_query, which must materially differ from the current query.\n"
            "For answer or partial_answer, also return evidence_ids: the chunk_id values needed to write "
            "the answer, including passages needed for qualifiers or contradictions. Select the smallest "
            "set that covers the answerable scope; do not include unrelated chunks. Omission means all chunks.\n"
            "For retrieve_again, use rewritten_query as the query to translate. "
            + SPARSE_QUERY_INSTRUCTION
            + "\n"
            + _context_instruction(context or {})
            + f"Retrieval attempt: {attempt} of {max_second_retrievals + 1}\n"
            f"Query: {normalized_query}\n"
            f"Evidence: {prompt_json(compact_evidence)}"
        )

        def validate(value: dict[str, Any]) -> dict[str, Any]:
            decision = _reflect_schema(value)
            if decision["action"] in {"answer", "partial_answer"} and "evidence_ids" in value:
                selected = _string_list(value["evidence_ids"], "evidence_ids")
                known = {item["chunk_id"] for item in validated_evidence}
                if not selected or set(selected) - known:
                    raise ValueError("evidence_ids must select nonempty supplied chunk IDs")
                decision["evidence_ids"] = selected
            if decision["action"] == "retrieve_again" and _normalize_for_traceability(
                decision["rewritten_query"]
            ) == _normalize_for_traceability(normalized_query):
                raise ValueError("retrieve_again requires a materially rewritten query")
            return decision

        try:
            decision, attempts = structured_completion(self.client, "Reflect", prompt, validate)
        except StageParseError as exc:
            return _reflect_refusal(
                f"Reflect parsing failed: {exc}",
                "a validated evidence-sufficiency decision",
                parse_attempts=2,
            )
        except StageCompletionError as exc:
            return _reflect_refusal(
                str(exc),
                "a validated evidence-sufficiency decision",
                completion_attempts=exc.attempt,
            )
        if decision["action"] == "retrieve_again" and attempt > max_second_retrievals:
            return _reflect_refusal(
                "retrieval budget exhausted after the final evidence review",
                decision["missing_information"],
                source="policy",
                parse_attempts=len(attempts),
            )
        return {**decision, "source": "model", "parse_attempts": len(attempts)}
