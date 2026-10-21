"""Evidence-backed domain memory, separate from generic message compaction."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

MEMORY_MODES = frozenset({"off", "on", "compressed"})
_LIST_FIELDS = (
    "confirmed_papers",
    "entities",
    "constraints",
    "comparison_targets",
    "unresolved_questions",
    "citations",
    "verified_facts",
)


def _marker(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except TypeError:
        return repr(value)


def _unique(values: Sequence[Any]) -> list[Any]:
    seen: set[str] = set()
    result: list[Any] = []
    for value in values:
        marker = _marker(value)
        if marker not in seen:
            seen.add(marker)
            result.append(value)
    return result


def _normalize(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE).strip()


def _is_traceable(value: str, source: str) -> bool:
    needle = _normalize(value)
    return bool(needle and f" {needle} " in f" {source} ")


def _valid_evidence(evidence: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in evidence:
        chunk_id = item.get("chunk_id")
        paper_id = item.get("paper_id")
        title = item.get("title")
        text = item.get("text")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (chunk_id, paper_id, title, text)
        ):
            continue
        assert isinstance(chunk_id, str)
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        valid.append(dict(item))
    return valid


@dataclass
class ResearchMemory:
    """Structured research memory with evidence-only writes and bounded compression."""

    mode: str = "compressed"
    confirmed_papers: list[dict[str, Any]] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    comparison_targets: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    verified_facts: list[dict[str, Any]] = field(default_factory=list)
    summary: list[dict[str, Any]] = field(default_factory=list)
    compressed: bool = False
    update_count: int = 0
    compression_count: int = 0
    compression_token_threshold: int = 512
    hard_item_limit: int = 1024

    def __post_init__(self) -> None:
        if self.mode not in MEMORY_MODES:
            raise ValueError(f"memory mode must be one of {sorted(MEMORY_MODES)}")
        for name in ("compression_token_threshold", "hard_item_limit"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.update_count, int) or self.update_count < 0:
            raise ValueError("update_count must be a non-negative integer")
        if not isinstance(self.compression_count, int) or self.compression_count < 0:
            raise ValueError("compression_count must be a non-negative integer")
        for name in (*_LIST_FIELDS, "summary"):
            if not isinstance(getattr(self, name), list):
                raise TypeError(f"{name} must be a list")

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any] | None,
        mode: str = "compressed",
    ) -> ResearchMemory:
        if value is not None and not isinstance(value, Mapping):
            raise TypeError("memory value must be a mapping or None")
        payload = deepcopy(dict(value or {}))
        if "schema_version" in payload and payload["schema_version"] != 2:
            raise ValueError("unsupported memory schema_version")
        if payload.get("schema_version") == 2 and not all(
            name in payload for name in ("active", "facts", "summary")
        ):
            raise ValueError("memory v2 requires active, facts and summary")
        if "active" in payload:
            active = payload.pop("active")
            if not isinstance(active, Mapping):
                raise TypeError("active must be a mapping")
            for name in _LIST_FIELDS:
                if name != "verified_facts":
                    payload[name] = active.get("papers" if name == "confirmed_papers" else name, [])
            payload["verified_facts"] = payload.pop("facts", [])
        elif isinstance(payload.get("verified_facts"), list):
            # Old excerpts are not audited answer claims. Preserve their provenance.
            payload["verified_facts"] = [
                {"id": "legacy-" + hashlib.sha256(_marker(item).encode()).hexdigest()[:16],
                 "text": item.get("excerpt", ""), "kind": "legacy_excerpt",
                 "source_chunk_ids": [item["chunk_id"]] if item.get("chunk_id") else [],
                 "source_paper_ids": [item["paper_id"]] if item.get("paper_id") else [],
                 "created_turn": None, "last_used_turn": None}
                for item in payload["verified_facts"] if isinstance(item, Mapping)
            ]
        payload["mode"] = mode
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: item for key, item in payload.items() if key in allowed})

    def _traceable_values(
        self,
        values: Any,
        source: str,
    ) -> list[str]:
        if not isinstance(values, list):
            return []
        return _unique(
            [
                item.strip()
                for item in values
                if isinstance(item, str)
                and item.strip()
                and _is_traceable(item, source)
            ]
        )

    def _enforce_hard_limit(self) -> None:
        for name in _LIST_FIELDS:
            values = getattr(self, name)
            setattr(self, name, values[-self.hard_item_limit :])

    def update(
        self,
        *,
        user_message: str,
        nlu: Mapping[str, Any],
        evidence: Sequence[Mapping[str, Any]],
        citations: Sequence[str],
        unresolved: bool = False,
        traceable_context: Sequence[Any] = (),
        generated: Mapping[str, Any] | None = None,
        turn_number: int | None = None,
    ) -> None:
        """Update from traceable NLU values and evidence actually cited by generation."""
        if self.mode == "off":
            return
        if not isinstance(nlu, Mapping):
            raise TypeError("nlu must be a mapping")
        if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
            raise TypeError("evidence must be a sequence")
        if not isinstance(citations, Sequence) or isinstance(citations, (str, bytes)):
            raise TypeError("citations must be a sequence")

        valid_evidence = _valid_evidence(
            [item for item in evidence if isinstance(item, Mapping)]
        )
        evidence_by_id = {item["chunk_id"]: item for item in valid_evidence}
        valid_citations = _unique(
            [
                citation.strip()
                for citation in citations
                if isinstance(citation, str) and citation.strip() in evidence_by_id
            ]
        )
        used = [evidence_by_id[citation] for citation in valid_citations]

        source_payload = {
            "user_message": user_message,
            "prior_memory": self.context(),
            "evidence": valid_evidence,
            "history": list(traceable_context),
        }
        source = _normalize(
            json.dumps(source_payload, ensure_ascii=False, sort_keys=True, default=str)
        )
        # Reuse the existing intent classifier to reset focus on a new task.
        # Historical claims remain available in facts, independently of active.
        if nlu.get("intent") == "new_search":
            for name in _LIST_FIELDS:
                if name != "verified_facts":
                    setattr(self, name, [])
        # On follow-ups, omitted fields preserve the preceding focus.
        for name, key in (("entities", "resolved_references"),
                          ("constraints", "constraints"),
                          ("comparison_targets", "comparison_targets")):
            values = self._traceable_values(nlu.get(key, []), source)
            if values:
                setattr(self, name, values)
        if used:
            self.confirmed_papers = _unique(
                [{"paper_id": item["paper_id"], "title": item["title"]} for item in used]
            )
            self.citations = valid_citations
        if not unresolved:
            self._record_claims(generated or {}, evidence_by_id, valid_citations,
                                turn_number if turn_number is not None else self.update_count + 1)
        message = (user_message or "").strip()
        if unresolved and message:
            self.unresolved_questions = _unique(self.unresolved_questions + [message])
        elif message:
            self.unresolved_questions = [
                question
                for question in self.unresolved_questions
                if question != message
            ]
        self.update_count += 1
        self._enforce_hard_limit()
        self.maybe_compress()

    def _record_claims(
        self, generated: Mapping[str, Any], evidence: Mapping[str, Mapping[str, Any]],
        citations: Sequence[str], turn: int,
    ) -> None:
        """Reuse the generation audit; never turn arbitrary evidence prefixes into facts."""
        audit = generated.get("grounding_validation", {})
        if not isinstance(audit, Mapping) or audit.get("valid") is not True:
            return
        if audit.get("action") != "answer" or audit.get("all_claims_covered") is not True:
            return
        answer = generated.get("answer", "")
        claims = audit.get("claims", [])
        if not isinstance(answer, str) or not isinstance(claims, list):
            return
        for claim in claims:
            if not isinstance(claim, Mapping) or claim.get("supported") is not True:
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text.strip() or text not in answer:
                continue
            refs = re.findall(r"\[([^\[\]/\s]+)/([^\[\]/\s]+)\]", text)
            if not refs or any(chunk not in citations or chunk not in evidence
                               or evidence[chunk]["paper_id"] != paper for paper, chunk in refs):
                continue
            chunks = sorted({chunk for _, chunk in refs})
            fact_id = "f-" + hashlib.sha256(_marker([text, chunks]).encode()).hexdigest()[:16]
            previous = next((f for f in self.verified_facts if f.get("id") == fact_id), None)
            if previous is not None:
                previous["last_used_turn"] = turn
                self.verified_facts.remove(previous)
                self.verified_facts.append(previous)
            else:
                self.verified_facts.append({
                    "id": fact_id, "text": text, "kind": "audited_claim",
                    "source_chunk_ids": chunks,
                    "source_paper_ids": sorted({paper for paper, _ in refs}),
                    "created_turn": turn, "last_used_turn": turn,
                })

    def maybe_compress(self) -> bool:
        """Compress only when compressed mode exceeds its configured threshold."""
        if (
            self.mode != "compressed"
            or self.estimated_tokens() <= self.compression_token_threshold
        ):
            return False
        return self.compress()

    def compress(
        self,
        *,
        max_papers: int = 24,
        max_entities: int = 32,
        max_constraints: int = 24,
        max_comparison_targets: int = 24,
        max_unresolved: int = 8,
        max_citations: int = 48,
        max_facts: int = 12,
    ) -> bool:
        """Bound all research fields while retaining recent keys and citation links."""
        if self.mode != "compressed":
            return False
        limits = {
            "confirmed_papers": max_papers,
            "entities": max_entities,
            "constraints": max_constraints,
            "comparison_targets": max_comparison_targets,
            "unresolved_questions": max_unresolved,
            "citations": max_citations,
            "verified_facts": max_facts,
        }
        for name, limit in limits.items():
            if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
                raise ValueError(f"{name} compression limit must be a positive integer")
            values = getattr(self, name)
            setattr(self, name, values[-limit:])
        # Keep complete claims: character truncation can remove qualifications.
        self.compressed = True
        self.compression_count += 1
        return True

    def to_dict(self) -> dict[str, Any]:
        # Legacy Python attribute names remain for caller compatibility; the wire
        # format has one authoritative representation, shared by prompts and saves.
        value = asdict(self)
        active = {("papers" if key == "confirmed_papers" else key): value.pop(key)
                  for key in _LIST_FIELDS if key != "verified_facts"}
        facts = value.pop("verified_facts")
        return {"schema_version": 2, **value, "active": active, "facts": facts}

    def context(self) -> dict[str, Any]:
        if self.mode == "off":
            return {}
        value = self.to_dict()
        return deepcopy({key: value[key] for key in ("active", "facts", "summary")})

    def estimated_tokens(self) -> int:
        if self.mode == "off":
            return 0
        serialized = json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, default=str
        )
        return max(1, (len(serialized) + 3) // 4)
