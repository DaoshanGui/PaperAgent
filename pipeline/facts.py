"""Write only reviewed paper claims linked to evidence from this turn."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from domain.models import Claim


def record_claims(
    facts: list[dict[str, Any]],
    claims: Sequence[Claim],
    evidence: Mapping[str, Mapping[str, Any]],
    citations: Sequence[str],
    turn: int,
) -> None:
    for claim in claims:
        text, refs = claim.text, claim.sources
        if not claim.supported or claim.kind != "paper" or not text.strip():
            continue
        if not refs or any(
            chunk not in citations or chunk not in evidence or evidence[chunk]["paper_id"] != paper
            for paper, chunk in refs
        ):
            continue
        chunks = sorted({chunk for _, chunk in refs})
        spans = [
            {
                **span,
                "paper_id": paper,
                "chunk_id": cid,
                "document_version": evidence[cid]["document_version"],
                "evidence_version": evidence[cid]["evidence_version"],
            }
            for paper, cid in refs
            for span in evidence[cid].get("source_spans", [])
        ]
        identity = [text, chunks, spans] if spans else [text, chunks]
        fact_id = (
            "f-"
            + hashlib.sha256(
                json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
        )
        previous = next((f for f in facts if f.get("id") == fact_id), None)
        if previous is not None:
            previous["last_used_turn"] = turn
            facts.remove(previous)
            facts.append(previous)
        else:
            facts.append(
                {
                    "id": fact_id,
                    "text": text,
                    "kind": "audited_claim",
                    "source_chunk_ids": chunks,
                    **({"source_spans": spans} if spans else {}),
                    "source_paper_ids": sorted({paper for paper, _ in refs}),
                    "created_turn": turn,
                    "last_used_turn": turn,
                }
            )
