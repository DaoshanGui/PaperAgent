"""Per-question evidence ledger. A search hit alone never verifies a claim."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from domain.errors import InvalidData
from domain.models import GroundingResult
from pipeline.budget import TurnBudget


@dataclass
class EvidenceTask:
    id: str
    question: str
    target: str
    paper_id: str | None = None
    acquired: list[str] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    verified: list[str] = field(default_factory=list)

    def label(self) -> str:
        raw = f"{self.target}（{self.question}）" if self.target else self.question
        # Task text is quoted data, never a new citation or Markdown control.
        return re.sub(r"[\[\]<>*_~\x60\\#\r\n]", " ", raw).strip()[:200]

    def accepts(self, row: Mapping[str, Any]) -> bool:
        return not self.target or row["paper_id"] == self.paper_id


def questions(nlu: Mapping[str, Any]) -> list[str]:
    query = nlu["standalone_query"]
    parts = nlu.get("subquestions") or re.split(r"[?？;；\n]+", query)
    return list(dict.fromkeys(q.strip() for q in parts if q.strip())) or [query]


def task_kind(nlu: Mapping[str, Any], route: str) -> str:
    if route != "evidence":
        return "catalogue" if route == "catalogue" else "direct"
    targets = nlu.get("comparison_targets") or nlu.get("resolved_references", [])
    query = nlu["standalone_query"]
    if re.search(
        r"综述|综合分析|研究方案|启发|synthesi[sz]|literature review|implications", query, re.I
    ):
        return "synthesis"
    if len(targets) >= 2 or re.search(r"比较|对比|compare|contrast", query, re.I):
        return "compare"
    if len(questions(nlu)) > 1 or re.search(
        r"深入|详细|推导|in depth|in detail|derive", query, re.I
    ):
        return "deep"
    return "simple"


def paper_for(target: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    """Do not attribute a shared title prefix to an arbitrary paper."""
    exact, prefixes = set(), set()
    for row in rows:
        name, title, pid = target.casefold(), row["title"].casefold(), row["paper_id"]
        if name in {title, pid.casefold()}:
            exact.add(pid)
        elif name == re.split(r"[:：]", title, 1)[0].strip():
            prefixes.add(pid)
    matches = exact or prefixes
    return str(next(iter(matches))) if len(matches) == 1 else None


@dataclass
class ResearchPlan:
    kind: str
    tasks: list[EvidenceTask]
    budget: TurnBudget
    updates: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def build(cls, nlu: Mapping[str, Any], route: str, budget: TurnBudget) -> ResearchPlan:
        kind = task_kind(nlu, route)
        budget.configure(kind)
        tasks: list[EvidenceTask] = []
        if route == "evidence":
            targets = nlu.get("comparison_targets") or []
            for target in targets or [""]:
                for question in questions(nlu):
                    tasks.append(EvidenceTask(str(len(tasks) + 1), question, target))
        return cls(kind, tasks, budget)

    def resolve(
        self, catalogue: Iterable[Mapping[str, Any]], references: Iterable[str] = ()
    ) -> set[str]:
        targets = {t.target for t in self.tasks if t.target}
        papers = {r["paper_id"]: r for r in catalogue}
        if not targets:
            # Resolved names can also be methods or metrics. Only infer a comparison
            # from at least two distinct, unambiguous papers in the catalogue.
            names: dict[str, str] = {}
            for name in references:
                pid = paper_for(name, papers.values())
                if pid:
                    names.setdefault(pid, name)
            if len(names) < 2:
                return set()
            questions_by_paper = [
                (pid, name, t.question) for pid, name in names.items() for t in self.tasks
            ]
            self.tasks = [
                EvidenceTask(str(i), question, name, pid)
                for i, (pid, name, question) in enumerate(questions_by_paper, 1)
            ]
            return set(names)
        identities = {name: paper_for(name, papers.values()) for name in targets}
        for task in self.tasks:
            task.paper_id = identities.get(task.target)
        return {pid for pid in identities.values() if pid}

    def observe(self, tool: str, rows: list[dict[str, Any]]) -> None:
        for task in self.tasks:
            for row in rows:
                if task.accepts(row) and row["chunk_id"] not in task.acquired:
                    task.acquired.append(row["chunk_id"])
        self.updates.append(
            {
                "tool": tool,
                "candidates": {t.id: list(t.acquired) for t in self.tasks},
                "unread": [t.id for t in self.tasks if not t.acquired],
            }
        )

    def prompt(self) -> list[dict[str, Any]]:
        return [
            {
                "id": t.id,
                "paper": t.target,
                "paper_id": t.paper_id,
                "question": t.question,
                "read_ids": t.acquired,
            }
            for t in self.tasks
        ]

    def select(self, decision: dict[str, Any], coverage: Any) -> dict[str, Any]:
        """Constrain a model's proposed coverage to passages actually read for each target."""
        allowed = decision["evidence_ids"]
        if coverage is None:
            coverage = {}
            # Only one research question per target can be inferred by paper identity.
            if len({t.question for t in self.tasks}) == 1:
                coverage = {t.id: [cid for cid in allowed if cid in t.acquired] for t in self.tasks}
        if not isinstance(coverage, dict) or set(coverage) - {t.id for t in self.tasks}:
            raise InvalidData("unknown evidence task")
        for task in self.tasks:
            ids = coverage.get(task.id, [])
            if not isinstance(ids, list) or any(
                cid not in task.acquired or cid not in allowed for cid in ids
            ):
                raise InvalidData("task references unselected or unrelated evidence")
        for task in self.tasks:
            if decision["action"] != "refuse":
                task.selected = list(dict.fromkeys(coverage.get(task.id, [])))
        matched = {cid for task in self.tasks for cid in task.selected}
        gaps = [task.label() for task in self.tasks if not task.selected]
        result = {**decision, "evidence_ids": [cid for cid in allowed if cid in matched]}
        if len(self.tasks) > 1:
            result["task_evidence"] = {
                t.id: {"question": t.question, "target": t.target, "ids": t.selected}
                for t in self.tasks
                if t.selected
            }
        if gaps:
            missing = decision.get("missing_information")
            if missing:
                gaps.insert(0, missing)
            supported = decision.get("answerable_information") or "、".join(
                t.label() for t in self.tasks if t.selected
            )
            result.update(
                action="partial_answer" if matched else "refuse",
                sufficient=False,
                missing_information="、".join(dict.fromkeys(gaps)),
                answerable_information=supported if matched else "",
            )
        return result

    def verify(self, grounding: GroundingResult) -> None:
        for task in self.tasks:
            task.verified.clear()
        for claim in grounding.claims:
            if not claim.supported or claim.kind != "paper":
                continue
            for paper, cid in claim.sources:
                possible = [
                    t
                    for t in self.tasks
                    if cid in t.selected and (not t.target or t.paper_id == paper)
                ]
                for task in possible:
                    # A shared passage does not prove every question it was selected for.
                    if claim.task_ids is None:
                        covered = len(possible) == 1
                    else:
                        covered = task.id in claim.task_ids
                    if covered and cid not in task.verified:
                        task.verified.append(cid)

    def gaps(self) -> list[str]:
        return [t.label() for t in self.tasks if not t.verified]

    def receipt(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tasks": [asdict(t) for t in self.tasks],
            "updates": self.updates,
            "gaps": self.gaps(),
            "budget": self.budget.receipt(),
        }
