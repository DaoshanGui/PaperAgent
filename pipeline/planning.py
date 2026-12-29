"""Per-question evidence ledger. A search hit alone never verifies a claim."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from domain.errors import InvalidData
from domain.models import GroundingResult
from pipeline.budget import TurnBudget
from pipeline.entities import PaperIndex
from pipeline.paper_tasks import assign, focus_query


@dataclass
class EvidenceTask:
    id: str
    question: str
    target: str
    paper_id: str | None = None
    acquired: list[str] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    verified: list[str] = field(default_factory=list)
    sparse_query_en: str | None = None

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
    return PaperIndex(rows).lookup(target).paper_id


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
            targets = list(dict.fromkeys(nlu.get("comparison_targets") or []))
            if nlu.get("paper_tasks"):
                for item in nlu["paper_tasks"]:
                    tasks.append(
                        EvidenceTask(
                            str(len(tasks) + 1),
                            item["question"],
                            item["target"],
                            sparse_query_en=item.get("sparse_query_en"),
                        )
                    )
            else:
                for target, question in assign(targets, questions(nlu)):
                    tasks.append(EvidenceTask(str(len(tasks) + 1), question, target))
        return cls(kind, tasks, budget)

    def resolve(
        self,
        catalogue: Iterable[Mapping[str, Any]],
        references: Iterable[str] = (),
        *,
        bindings: Mapping[str, str | None] | None = None,
    ) -> set[str]:
        targets = {t.target for t in self.tasks if t.target}
        index = None if bindings is not None and targets else PaperIndex(catalogue)
        if not targets:
            assert index is not None
            # Resolved names can also be methods or metrics. Only infer a comparison
            # from at least two distinct, unambiguous papers in the catalogue.
            names: dict[str, str] = {}
            for name in references:
                pid = index.lookup(name).paper_id
                if pid:
                    names.setdefault(pid, name)
            if len(names) < 2:
                return set()
            pairs = assign(list(names.values()), [t.question for t in self.tasks])
            self.tasks = [
                EvidenceTask(str(i), question, name) for i, (name, question) in enumerate(pairs, 1)
            ]
            targets = set(names.values())
        if index is not None:
            identities = {name: index.lookup(name).paper_id for name in targets}
        else:
            # Recheck visibility in case an index generation was replaced mid-turn.
            assert bindings is not None
            visible = {row["paper_id"] for row in catalogue}
            identities = {
                name: bindings.get(name) if bindings.get(name) in visible else None
                for name in targets
            }
        distinct: dict[tuple[str | None, str, str], EvidenceTask] = {}
        for task in self.tasks:
            task.paper_id = identities[task.target]
            key = (task.paper_id, "" if task.paper_id else task.target, task.question)
            distinct.setdefault(key, task)
        self.tasks = list(distinct.values())
        for i, task in enumerate(self.tasks, 1):
            task.id = str(i)
        return {pid for pid in identities.values() if pid}

    @property
    def multi_paper(self) -> bool:
        return len({(t.paper_id, "" if t.paper_id else t.target) for t in self.tasks}) > 1

    def searches(self) -> list[tuple[str, dict[str, Any]]]:
        """Give every resolved paper one turn before taking a second question."""
        if not self.multi_paper:
            return []
        names = list(dict.fromkeys(t.target for t in self.tasks))
        queue: dict[str, list[EvidenceTask]] = {}
        for task in self.tasks:
            if task.paper_id:
                queue.setdefault(task.paper_id, []).append(task)
        # A cited passage may already have covered one paper on a follow-up.
        papers = sorted(queue, key=lambda pid: any(t.acquired for t in queue[pid]))
        searches = []
        for index in range(max(map(len, queue.values()), default=0)):
            for pid in papers:
                tasks = queue[pid]
                if index >= len(tasks):
                    continue
                task = tasks[index]
                query = focus_query(task.question, task.target, names)
                args: dict[str, Any] = {"query": query, "filters": {"paper_ids": [pid]}}
                if task.sparse_query_en and query == task.question:
                    args["sparse_query_en"] = task.sparse_query_en
                searches.append((task.id, args))
        return searches

    def observe(self, tool: str, rows: list[dict[str, Any]], *, task_id: str | None = None) -> None:
        for task in self.tasks:
            if task_id and task.id != task_id:
                continue
            for row in rows:
                if task.accepts(row) and row["chunk_id"] not in task.acquired:
                    task.acquired.append(row["chunk_id"])
        self.updates.append(
            {
                "tool": tool,
                **({"task_id": task_id} if task_id else {}),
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
            if len({(t.paper_id, t.target) for t in self.tasks}) == len(self.tasks):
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
        if matched:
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
