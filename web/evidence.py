"""Build a comparison from a completed turn, without running the pipeline again."""

import json
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from fastapi import HTTPException

from pipeline.citations import bind_answer
from pipeline.entities import PaperIndex, normalized
from web.bibliography import Reference, metadata_for, reference
from web.citation_views import claim_text
from web.documents import DocumentStore
from web.reader import read_page
from web.answer_markdown import answer_markdown
from web.search import AnswerText
from web.session_store import paper_scope
from web.store import Store


@dataclass(frozen=True)
class Passage:
    page: int
    quote: str


@dataclass
class Entry:
    citation_id: int
    claim: str
    verified: bool | None
    passages: list[Passage]
    notice: str
    joint: str = ""


@dataclass
class Paper:
    ref: Reference
    number: int | None
    entries: list[Entry] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    unmatched: bool = False
    outside_task: bool = False

    @property
    def notice(self) -> str:
        if self.outside_task:
            return "本轮未涉及"
        if self.unmatched:
            return "未匹配到引用"
        return "仅定位到论文" if self.number else "尚缺证据"


@dataclass
class Comparison:
    question: str
    answer: str
    papers: list[Paper]
    markdown: str = ""


class VisibleAnswer(AnswerText):
    def __init__(self) -> None:
        super().__init__()
        self.links: set[tuple[str, str]] = set()

    def handle_endtag(self, tag: str) -> None:
        if tag in {"p", "li", "pre", "div", "h1", "h2", "h3", "blockquote", "tr"}:
            self.parts.append("\n")
        else:
            super().handle_endtag(tag)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        super().handle_starttag(tag, attrs)
        if tag == "button" and not self.hidden:
            data = dict(attrs)
            self.links.add((data.get("data-citation") or "", data.get("data-reference") or ""))


def _records(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _audit(trace: dict[str, Any], action: str) -> dict[tuple[int, int, str, int, str], bool]:
    """Match each stored button to the original audit, including its claim and source."""
    for stage in reversed(_records(trace.get("stages"))):
        if stage.get("stage") != "Generate":
            continue
        output = stage.get("output")
        if stage.get("status") != "ok" or not isinstance(output, dict):
            break
        audit = output.get("grounding_validation")
        # A plan can downgrade the whole answer after individual claims passed the audit.
        # bind_answer checks the original audit's own action, validity and coverage separately.
        if not isinstance(audit, dict) or action not in ("answer", "partial_answer"):
            break
        try:
            bound = bind_answer(output["answer"], audit)
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            break
        return {
            (
                item.id,
                item.number,
                item.paper_id,
                item.claim.id,
                claim_text(item.claim.text),
            ): item.claim.supported
            for item in bound.citations
            if item.claim.kind == "paper" and item.claim.id > 0
        }
    return {}


def _passages(
    documents: DocumentStore, pid: str, entries: list[tuple[dict[str, Any], Entry]]
) -> None:
    # Cache within one paper and one request only. Never reuse text across document versions.
    @lru_cache(maxsize=16)
    def page(number: int, version: str) -> str:
        return str(read_page(documents, pid, number, version, layout=False)["text"])

    for item, entry in entries:
        version, locations = item.get("document_version"), item.get("locations")
        if item.get("precision") != "span" or not version or not locations:
            continue
        passages = []
        try:
            for loc in locations:
                n, start, end = loc["page"], loc["start"], loc["end"]
                if any(type(i) is not int for i in (n, start, end)) or n < 1 or start < 0:
                    raise ValueError
                text = page(n, version)
                if not start < end <= len(text) or not text[start:end].strip():
                    raise ValueError
                passages.append(Passage(n, text[start:end]))
        except HTTPException as exc:
            if exc.status_code != 409:
                raise
            entry.notice = "原文版本已变化"
        except (KeyError, IndexError, ValueError, TypeError, OSError, RuntimeError):
            entry.notice = "原文位置不可用"
        else:
            # A missing second span must never turn a multi-page citation into a shorter one.
            entry.passages = passages
            entry.notice = ""


@dataclass
class SavedTurn:
    question: str
    scope: list[str] | None
    result: dict[str, Any]
    refs: dict[str, dict[str, Any]]


def _turn(db: sqlite3.Connection, job_id: str) -> SavedTurn:
    row = db.execute(
        """SELECT j.status, j.input, j.result, s.paper_ids FROM jobs j
           JOIN sessions s ON s.id=j.session_id
           WHERE j.id=? AND j.kind='chat'""",
        (job_id,),
    ).fetchone()
    if row is None:
        raise KeyError(job_id)
    if row["status"] != "completed" or not row["result"]:
        raise HTTPException(409, "只能整理已完成的回答。")
    scope = paper_scope(row)
    if scope == []:
        raise HTTPException(409, "会话的论文范围已失效。")
    try:
        result = json.loads(row["result"])
    except ValueError as exc:
        raise HTTPException(409, "回答记录不可用。") from exc
    if not isinstance(result, dict):
        raise HTTPException(409, "回答记录不可用。")
    refs: dict[str, dict[str, Any]] = {}
    numbers: set[int] = set()
    for ref in _records(result.get("references")):
        pid, number = ref.get("paper_id"), ref.get("number")
        if (
            not isinstance(pid, str)
            or not pid
            or type(number) is not int
            or number < 1
            or number in numbers
            or pid in refs
            or (scope and pid not in scope)
        ):
            raise HTTPException(409, "回答引用与论文范围不一致。")
        refs[pid] = ref
        numbers.add(number)
    return SavedTurn(str(json.loads(row["input"]).get("question") or ""), scope, result, refs)


def cited_references(store: Store, job_id: str) -> list[Reference]:
    """BibTeX only needs the saved bibliography and local metadata, never traces or pages."""
    with store.connect() as db:
        refs = _turn(db, job_id).refs
        metadata = metadata_for(db, list(refs))
    return [reference(pid, metadata.get(pid, {}), saved) for pid, saved in refs.items()]


def unmatched_names(
    trace: dict[str, Any], question_text: str, refs: dict[str, dict[str, Any]]
) -> list[str]:
    """Older strategies retain names but no task ledger. Only compare visible, literal names."""
    for stage in reversed(_records(trace.get("stages"))):
        if stage.get("stage") != "NLU" or stage.get("status") != "ok":
            continue
        output = stage.get("output")
        names = output.get("comparison_targets") if isinstance(output, dict) else None
        if not isinstance(names, list) or len(names) < 2:
            return []
        citations = PaperIndex(
            {"paper_id": pid, "title": str(ref.get("title") or "")} for pid, ref in refs.items()
        )
        question = normalized(question_text)
        unmatched: dict[str, str] = {}
        for name in names:
            if not isinstance(name, str):
                continue
            key = normalized(name)
            if key and key in question and citations.lookup(name).paper_id is None:
                unmatched.setdefault(key, name.strip())
        return list(unmatched.values())
    return []


def _targets(
    trace: dict[str, Any], scope: list[str] | None
) -> tuple[dict[str, str], dict[str, list[str]], dict[str, list[str]]]:
    # Keep scoped papers without answers. Unscoped turns include only specific targets.
    plan = trace.get("plan")
    targets: dict[str, str] = {}
    missing: dict[str, list[str]] = {}
    unresolved: dict[str, list[str]] = {}
    for task in _records(plan.get("tasks") if isinstance(plan, dict) else None):
        pid, target = task.get("paper_id"), task.get("target")
        if not isinstance(target, str) or not target.strip():
            continue
        question = str(task.get("question") or "")[:200]
        if not isinstance(pid, str) or not pid:
            if not scope and not task.get("verified"):
                unresolved.setdefault(target, []).append(question)
            continue
        if scope and pid not in scope:
            continue
        targets[pid] = target
        if not task.get("verified") and question:
            missing.setdefault(pid, []).append(question)
    return targets, missing, unresolved


def _entries(
    turn: SavedTurn, trace: dict[str, Any], visible: VisibleAnswer
) -> dict[str, list[tuple[dict[str, Any], Entry]]]:
    result, refs = turn.result, turn.refs
    audit = _audit(trace, result.get("action", ""))
    by_paper: dict[str, list[tuple[dict[str, Any], Entry]]] = {}
    claims: dict[tuple[int, str], list[tuple[int, Entry]]] = {}
    seen: set[int] = set()
    for item in _records(result.get("citations")):
        pid, cid, number = item.get("paper_id"), item.get("id"), item.get("number")
        if (
            not isinstance(pid, str)
            or pid not in refs
            or type(cid) is not int
            or cid in seen
            or type(number) is not int
            or number != refs[pid]["number"]
            or (str(cid), str(number)) not in visible.links
        ):
            continue
        seen.add(cid)
        claim = str(item.get("claim") or "")
        claim_id = item.get("claim_id")
        supported = (
            audit.get((cid, number, pid, claim_id, claim)) if type(claim_id) is int else None
        )
        entry = Entry(cid, claim, supported, [], "仅定位到论文")
        by_paper.setdefault(pid, []).append((item, entry))
        if type(claim_id) is int and claim_id > 0 and claim:
            claims.setdefault((claim_id, claim), []).append((number, entry))
    # One audit may cover a compound claim supported by several papers together.
    for group in claims.values():
        sources = sorted({n for n, _ in group})
        if len(sources) > 1:
            for _, entry in group:
                entry.joint = "共同引用 " + " ".join(f"[{n}]" for n in sources)
    return by_paper


def comparison(store: Store, documents: DocumentStore, job_id: str) -> Comparison:
    with store.connect() as db:
        turn = _turn(db, job_id)
        row = db.execute("SELECT trace FROM job_traces WHERE job_id=?", (job_id,)).fetchone()
        try:
            trace = json.loads(row["trace"]) if row else {}
        except (TypeError, ValueError):
            trace = {}
        if not isinstance(trace, dict):
            trace = {}
        targets, missing, unresolved = _targets(trace, turn.scope)
        ids = dict.fromkeys([*turn.refs, *(turn.scope or []), *targets])
        metadata = metadata_for(db, list(ids))

    visible = VisibleAnswer()
    visible.feed(str(turn.result.get("answer_html") or ""))
    visible.close()
    by_paper = _entries(turn, trace, visible)
    papers = []
    for pid in ids:
        saved = turn.refs.get(pid, {})
        meta = metadata.get(pid, {"title": targets.get(pid, "论文已移除")})
        record = reference(pid, meta, saved)
        entries = by_paper.get(pid, [])
        if entries:
            _passages(documents, pid, entries)
        papers.append(
            Paper(
                record,
                saved.get("number"),
                [e for _, e in entries],
                missing.get(pid, []),
                outside_task=bool(turn.refs and not saved and pid not in targets),
            )
        )
    for target, gaps in unresolved.items():
        papers.append(Paper(reference("", {}, {"title": target}), None, gaps=gaps))
    if not targets and not unresolved and not turn.scope:
        for name in unmatched_names(trace, turn.question, turn.refs):
            papers.append(Paper(reference("", {}, {"title": name}), None, unmatched=True))
    markdown = answer_markdown(turn.result.get("answer_html") or "")
    if warning := turn.result.get("coverage_warning"):
        from web.note_export import markdown_literal

        markdown = "> " + markdown_literal(warning) + "\n\n" + markdown
    return Comparison(turn.question, "".join(visible.parts).strip(), papers, markdown)
