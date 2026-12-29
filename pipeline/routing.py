"""Resolve request scope and choose an operation independently of how evidence is collected."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pipeline.entities import resolve_query, specific_question
from pipeline.profile import parse_profile_turn, requested_focus
from pipeline.trace import TurnTrace
from pipeline.understanding import GuardrailsStage, NLUStage, guardrail_intent


@dataclass(frozen=True)
class Route:
    kind: Literal["direct", "catalogue", "evidence"]
    nlu: dict[str, Any]
    decision: dict[str, Any] | None = None


def resolve_profile(
    user_message: str, store: Any, trace: TurnTrace
) -> tuple[str, dict[str, str], dict[str, str], str | None]:
    if store is None:
        return user_message, {}, {}, None
    turn = parse_profile_turn(user_message)
    profile, notice, answer = turn.apply(store)
    if notice:
        trace.record("Profile", {}, {"notice": notice}, 0.0)
    if turn.local_only:
        return "", profile, {}, answer
    return turn.remaining, profile, requested_focus(profile, turn.remaining, turn.changes), None


def _nlu_fallback(user_message: str, *, intent: str, reason: str) -> dict[str, Any]:
    return {
        "intent": intent,
        "standalone_query": user_message.strip() or "clarify request",
        "resolved_references": [],
        "needs_retrieval": False,
        "reason": reason,
        "constraints": [],
        "comparison_targets": [],
        "source": "safe_fallback",
    }


def _reflect_route(intent: str, reason: str) -> dict[str, Any]:
    action = {
        "meta": "answer",
        "clarification": "clarify",
        "out_of_scope": "refuse",
    }.get(intent, "refuse")
    return {
        "sufficient": action == "answer",
        "action": action,
        "missing_information": "" if action == "answer" else reason,
        "rewritten_query": "",
        "reason": reason,
        "source": "deterministic_route",
    }


@dataclass
class RequestRouter:
    guardrails: GuardrailsStage
    nlu: NLUStage
    online_enabled: bool
    can_import: bool
    entity_rows: Callable[[], Iterable[Mapping[str, Any]]] | None = None
    scoped: bool = False

    def route(
        self,
        user_message: str,
        history: list[dict[str, Any]],
        memory_context: dict[str, Any],
        trace: TurnTrace,
        execute: Callable[..., Any],
    ) -> Route:
        guard_fallback = {
            "action": "clarify",
            "reason": "Guardrails failed before producing a safe decision",
            "source": "safe_fallback",
        }
        guard = execute(
            trace,
            "Guardrails",
            {"user_message": user_message},
            lambda: self.guardrails.run(user_message, memory_context, history),
            guard_fallback,
        )
        assistant_request = guard.get("assistant_request")
        intent = guardrail_intent(guard)
        if intent is not None:
            nlu = _nlu_fallback(user_message, intent=intent, reason=guard["reason"])
            if assistant_request:
                nlu.update(assistant_request=assistant_request, source="guardrails")
            for name in ("NLU", "Retrieve", "Rerank", "Reflect"):
                trace.skip(name, f"Guardrails routed request to {guard['action']}")
            reflection = _reflect_route(intent, guard["reason"])
            return Route("direct", nlu, reflection)

        nlu = execute(
            trace,
            "NLU",
            {
                "user_message": user_message,
                "history": history,
                "request": guard.get("request", {}),
            },
            lambda: self.nlu.run(
                user_message,
                history,
                memory_context,
                request_scope=guard.get("request"),
                online_enabled=self.online_enabled,
            ),
            _nlu_fallback(
                user_message,
                intent="clarification",
                reason="NLU failed before producing a safe decision",
            ),
        )
        # Source and requested actions come from the original request, never the rewrite.
        request = dict(guard.get("request", {}))
        nlu["request"] = request
        source = request.get("search_source", "unspecified")
        if source == "unspecified":
            source = "web" if self.online_enabled else "local"
        nlu["effective_source"] = source
        online_request = source in {"web", "both"} and nlu.get("request_type") == "paper_discovery"
        unavailable = ""
        if not self.online_enabled and (
            source in {"web", "both"} or request.get("import_requested")
        ):
            unavailable = (
                "此会话只查所选论文。如需联网查找或导入文献，请新建普通会话。"
                if self.scoped
                else "当前是本地模式。请打开输入框旁的“联网模式”开关，再发送这条请求。本次没有搜索网络或下载文献。"
            )
        elif self.online_enabled and request.get("import_requested") and not self.can_import:
            unavailable = "请在网页工作台使用自动导入功能。本次没有下载或导入文献。"
        elif request.get("import_requested") and nlu.get("request_type") != "paper_discovery":
            unavailable = "请说明要下载并导入的论文或研究主题。本次没有执行导入。"
        elif (
            self.online_enabled
            and source in {"web", "both"}
            and not online_request
            and request.get("search_source") != "unspecified"
        ):
            unavailable = "联网模式目前支持查找文献。请说明要查找的论文或研究主题。"
        if unavailable:
            trace.skip("Retrieve", unavailable)
            trace.skip("Rerank", "没有执行搜索")
            reflection = {
                "action": "unsupported",
                "sufficient": False,
                "missing_information": "",
                "rewritten_query": "",
                "reason": unavailable,
                "source": "capability",
            }
            trace.record("Reflect", {"request": request}, reflection, 0.0)
            return Route("direct", nlu, reflection)
        if nlu.get("request_type") == "paper_discovery":
            return Route("catalogue", nlu)
        if self.scoped and nlu["intent"] in {"new_search", "follow_up"}:
            nlu = {**nlu, "needs_retrieval": True, "knowledge_mode": "paper"}
        if (
            self.entity_rows is not None
            and nlu["intent"] in {"new_search", "follow_up"}
            and (nlu["needs_retrieval"] or specific_question(nlu["standalone_query"]))
        ):
            rows = self.entity_rows
            resolution = execute(
                trace,
                "PaperResolution",
                {"query": nlu["standalone_query"]},
                lambda: resolve_query(nlu, rows()),
                {"route": "clarify", "reason": "暂时无法核对论文库，请检查索引后重试。"},
            )
            if resolution["route"] == "clarify":
                reflection = {
                    **_reflect_route("clarification", resolution["reason"]),
                    "source": "paper_resolution",
                }
                trace.skip("Retrieve", resolution["reason"])
                trace.skip("Rerank", "没有执行搜索")
                trace.record("Reflect", {"intent": nlu["intent"]}, reflection, 0.0)
                return Route("direct", {**nlu, "needs_retrieval": False}, reflection)
            if resolution["route"] == "evidence":
                bindings = {m["name"]: m["paper_id"] for m in resolution["matches"]}
                nlu = {
                    **nlu,
                    "needs_retrieval": True,
                    "knowledge_mode": "paper",
                    "comparison_targets": list(bindings),
                    "paper_bindings": bindings,
                }
        if nlu["needs_retrieval"]:
            return Route("evidence", nlu)

        trace.skip("Retrieve", "NLU marked retrieval unnecessary")
        trace.skip("Rerank", "NLU marked retrieval unnecessary")
        reflection = _reflect_route(nlu["intent"], "NLU deterministic route")
        if nlu.get("knowledge_mode") == "general" and nlu["intent"] in {"new_search", "follow_up"}:
            reflection = {
                "action": "answer",
                "sufficient": True,
                "reason": "General domain explanation",
                "missing_information": "",
                "rewritten_query": "",
                "source": "knowledge_policy",
            }
        trace.record(
            "Reflect",
            nlu,
            reflection,
            0.0,
            source="deterministic_route",
        )
        return Route("direct", nlu, reflection)
