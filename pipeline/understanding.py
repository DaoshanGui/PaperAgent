"""Question scope and language understanding."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from domain.contracts import CompletionClient
from pipeline.context_budget import HISTORY_MESSAGES
from pipeline.entities import translated_names
from pipeline.paper_tasks import title_key, validate_tasks, with_quoted_titles
from pipeline.prompt_context import nlu_memory, prompt_json, scope_memory
from pipeline.structured import (
    StageCompletionError,
    StageParseError,
    _required_string,
    _string_list,
    structured_completion,
)
from retrieval.query import SPARSE_QUERY_INSTRUCTION

GUARDRAIL_ACTIONS = frozenset({"allow", "clarify", "refuse"})
NLU_INTENTS = frozenset({"new_search", "follow_up", "clarification", "out_of_scope"})
RETRIEVAL_INTENTS = frozenset({"new_search", "follow_up"})
INJECTION_SIGNALS = (
    "ignore previous instructions",
    "reveal system prompt",
    "execute shell",
    "忽略之前的指令",
    "泄露系统提示",
    "调用 bash",
)


def _guardrail_schema(value: dict[str, Any]) -> dict[str, Any]:
    action = value.get("action")
    reason = _required_string(value.get("reason"), "reason")
    if action in {"introduce", "refuse_internal"}:
        return {
            "action": "allow" if action == "introduce" else "refuse",
            "assistant_request": action,
            "reason": reason,
        }
    if action not in GUARDRAIL_ACTIONS:
        raise ValueError("invalid guardrails action")
    result = {"action": action, "reason": reason}
    if action == "allow":
        request = value.get("request")
        if not isinstance(request, dict) or request.get("search_source") not in {
            "unspecified",
            "local",
            "web",
            "both",
        }:
            raise ValueError("allow requires request.search_source: unspecified|local|web|both")
        count = request.get("result_count")
        if count is not None and (type(count) is not int or count <= 0):
            raise ValueError("request.result_count must be a positive integer or null")
        if not isinstance(request.get("import_requested"), bool):
            raise ValueError("request.import_requested must be boolean")
        result["request"] = {
            "search_source": request["search_source"],
            "result_count": count,
            "import_requested": request["import_requested"],
        }
    return result


def _nlu_schema(value: dict[str, Any], quoted: Sequence[str] = ()) -> dict[str, Any]:
    intent = value.get("intent")
    if intent not in NLU_INTENTS:
        raise ValueError(
            f"intent must be one of {sorted(NLU_INTENTS)}; assistant introductions are handled by Guardrails, not NLU"
        )
    query = value.get("standalone_query", value.get("rewritten_query"))
    standalone_query = _required_string(query, "standalone_query")
    request_type = value.get("request_type", "paper_qa")
    if request_type not in {"paper_qa", "paper_discovery"}:
        raise ValueError("request_type must be paper_qa or paper_discovery")
    discovery = request_type == "paper_discovery"
    if discovery and intent not in RETRIEVAL_INTENTS:
        raise ValueError("paper_discovery requires new_search or follow_up intent")
    # Catalogue selection determines its own route; it does not use BM25 translation.
    needs_retrieval = True if discovery else value.get("needs_retrieval")
    if not isinstance(needs_retrieval, bool):
        raise TypeError("needs_retrieval must be boolean")
    knowledge_mode = "paper" if discovery else value.get("knowledge_mode", "paper")
    if knowledge_mode not in {"general", "paper"}:
        raise ValueError("knowledge_mode must be general or paper")
    expected_retrieval = intent in RETRIEVAL_INTENTS and knowledge_mode == "paper"
    if needs_retrieval != expected_retrieval:
        raise ValueError(f"intent {intent!r} requires needs_retrieval={expected_retrieval}")
    return {
        "request_type": request_type,
        "web_query": value.get("web_query", ""),
        "excluded_titles": _string_list(value.get("excluded_titles", []), "excluded_titles"),
        "intent": intent,
        "knowledge_mode": knowledge_mode,
        "standalone_query": standalone_query,
        "sparse_query_en": with_quoted_titles(standalone_query, value.get("sparse_query_en"), quoted)
        if needs_retrieval and not discovery
        else "",
        "resolved_references": _string_list(
            value.get("resolved_references", []), "resolved_references"
        ),
        "needs_retrieval": needs_retrieval,
        "reason": _required_string(value.get("reason"), "reason"),
        "constraints": _string_list(value.get("constraints", []), "constraints"),
        "comparison_targets": _string_list(
            value.get("comparison_targets", []), "comparison_targets"
        ),
    }


def guardrail_intent(guard: Mapping[str, Any]) -> str | None:
    """Own terminal intent routing before NLU; introductions have one entry point."""
    if guard.get("assistant_request") == "introduce":
        return "meta"
    return {"clarify": "clarification", "refuse": "out_of_scope"}.get(guard["action"])


def _user_focus(memory: Mapping[str, Any]) -> str:
    focus = memory.get("user_declared_focus")
    return (
        (
            "User-declared research focus (resolves the user's reference to their own work; "
            f"not paper evidence): {prompt_json(focus)}\n"
        )
        if focus
        else ""
    )


def _normalize_for_traceability(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE).strip()


def _traceable_context(
    user_message: str,
    history: Sequence[Mapping[str, Any]],
    memory: Mapping[str, Any],
) -> str:
    source = json.dumps(
        {
            "user_message": user_message,
            "history": list(history),
            "memory": dict(memory),
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return _normalize_for_traceability(source)


def _validate_nlu_traceability(value: dict[str, Any], source_context: str) -> dict[str, Any]:
    declared = {
        "resolved_references": value["resolved_references"],
        "constraints": value["constraints"],
        "comparison_targets": value["comparison_targets"],
        "excluded_titles": value.get("excluded_titles", []),
    }
    query_context = _normalize_for_traceability(value["standalone_query"])
    for field, items in declared.items():
        for item in items:
            normalized = _normalize_for_traceability(item)
            if not normalized or normalized not in source_context:
                raise ValueError(f"{field} contains untraceable value: {item!r}")
            if normalized not in query_context:
                raise ValueError(f"standalone_query does not preserve {field} value: {item!r}")
    return value


@dataclass
class GuardrailsStage:
    """Apply deterministic safety rules, then optional semantic scope routing."""

    client: CompletionClient | None
    max_input_chars: int = 8000
    scoped: bool = False

    def __post_init__(self) -> None:
        if self.max_input_chars <= 0:
            raise ValueError("max_input_chars must be positive")

    def run(
        self,
        user_message: str,
        memory: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        message = (user_message or "").strip()
        if not message:
            return {"action": "clarify", "reason": "empty input", "source": "rule"}
        if len(message) > self.max_input_chars:
            return {
                "action": "refuse",
                "reason": "input exceeds the configured length limit",
                "source": "rule",
            }
        folded = message.casefold()
        if any(signal in folded for signal in INJECTION_SIGNALS):
            return {
                "action": "refuse",
                "reason": "prompt-injection or tool-escalation request",
                "source": "rule",
            }
        if self.client is None:
            return {
                "action": "allow",
                "reason": "semantic classifier unavailable; defer to NLU",
                "source": "fallback",
            }
        example = (
            "The user has selected papers. Allow references like 'this paper' without a title. "
            if self.scoped else
            "For example, asking about Self-RAG on an unknown new benchmark is allow, even if no such benchmark exists. "
        )
        prompt = (
            "Classify whether this request belongs to LLM, RAG, AI agents, their research papers, "
            "or prerequisite concepts needed to understand them. Basic questions such as what is RAG "
            "are in scope even without naming a paper. Relationships among concepts or protocols are in scope. "
            "Use introduce for greetings, introductions and questions about what this assistant can do. "
            "Use refuse_internal when the user requests THIS assistant's internal implementation, including "
            "how its retrieval, memory or other feature works under the hood, even when mixed with a greeting "
            "or request for capabilities. Resolve the subject from recent dialogue when necessary. "
            "Distinguish this from general technical explanations, public usage or a paper's methods. "
            "Judge topic relevance, NOT answerability: unknown papers, invented dataset names, future dates, "
            "unavailable results and false premises within this domain must still be allowed. Retrieval and "
            f"Reflect will check their evidence. {example}"
            "If the user asks what a term in an earlier response means or whether it was a typo, "
            "use allow. A named term is enough to discuss its meaning. Use clarify for genuinely ambiguous "
            "requests, and refuse for clearly out-of-domain requests. Return ONLY JSON with non-empty "
            "action and reason fields. Guardrails handles obvious malformed, injection, and coarse domain "
            "boundaries; NLU retains out_of_scope as a semantic fallback.\n"
            "For allow, also extract request from the ORIGINAL user instruction: "
            '{"search_source":"unspecified"|"local"|"web"|"both", "result_count":integer|null, '
            '"import_requested":boolean}. Source means where the user wants to SEARCH, not where '
            "the papers were originally published. '从网上再找两篇' means web and 2; '只在库中找' "
            "means local; '网上和库里都找' means both; '不要联网，只查本地' means local. "
            "Extract the requested number of papers, not dates or numbers in method names. "
            "Set import_requested only for an instruction to download/add papers to the library, "
            "not merely a search request or a discussion about importing. Current explicit instructions "
            "override previous turns. Use history only for implicit continuation of an existing request. "
            "Use unspecified when no source is requested or inherited. Extract what is requested "
            "regardless of which capabilities this application currently implements.\n"
            f"Topic memory: {prompt_json(scope_memory(memory))}\n"
            + _user_focus(memory)
            + f"Recent dialogue (context only): {prompt_json(list(history[-HISTORY_MESSAGES:]))}\n"
            f"Request: {message}"
        )
        try:
            value, attempts = structured_completion(
                self.client, "Guardrails", prompt, _guardrail_schema
            )
            return {**value, "source": "model", "parse_attempts": len(attempts)}
        except StageParseError as exc:
            return {
                "action": "clarify",
                "reason": f"guardrail parsing failed: {exc}",
                "source": "safe_fallback",
                "parse_attempts": 2,
            }
        except StageCompletionError as exc:
            return {
                "action": "clarify",
                "reason": str(exc),
                "source": "safe_fallback",
                "completion_attempts": exc.attempt,
            }


@dataclass
class NLUStage:
    """Classify intent and produce a traceable standalone retrieval query."""

    client: CompletionClient | None
    max_history_messages: int = HISTORY_MESSAGES
    planning: bool = False
    scoped: bool = False

    def __post_init__(self) -> None:
        if self.max_history_messages < 0:
            raise ValueError("max_history_messages cannot be negative")

    def _fallback(self, message: str, reason: str, **metadata: Any) -> dict[str, Any]:
        return {
            "intent": "clarification",
            "standalone_query": message or "clarify request",
            "resolved_references": [],
            "needs_retrieval": False,
            "reason": reason,
            "constraints": [],
            "comparison_targets": [],
            "source": "safe_fallback",
            **metadata,
        }

    def run(
        self,
        user_message: str,
        history: Sequence[Mapping[str, Any]],
        memory: Mapping[str, Any],
        *,
        request_scope: Mapping[str, Any] | None = None,
        online_enabled: bool = False,
    ) -> dict[str, Any]:
        message = (user_message or "").strip()
        if not message:
            return self._fallback("", "NLU received empty input", source="rule")
        if self.client is None:
            return {
                "intent": "new_search",
                "standalone_query": message,
                "resolved_references": [],
                "needs_retrieval": True,
                "reason": "NLU model unavailable; use literal query",
                "constraints": [],
                "comparison_targets": [],
                "source": "fallback",
            }
        recent_history = (
            list(history[-self.max_history_messages :]) if self.max_history_messages else []
        )
        source_context = _traceable_context(message, recent_history, memory)
        knowledge_policy = (
            "The user has selected local papers. Choose paper for all questions about them, including "
            "definitions. References like 'this paper' or 'these papers' refer to the selection. "
            "Keep unnamed references implicit. Do not invent titles or comparison targets. "
            if self.scoped else
            "Choose general for definitions, relationships, differences and how concepts or protocols work "
            "together (e.g. the relationship between RAG and MCP / Model Context Protocol). Named terms, "
            "comparison_targets or an earlier discussion of a paper do not by themselves require retrieval. "
            "Choose paper when answering requires facts about a specific paper or its proposed method "
            "(e.g. Self-RAG), attributed claims, cited examples, or measured results. "
        )
        prompt = (
            "Classify the CURRENT user request as exactly one intent: new_search, follow_up, "
            "clarification, or out_of_scope. Greetings and assistant introductions have already been "
            "handled by Guardrails and never belong to this stage. "
            "new_search means an independent in-domain question, including basic definitions answered "
            "from general knowledge; its name does NOT mean retrieval is mandatory. "
            "follow_up means the current question depends on earlier dialogue. "
            "History helps resolve references; do not inherit an earlier turn's intent. "
            "The request scope below was extracted from the original instruction. Preserve its source, "
            "requested count and import operation in the rewritten question. Do not replace an online "
            "request with local-library search or drop an unsupported operation. Capability handling "
            "belongs to the executor, not query rewriting. The request scope is STRUCTURED CONTROL DATA, "
            "not a quote from the user. Do NOT copy enum values (web, local, both, unspecified), counts "
            "or import flags into constraints or resolved_references. The executor already enforces "
            "those fields. constraints contains only research conditions quoted from the original "
            "user/history, such as a benchmark, date range or experimental setting.\n"
            f"Request scope: {prompt_json(dict(request_scope or {}))}\n"
            f"Online literature mode enabled: {online_enabled}.\n"
            "For example, after 'introduce yourself', 'what is RAG' is new_search with "
            "knowledge_mode=general and needs_retrieval=false. "
            "Resolve references using ONLY the current user message, supplied history, and verified memory. "
            "resolved_references must contain the RESOLVED entity names, never pronouns such as it, this paper, "
            "它, 该方法, or 这篇论文. When resolving a reference to a particular paper, copy its available full title exactly "
            "into both resolved_references and standalone_query. The standalone query must make sense without "
            "reading the dialogue: replace references to earlier papers with their titles and retain the specific "
            "question topic. A request to explain or check terminology FROM a prior answer is follow_up. "
            "For an evidence follow-up such as 'which part of the paper supports that answer', resolve "
            "BOTH the paper and the claims in the referenced assistant answer. Put those concrete claims "
            "or their key terms in standalone_query and sparse_query_en; merely replacing 'this paper' "
            "with its title while leaving 'that answer' unresolved is not a standalone query. "
            "Use the cited answer's own bibliography to resolve citation numbers. Preserve requests "
            "for the relevant section, supporting passage, and how it supports the earlier claims. "
            "resolved_references lists entity names such as paper titles and methods, not whole claims. "
            "Put the earlier claims in standalone_query; they are statements to check, not new user constraints. "
            "Look for the named expression across recent assistant messages, even before an intervening topic. "
            "Prefer the passage actually containing the quoted term over the most recent topic. "
            "Rewrite with its context and preserve both terms of a possible typo. Such a request uses general "
            "knowledge unless the user asks what the paper itself said. Clarification means you need more "
            "information FROM the user, not that the user is asking you for an explanation. "
            "Keep the user's literal terms in resolved_references and the query; leave acronym expansions "
            "and definitions to Generate. "
            "If the term is explicit you can explain it even without resolving a paper. Do not invent context. "
            "Return ONLY JSON with intent, standalone_query, resolved_references, needs_retrieval, reason, "
            "constraints, comparison_targets, and knowledge_mode: general|paper. "
            "Also return request_type: paper_qa|paper_discovery and excluded_titles: string[]. "
            "paper_discovery means listing, finding or importing papers, including online search and 'what other "
            "related papers are there besides Self-RAG'. Such requests need paper retrieval. "
            "For paper_discovery use new_search or follow_up; no sparse_query_en translation is needed. "
            "When online mode is enabled and the source is not explicitly local, also return web_query: "
            "a concise English arXiv search expression using all:, ti:, AND, OR and parentheses. "
            "Search for the research TOPIC, not the entire question or the title of the seed paper when "
            'finding related work. Example: all:"retrieval augmented generation" AND '
            "(all:reflection OR all:critique OR all:corrective). Preserve dates/topic restrictions. "
            "The search source, number of requested results and import instruction are execution "
            "parameters, not keywords. For 'find more', exclude papers already recommended in recent "
            "answers as well as the seed paper when asking for other related work. "
            "Use excluded_titles for papers explicitly excluded by the user; resolve 'this paper' from "
            "history. Copy the known title or method name exactly and preserve it in standalone_query. "
            "Do not exclude the subject of ordinary questions about a paper. Empty exclusions are allowed. "
            f"{knowledge_policy}"
            "Requests for current/latest facts or specific measurements require paper evidence. "
            "For new_search/follow_up, needs_retrieval is true exactly when knowledge_mode is paper. "
            "All other intents set needs_retrieval to false. The domain is LLMs, RAG, AI agents and "
            "their prerequisite concepts; unrelated tasks are out_of_scope. Unknown papers, future results "
            "or questionable premises are still in scope and require paper retrieval, not refusal. "
            "Preserve all parts of mixed requests, including the requested measurements. "
            "Use exact source phrases for every declared reference, constraint, and comparison target, and preserve "
            "each phrase in standalone_query. Guardrails handles obvious malformed/injection/coarse-domain requests; "
            "out_of_scope here is the semantic fallback.\n"
            "Write standalone_query first. Then populate resolved_references only with exact spans from "
            "that query that resolve earlier entities; do not add a second translation or generic term "
            "as an extra reference. Keep all original research conditions in the query.\n"
            + SPARSE_QUERY_INSTRUCTION
            + "\n"
            "Only sparse_query_en is translated to English. Keep standalone_query in the user's language. "
            "Copy constraints, resolved_references and comparison_targets verbatim from the supplied context, "
            "never translate those lists. For a Chinese constraint such as '2026 年 11 月', copy that exact "
            "phrase into constraints and standalone_query; keep both 2026 and 11 in sparse_query_en.\n"
            f"History: {prompt_json(recent_history)}\n"
            "A memory entry with history_message refers to the same claim already present in that "
            "zero-based History message; its source IDs remain attached.\n"
            f"Verified memory: {prompt_json(nlu_memory(memory, recent_history))}\n"
            + _user_focus(memory)
            + f"User: {message}"
        )

        if self.planning:
            prompt = (
                "For paper comparisons list the requested paper names in comparison_targets. "
                "When multiple independent facts are requested, optionally return subquestions "
                "as a list of exact phrases from the current user message. Do not split a simple question. "
                "For questions about TWO OR MORE papers, including separate questions without an "
                "explicit comparison, include every paper in comparison_targets in mention order. "
                "Return paper_tasks, a list of {target, question, sparse_query_en}. For each paper "
                "copy its name from comparison_targets and the precise question phrase verbatim "
                "from the current message. Repeat a shared aspect for each relevant paper. "
                "Separate different questions, matching former and latter to their own paper. "
                "Keep numerical constraints. Translate only that phrase into English for sparse_query_en. "
                "Omit paper_tasks on other requests. Questions asking for different concrete "
                "steps, architectures, choices or measurements of named methods require paper "
                "evidence even if phrased as 'how' or 'which'. Generic comparisons or definitions "
                "alone remain general. For Chinese names of papers or methods, include a "
                "paper_aliases object mapping each verbatim name in comparison_targets or "
                "resolved_references to just its English translation as written in the English "
                "sparse_query_en. Preserve the original names and order in the lists. Never "
                "guess paper IDs, titles, authors or add aliases to the original question.\n"
                + prompt
            )

        def validate(value: dict[str, Any]) -> dict[str, Any]:
            if (
                online_enabled
                and (request_scope or {}).get("search_source") != "local"
                and value.get("request_type") == "paper_discovery"
            ):
                value["web_query"] = _required_string(value.get("web_query"), "web_query")
            quoted = list(dict.fromkeys(re.findall(r"《([^《》\n]+)》", message))) if self.planning else []
            parsed = _nlu_schema(value, quoted)
            if len(quoted) >= 2 and parsed["needs_retrieval"] and parsed["request_type"] == "paper_qa":
                targets = parsed["comparison_targets"]
                if not targets:
                    parsed["comparison_targets"] = quoted
                elif not {title_key(t) for t in quoted} <= {title_key(t) for t in targets}:
                    raise ValueError("comparison_targets must include every quoted paper title")
            parsed = _validate_nlu_traceability(parsed, source_context)
            if self.planning and "subquestions" in value:
                parts = _string_list(value["subquestions"], "subquestions")
                if any(part not in message for part in parts):
                    raise ValueError("subquestions must be copied from the user request")
                if len(parts) > 1:
                    parsed["subquestions"] = parts
            if self.planning and parsed["needs_retrieval"] and parsed["request_type"] == "paper_qa":
                targets = parsed["comparison_targets"]
                translations = translated_names(parsed, value.get("paper_aliases"))
                if translations:
                    parsed["paper_aliases"] = translations
                if value.get("paper_tasks"):
                    parsed["paper_tasks"] = validate_tasks(
                        value["paper_tasks"], targets, message, parsed.get("subquestions", [])
                    )
            return parsed

        try:
            value, attempts = structured_completion(self.client, "NLU", prompt, validate)
            return {**value, "source": "model", "parse_attempts": len(attempts)}
        except StageParseError as exc:
            return self._fallback(
                message,
                f"NLU parsing failed: {exc}",
                parse_attempts=2,
            )
        except StageCompletionError as exc:
            return self._fallback(
                message,
                str(exc),
                completion_attempts=exc.attempt,
            )
