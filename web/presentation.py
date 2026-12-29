"""Explicit public projections: no chunks, prompts, model state, or local paths."""

import re
from uuid import uuid4
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markdown_it.common.utils import escapeHtml

from pipeline.citations import CITATION_PATTERN
from pipeline.memory import restore_session_memory
from pipeline.context_budget import ContextBudget, DEFAULT_TOKENS


def session_metrics(state, turns, context_limit=DEFAULT_TOKENS):
    """Expose only counts; conversation text and memory contents remain private."""
    finished = [turn for turn in turns if turn['status'] in {'completed', 'error'}]
    usage = [turn['result']['usage'] for turn in finished if (turn.get('result') or {}).get('usage') is not None]
    input_tokens = state.get('total_input_tokens', 0)
    output_tokens = state.get('total_output_tokens', 0)
    memory, error = restore_session_memory(state.get('research_memory'), state.get('memory_mode'))
    view = ContextBudget(context_limit).select(state.get('messages', []), memory)
    history_tokens = view.usage['history_tokens']
    memory_tokens = view.usage['memory_tokens'] if error is None else 0
    return {
        'usage': {'input_tokens': input_tokens, 'output_tokens': output_tokens,
                  'total_tokens': input_tokens + output_tokens,
                  'call_count': sum(item['call_count'] for item in usage),
                  'unreported_calls': sum(item['call_count'] - item['reported_calls'] for item in usage),
                  'untracked_turns': len(finished) - len(usage)},
        'context': {'estimated_tokens': history_tokens + memory_tokens,
                    'history_tokens': history_tokens, 'recent_messages': len(view.history), 'limit': context_limit,
                    'memory_tokens': memory_tokens, 'memory_mode': memory.mode,
                    'memory_unavailable': error is not None, 'recovery': state.get('memory_recovery'),
                    'omitted_facts': view.usage['omitted_facts'],
                    'memory_budget': memory.compression_token_threshold if memory.mode == 'compressed' else None},
    }


def public_url(value):
    value = str(value or "")
    parsed = urlsplit(value)
    return value if parsed.scheme in {"https", "http"} and parsed.netloc else ""


def _highlight_code(text, language):
    # Only highlight bounded, explicitly labelled fences in the final public answer.
    if len(text) > 16000 or language.lower() not in {
        "python", "py", "json", "javascript", "js", "sql", "bash", "r", "tex", "latex"
    }:
        return ""
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name

    lexer = get_lexer_by_name(language.lower(), stripnl=False, ensurenl=False)
    return highlight(text, lexer, HtmlFormatter(nowrap=True, classprefix="syntax-"))


def answer_html(answer, references, citations=(), *, highlight_code=True):
    # The browser renders bibliography cards separately from the answer body.
    if references:
        answer = answer.rsplit("\n\n参考文献\n", 1)[0]
    # Bind before Markdown parsing so literal numbers and hidden code tokens
    # cannot shift the identity of any subsequent citation.
    marker = uuid4().hex
    markers = {}
    for citation in reversed(citations):
        start, end = citation.start, citation.end
        number = f"[{citation.number}]"
        if answer[start:end] != number:
            continue
        key = f"{marker}x{citation.id}x"
        markers[key] = citation
        answer = answer[:start] + key + answer[end:]
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    if highlight_code:
        # A highlighter may split a placeholder across multiple spans.
        md.options["highlight"] = lambda text, lang, attrs: (
            "" if marker in text else _highlight_code(text, lang)
        )
    tokens = md.parse(answer)
    numbers = {str(ref["number"]) for ref in references}
    pattern = re.compile(marker + r"x\d+x" if citations else r"\[(\d+)\]")

    def link_citation(match):
        item = markers.get(match[0])
        number = str(item.number) if item else match[1]
        if number not in numbers:
            return match[0]
        attr = f' data-citation="{item.id}"' if item else ""
        return f'<button class="citation" data-reference="{number}"{attr} aria-label="查看参考文献 {number}">[{number}]</button>'

    def render_text(items, idx, options, env):
        return pattern.sub(link_citation, escapeHtml(items[idx].content))

    md.renderer.rules["text"] = render_text
    # External images can leak reading activity; show their alt text instead.
    md.renderer.rules["image"] = lambda items, idx, options, env: "[图片]"
    html = md.renderer.render(tokens, md.options, {})
    for key, item in markers.items():
        html = html.replace(key, f"[{item.number}]")
    return html


def streaming_answer_html(text):
    """Render a partial answer without exposing internal or half-written citation IDs."""
    # A citation can arrive across multiple network chunks. Hold its unfinished suffix.
    if text.rfind("[") > text.rfind("]"):
        text = text[:text.rfind("[")]
    numbers = {}

    def number(match):
        paper_id = match[1]
        numbers.setdefault(paper_id, len(numbers) + 1)
        return f"[{numbers[paper_id]}]"

    text = re.sub(r"(?:\[S[0-9]+\])+", "[待核对]", text)
    return answer_html(CITATION_PATTERN.sub(number, text), [], highlight_code=False)


LABELS = {
    "PaperResolution": "核对论文名称", "Budget": "执行预算", "Profile": "个人档案",
    "Guardrails": "理解问题范围", "NLU": "整理问题", "Retrieve": "查找论文",
    "EvidenceTool": "查找论文依据", "Rerank": "筛选相关依据", "Reflect": "检查证据是否足够",
    "Generate": "组织并检查回答", "Memory": "更新会话记忆", "Import": "保存原文并更新索引",
}
ACTIONS = {"answer": "可以回答", "partial_answer": "回答有依据的部分",
           "unsupported": "请求的操作未执行",
           "no_match": "本次查找没有匹配文章", "retrieve_again": "补充检索", "refuse": "无法回答", "clarify": "需要补充信息"}


def readable_trace(trace):
    stages = []
    for stage in trace.to_dict()["stages"]:
        name, output = stage["stage"], stage["output"]
        data = output if isinstance(output, dict) else {}
        fields = []
        if stage["status"] == "skipped":
            summary = "本轮无需执行这一步。"
        elif name == "Budget":
            summary = "已达到本轮执行预算，停止后续调用。"
        elif name == "Profile":
            summary = data["notice"]
        elif name == "NLU":
            summary = "使用基础知识解释。" if data.get("knowledge_mode") == "general" else "结合论文回答。"
            intent = {"new_search": "独立问题", "follow_up": "承接上文的追问",
                      "clarification": "需要补充信息", "out_of_scope": "超出问答范围"}.get(data.get("intent"))
            fields = [("问题类型", intent), ("理解后的问题", data.get("standalone_query")), ("英文检索词", data.get("sparse_query_en"))]
            targets = data.get("comparison_targets")
            if isinstance(targets, list) and len(targets) > 1:
                fields.append(("对比目标", f"{len(targets)} 项"))
            if data.get("request_type") == "paper_discovery":
                origin = data.get("effective_source", "local")
                summary = {"web": "请求从网上查找文献。", "both": "请求同时查找网上和本地文献。"}.get(origin, "查找论文库中的相关文章。")
                fields.append(("排除论文", "；".join(data.get("excluded_titles", []))))
            request = data.get("request", {})
            if request:
                fields.extend([("用户指定来源", {"unspecified": "未指定，跟随当前模式", "local": "本地论文库", "web": "互联网", "both": "本地论文库及互联网"}[request["search_source"]]),
                               ("请求篇数", request.get("result_count")),
                               ("自动导入", "用户已要求" if request.get("import_requested") else None)])
        elif name == "PaperResolution":
            summary = {"clarify": "需要确认论文名称。", "evidence": "已按论文限定检索范围。"}.get(
                data.get("route"), "未指定可限定的论文。")
            if data.get("initial_route") == "general" and data.get("route") == "evidence":
                summary = "问题涉及具体论文，已切换为原文检索。"
            for match in data.get("matches", []):
                label = match["name"]
                if match["alias"]:
                    label += "（" + match["alias"] + "）"
                detail = match["title"] or ("存在多个匹配" if match["candidates"] else "没有匹配")
                if match["via"] == "declaration" and match["title"]:
                    detail += "（依据正文中的命名）"
                fields.append((label, detail))
        elif name == "EvidenceTool":
            args = stage["input"]
            reading = stage["meta"]["tool"] == "retrieve_chunk"
            summary = f"{'阅读原文' if reading else '检索论文'}，取得 {len(output)} 段原文。"
            if reading and args.get("applied_context", 0) > 0:
                summary = f"展开相邻段落，取得 {len(output)} 段原文。"
            if stage["status"] == "blocked":
                summary = "该工具调用未执行。"
            fields = [("读取段落", args.get("chunk_id")), ("检索词", args.get("query")),
                      ("原文章节", "；".join(dict.fromkeys(r["section"] for r in output))),
                      ("工具错误", stage["error"])]
        elif name in {"Retrieve", "Rerank"}:
            items = output if isinstance(output, list) else []
            papers = list(dict.fromkeys(i.get("title", "") for i in items))
            summary = f"找到 {len(papers)} 篇论文中的 {len(items)} 处依据。"
            if (stage["input"] or {}).get("mode") == "catalogue":
                summary = f"检查 {len(papers)} 篇已索引论文的标题和简介。"
                if (stage["input"] or {}).get("search_source") in {"web", "both"}:
                    summary = f"查得 {len(papers)} 篇候选论文，按标题和摘要筛选相关性。"
            stage_input = stage["input"] or {}
            fields = [("检索问题", stage_input.get("query")), ("相关论文", "；".join(papers))]
            fields.append(("arXiv 检索式", stage_input.get("web_query")))
            fields.append(("实际搜索来源", {"local": "本地论文库", "web": "arXiv", "both": "本地论文库及 arXiv"}.get(stage_input.get("search_source"))))
        elif name == "Reflect":
            summary = "证据检查执行失败，并非论文没有依据。" if stage["status"] == "degraded" else ACTIONS.get(data.get("action"), "检查证据覆盖范围。")
            fields = [("判断理由", data.get("reason")), ("仍缺少", data.get("missing_information")),
                      ("补充检索问题", data.get("rewritten_query"))]
            if data.get("source") == "knowledge_policy":
                summary, fields = "基础概念直接回答，本轮无需检查论文证据。", []
            elif data.get("source") == "deterministic_route":
                fields = []
        elif name == "Generate":
            audit = data.get("grounding_validation", {})
            summary = "回答已生成。" if stage["status"] == "ok" else "回答生成或证据审查未通过。"
            if audit.get("valid"):
                summary = "回答已生成，论文论断通过证据审查。"
            elif data.get("source") == "model_knowledge":
                summary = "已由模型生成基础知识回答。"
            elif data.get("source") == "catalogue":
                summary = "已列出匹配论文及相关方向。"
            elif data.get("route") == "meta":
                summary = "已返回助手简介。"
            elif data.get("route") == "clarify":
                summary = "需要补充信息，尚未给出实质回答。"
            elif data.get("route") == "no_match":
                summary = "已说明本次论文查找没有匹配结果。"
            elif data.get("route") == "unsupported":
                summary = "已说明操作未执行的原因和使用方式。"
            elif data.get("route") == "search_error":
                summary = "文献查找失败，尚未取得有效结果。"
            elif data.get("route") == "refuse":
                summary = "本轮未回答，原因见前面的范围或证据判断。"
            reason = {"evidence": "部分论文论断缺少足够依据，未输出这份回答。",
                      "format": "模型返回的审查结果格式不符合要求。",
                      "api": "模型调用失败，请检查网络、密钥和额度。"}.get(audit.get("failure_type"))
            fields = [("原因", reason or data.get("generation_error"))]
            if audit.get("valid") and audit.get("source_ranges"):
                fields.append(("引用核对", "已逐句核对引用的原文片段。"))
            if data.get("preface_review"):
                fields.append(("重新核对", "已移除没有引用的开场段落，重新检查剩余回答。"))
            for claim in audit.get("claims", []):
                uncited = claim.get("kind") == "paper" and not CITATION_PATTERN.search(claim["text"])
                if not claim.get("supported") or uncited:
                    text = CITATION_PATTERN.sub("[引用]", claim["text"])
                    fields.append(("未通过的草稿片段", text))
                    fields.append(("复核理由", "该段论文结论没有标注引用。"
                                   if claim.get("supported") and uncited else
                                   CITATION_PATTERN.sub("[引用]", claim.get("reason") or "复核未提供具体理由。")))
            if audit.get("error"):
                fields.append(("复核执行错误", audit["error"]))
            if audit.get("action") in {"refuse", "clarify"}:
                fields.append(("复核判断", "复核将生成的草稿识别为拒答或澄清，而非实质回答。"))
        elif name == "Import":
            summary = data.get("message", "导入未完成。")
        elif name == "Memory":
            compression = data.get("last_semantic_compression", {})
            summary = f"保留 {data.get('fact_count', len(data.get('facts', [])))} 条论文结论，供后续追问使用。"
            fields = [("记忆压缩", "已完成语义压缩" if compression.get("status") == "applied" else "本轮已更新记忆")]
            if data.get("mode") == "off":
                summary, fields = "结构化记忆已关闭。", []
            recovery = stage["meta"].get("snapshot_recovery")
            if recovery:
                fields.append(("记忆恢复", "本轮使用了上一份完整快照。最新对话仍保留。" if recovery == "previous"
                               else "没有可读的记忆快照，已保留损坏的数据和原始对话。"))
            if stage["meta"].get("recovered_from_invalid_state"):
                fields.append(("记忆恢复", "旧记忆无法读取，原数据已单独保留。本轮未使用旧记忆。"))
        else:
            summary = "已判断问题范围。"
            fields = [("判断理由", data.get("reason"))]
        if stage["status"] == "error":
            summary = "这一步执行失败，请检查终端日志。"
        label = LABELS.get(name, name)
        if data.get("source") == "catalogue":
            label = {"Reflect": "筛选相关论文", "Generate": "整理查找结果"}.get(name, label)
        stages.append({"name": label, "status": stage["status"],
                       "duration_ms": stage["duration_ms"], "attempt": stage["meta"].get("attempt"),
                       "summary": summary,
                       "details": [{"label": k, "value": str(v)} for k, v in fields if v]})
    if trace.plan:
        plan = trace.plan
        budget = plan["budget"]
        details = []
        for task in plan["tasks"]:
            label = " · ".join(filter(None, (task["target"], task["question"])))
            details.append({"label": label,
                            "value": f'获取 {len(task["acquired"])} 段，选用 {len(task["selected"])} 段，通过核验 {len(task["verified"])} 段'})
        details.extend({"label": "尚缺证据", "value": gap} for gap in plan["gaps"])
        stages.append({"name": "证据覆盖与预算", "status": "ok", "duration_ms": 0, "attempt": None,
                       "summary": f'工具调用 {budget["tool_calls"]}/{budget["max_tool_calls"]} 次，模型调用 {budget["model_calls"]}/{budget["max_model_calls"]} 次。',
                       "details": details})
    return {"status": trace.status, "duration_ms": sum(s["duration_ms"] for s in stages), "stages": stages}
