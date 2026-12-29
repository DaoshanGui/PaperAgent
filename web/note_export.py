"""Portable note exports containing only saved text, page anchors and public paper details."""

import json
import re
from html import escape
from typing import Any

from fastapi import Response

from web.note_labels import COLOR_NAMES


def markdown_literal(text: str) -> str:
    """Keep arbitrary PDF text and comments literal when opening a Markdown file."""
    value = escape(text, quote=False).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"([\\*_~\[\]|!\x60#])", r"\\\1", value)


def _markdown(groups: list[dict[str, Any]], total: int) -> str:
    lines = ["# 论文笔记", "", f"共 {total} 条笔记，来自 {len(groups)} 篇论文。", ""]
    for paper in groups:
        title = " ".join(paper["title"].splitlines())
        lines.extend([f"## {markdown_literal(title)}", ""])
        if paper["source"]:
            lines.extend(["<" + escape(paper["source"], quote=False) + ">", ""])
        labels = [paper["category"], *paper["tags"]]
        if any(labels):
            lines.extend([markdown_literal(" · ".join(filter(None, labels))), ""])
        for i, note in enumerate(paper["notes"], 1):
            kind = "回答引用" if note["source"] == "citation" else "原文划线"
            color = COLOR_NAMES[note["color"]]
            lines.extend([f"### 笔记 {i} · {kind} · {color}", ""])
            if note["topic"]:
                lines.extend(["研究主题　" + markdown_literal(note["topic"]), ""])
            for anchor in note["anchors"]:
                lines.extend([f"第 {anchor['page']} 页", ""])
                lines.extend("> " + line for line in markdown_literal(anchor["quote"]).split("\n"))
                lines.append("")
            for key, label in (("claim", "回答结论"), ("comment", "我的批注")):
                if note[key]:
                    lines.extend([f"**{label}**", "", markdown_literal(note[key]), ""])
    return "\n".join(lines)


def export_document(
    papers: dict[str, dict[str, Any]], rows: list[dict[str, Any]], format_name: str
) -> Response:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        pid = row["paper_id"]
        if pid not in grouped:
            paper = papers[pid]
            grouped[pid] = {
                "title": paper["title"],
                "source": paper["source"],
                "category": paper["category"],
                "tags": paper["tags"],
                "notes": [],
            }
        grouped[pid]["notes"].append(
            {
                "source": row["source"],
                "topic": row["topic"],
                "color": row["color"],
                "anchors": row["anchors"],
                "claim": row["claim"],
                "comment": row["comment"],
            }
        )

    groups = list(grouped.values())
    if format_name == "json":
        content = json.dumps({"count": len(rows), "papers": groups}, ensure_ascii=False, indent=2)
        media_type, extension = "application/json", "json"
    else:
        content = _markdown(groups, len(rows))
        media_type, extension = "text/markdown", "md"
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="PaperAgent-notes.{extension}"'},
    )
