"""Reconstruct portable Markdown from the same public HTML used for restored answers."""

import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

from web.note_export import markdown_literal


class _Answer(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, dict[str, str], list[str]]] = [("", {}, [])]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("br", "hr", "img"):
            self.stack[-1][2].append({"br": "  \n", "hr": "\n---\n\n", "img": ""}[tag])
        else:
            self.stack.append((tag, {k: v or "" for k, v in attrs}, []))

    def handle_data(self, data: str) -> None:
        if any(t in ("code", "pre") for t, _, _ in self.stack):
            self.stack[-1][2].append(data)
        elif data.strip() or "\n" not in data:
            self.stack[-1][2].append(markdown_literal(data))

    def handle_endtag(self, tag: str) -> None:
        if len(self.stack) == 1 or self.stack[-1][0] != tag:
            return
        _, attrs, parts = self.stack.pop()
        parent, info, output = self.stack[-1]
        value = "".join(parts)
        if tag in ("style", "script"):
            return
        if tag in ("strong", "em", "s"):
            marker = {"strong": "**", "em": "*", "s": "~~"}[tag]
            value = marker + value + marker
        elif tag == "a":
            href = attrs.get("href", "")
            try:
                if urlsplit(href).scheme in ("https", "http") and not re.search(r"[\s<>\\]", href):
                    value = "[" + value + "](<" + href + ">)"
            except ValueError:
                pass
        elif tag in ("ol", "ul"):
            value = "\n".join(f"{i}. {v.strip()}" for i, v in enumerate(parts, 1)) + "\n\n"
        elif tag in ("th", "td"):
            value = value.strip().replace("\n", " ")
        elif tag == "tr":
            value = "| " + " | ".join(parts) + " |\n"
            if parent == "thead":
                value += "|" + "---|" * len(parts) + "\n"
        elif tag == "blockquote":
            value = "\n".join("> " + line for line in value.strip().splitlines()) + "\n\n"
        elif tag == "pre" or (tag == "code" and parent != "pre"):
            width = max(
                [len(m[0]) + 1 for m in re.finditer(r"\x60+", value)] + [3 if tag == "pre" else 1]
            )
            fence = chr(96) * width
            value = (
                fence + info.get("language", "") + "\n" + value.rstrip("\n") + "\n" + fence + "\n\n"
                if tag == "pre"
                else fence + value + fence
            )
        elif tag == "code" and parent == "pre":
            match = re.fullmatch(r"language-([\w+-]+)", attrs.get("class", ""))
            if match:
                info["language"] = match[1]
        elif re.fullmatch("h[1-6]", tag):
            value = "#" * int(tag[1]) + " " + value + "\n\n"
        elif tag in ("p", "table"):
            value += "\n\n"
        output.append(value)


def answer_markdown(html: str) -> str:
    parser = _Answer()
    parser.feed(html)
    parser.close()
    return "".join(parser.stack[0][2]).strip()
