"""Replay complete evidence turns with their tool calls, never credential-bearing requests."""

import json
from pathlib import Path

from eval.checkpoints import fingerprint
from providers import AssistantTurn


def evidence_turn(directory: Path, identity, request, invoke):
    fields = ("model", "system", "messages", "tool_schemas")
    key = fingerprint([identity, "Evidence", {k: request[k] for k in fields}])
    path = directory / f"tools-{key}.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get("digest") != fingerprint([key, saved["turn"], saved["usage"]]):
            raise ValueError("Invalid cached evidence turn")
        return AssistantTurn(**saved["turn"]), saved["usage"], True
    turn, usage = invoke()
    payload = {
        k: getattr(turn, k)
        for k in ("text", "tool_calls", "in_tokens", "out_tokens", "usage_reported")
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            {"turn": payload, "usage": usage, "digest": fingerprint([key, payload, usage])},
            ensure_ascii=False,
        )
    )
    temp.replace(path)
    return turn, usage, False


def collect_turn(events, calls):
    turn = None
    for event in events:
        if isinstance(event, AssistantTurn):
            turn = event
    if turn is None:
        raise ValueError("Provider did not complete the evidence turn")
    return turn, calls[-1]
