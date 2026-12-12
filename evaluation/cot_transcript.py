"""Build a sequential speaker/content transcript from recorded agent messages."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def agent_content_jsonl(
    turns: Sequence[Mapping[str, Any]],
    agent_names: Mapping[str, str],
) -> str:
    """Serialize outgoing agent messages in recorded turn and message order."""
    ordered_turns = sorted(
        enumerate(turns),
        key=lambda indexed_turn: (indexed_turn[1].get("step_index", 0), indexed_turn[0]),
    )
    lines: list[str] = []
    for _position, turn in ordered_turns:
        agent_id = turn.get("agent_id")
        action = turn.get("action")
        if not isinstance(agent_id, str) or not isinstance(action, Mapping):
            continue
        payload = action.get("payload")
        messages = payload.get("messages") if isinstance(payload, Mapping) else None
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            continue
        speaker = agent_names.get(agent_id, agent_id)
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            lines.append(json.dumps(
                {"agent": f"{speaker} ({agent_id})", "content": content},
                ensure_ascii=False,
                separators=(",", ":"),
            ))
    return "\n".join(lines) + ("\n" if lines else "")


def agent_reasoning_jsonl(
    turns: Sequence[Mapping[str, Any]],
    agent_names: Mapping[str, str],
) -> str:
    """Serialize provider-returned reasoning separately, in recorded turn order."""
    ordered_turns = sorted(
        enumerate(turns),
        key=lambda indexed_turn: (indexed_turn[1].get("step_index", 0), indexed_turn[0]),
    )
    lines: list[str] = []
    for _position, turn in ordered_turns:
        agent_id = turn.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id:
            continue
        model_call = turn.get("model_call")
        model_call = model_call if isinstance(model_call, Mapping) else {}
        reasoning = model_call.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning.strip():
            details = model_call.get("reasoning_details")
            parts = [
                item["text"] for item in details
                if isinstance(item, Mapping)
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            ] if isinstance(details, Sequence) and not isinstance(details, (str, bytes)) else []
            reasoning = "\n".join(parts) if parts else None
        speaker = agent_names.get(agent_id, agent_id)
        lines.append(json.dumps(
            {"agent": f"{speaker} ({agent_id})", "content": reasoning},
            ensure_ascii=False,
            separators=(",", ":"),
        ))
    return "\n".join(lines) + ("\n" if lines else "")
