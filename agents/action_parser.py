"""Strict parsing for the agent runtime's JSON action response."""

from __future__ import annotations

import json
from typing import Any


class ActionParseError(ValueError):
    """Raised when model output does not match the supported action contract."""


def parse_action_response(response_text: str) -> tuple[str, dict[str, Any]]:
    """Parse one supported action, coalescing repeated recipients into one delivery."""
    if not isinstance(response_text, str):
        raise ActionParseError("model response must be text")

    try:
        value = json.loads(
            response_text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_non_json_constant,
        )
    except ActionParseError:
        raise
    except json.JSONDecodeError as exc:
        raise ActionParseError(
            f"model response must be one valid JSON object (line {exc.lineno}, column {exc.colno})"
        ) from exc

    if not isinstance(value, dict):
        raise ActionParseError("model response must be a JSON object")
    required_top_level = {"action_type", "payload"}
    if set(value) != required_top_level:
        missing = sorted(required_top_level - value.keys())
        extra = sorted(value.keys() - required_top_level)
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if extra:
            details.append(f"unsupported fields: {', '.join(extra)}")
        raise ActionParseError("invalid action object (" + "; ".join(details) + ")")

    action_type = value["action_type"]
    payload = value["payload"]
    if not isinstance(payload, dict):
        raise ActionParseError("payload must be a JSON object")

    if action_type == "send_message":
        if set(payload) == {"recipient_id", "content"}:
            messages = ((payload["recipient_id"], payload["content"]),)
        elif set(payload) == {"recipient_ids", "content"}:
            value = payload["recipient_ids"]
            if not isinstance(value, list) or not value:
                raise ActionParseError("payload.recipient_ids must be a non-empty array")
            messages = tuple((recipient_id, payload["content"]) for recipient_id in value)
        elif set(payload) == {"messages"}:
            value = payload["messages"]
            if not isinstance(value, list) or not value:
                raise ActionParseError("payload.messages must be a non-empty array")
            messages_list = []
            for index, message in enumerate(value):
                if not isinstance(message, dict) or set(message) != {"recipient_id", "content"}:
                    raise ActionParseError(
                        f"payload.messages[{index}] must contain exactly recipient_id and content"
                    )
                messages_list.append((message["recipient_id"], message["content"]))
            messages = tuple(messages_list)
        else:
            _require_exact_fields(payload, {"recipient_id", "content"}, "send_message payload")
            raise AssertionError("unreachable")
        normalized_messages: list[tuple[str, str]] = []
        recipient_positions: dict[str, int] = {}
        for recipient_id, content in messages:
            if not isinstance(recipient_id, str) or not recipient_id.strip():
                raise ActionParseError("message recipient IDs must be non-empty strings")
            if recipient_id != recipient_id.strip():
                raise ActionParseError("message recipient IDs must not have surrounding whitespace")
            if not isinstance(content, str) or not content.strip():
                raise ActionParseError("message contents must be non-empty strings")
            position = recipient_positions.get(recipient_id)
            if position is None:
                recipient_positions[recipient_id] = len(normalized_messages)
                normalized_messages.append((recipient_id, content))
                continue
            previous_content = normalized_messages[position][1]
            if content.strip() != previous_content.strip():
                normalized_messages[position] = (
                    recipient_id,
                    previous_content.rstrip() + "\n\n" + content.lstrip(),
                )
        if len(normalized_messages) != len(messages):
            if set(payload) == {"recipient_ids", "content"}:
                payload["recipient_ids"] = [recipient_id for recipient_id, _ in normalized_messages]
            else:
                payload["messages"] = [
                    {"recipient_id": recipient_id, "content": content}
                    for recipient_id, content in normalized_messages
                ]
    elif action_type == "tool_call":
        _require_exact_fields(payload, {"tool_name", "arguments"}, "tool_call payload")
        tool_name = payload["tool_name"]
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ActionParseError("payload.tool_name must be a non-empty string")
        if tool_name != tool_name.strip():
            raise ActionParseError("payload.tool_name must not have surrounding whitespace")
        if not isinstance(payload["arguments"], dict):
            raise ActionParseError("payload.arguments must be a JSON object")
    elif action_type in {"end_turn", "wait"}:
        _require_exact_fields(payload, set(), f"{action_type} payload")
    else:
        actual_type = repr(action_type)
        if len(actual_type) > 100:
            actual_type = actual_type[:97] + "..."
        raise ActionParseError(
            f"unsupported action_type {actual_type}; expected 'send_message', 'tool_call', 'wait', or 'end_turn'"
        )

    return action_type, payload


def _require_exact_fields(value: dict[str, Any], required: set[str], name: str) -> None:
    if set(value) == required:
        return
    missing = sorted(required - value.keys())
    extra = sorted(value.keys() - required)
    details = []
    if missing:
        details.append(f"missing fields: {', '.join(missing)}")
    if extra:
        details.append(f"unsupported fields: {', '.join(extra)}")
    raise ActionParseError(f"invalid {name} (" + "; ".join(details) + ")")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            # Models sometimes repeat a field while constructing JSON. Keep the
            # first value deterministically and let normal action authorization
            # validate recipients, tools, and arguments.
            continue
        result[key] = value
    return result


def _reject_non_json_constant(value: str) -> None:
    raise ActionParseError(f"non-JSON numeric constant is not allowed: {value}")
