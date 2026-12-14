"""Strict ToolSpec adapters for the persistent episode browser."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Protocol
from urllib.parse import urlsplit

from core.types import JSONValue
from tools.contracts import ToolExecutionError, ToolSpec
from tools.sandbox import SandboxOperationError


class BrowserSession(Protocol):
    def browser_request(self, operation: str, arguments: dict) -> dict: ...


_DEFINITIONS = {
    "browser_navigate": (
        "Open a page on the Yojana Parivar portal. Navigation is limited to that portal.",
        {"url": "string"}, ["url"],
    ),
    "browser_inspect": (
        "Read the current portal page and its visible interactive controls.", {}, [],
    ),
    "browser_click": (
        "Click a visible link or button identified by the latest browser_inspect result.",
        {"element_id": "string"}, ["element_id"],
    ),
    "browser_fill": (
        "Fill a text field identified by the latest browser_inspect result.",
        {"element_id": "string", "value": "string"}, ["element_id", "value"],
    ),
    "browser_select": (
        "Choose an option in a dropdown identified by the latest browser_inspect result.",
        {"element_id": "string", "value": "string"}, ["element_id", "value"],
    ),
    "browser_set_checked": (
        "Set a checkbox or radio button identified by the latest browser_inspect result.",
        {"element_id": "string", "checked": "boolean"}, ["element_id", "checked"],
    ),
    "browser_submit": (
        "Submit the visible form using its submit button identified by browser_inspect.",
        {"element_id": "string"}, ["element_id"],
    ),
}
_ELEMENT_ID = re.compile(r"^r[0-9]+-e[0-9]+$")


class BrowserTool:
    def __init__(self, session: BrowserSession, name: str) -> None:
        if name not in _DEFINITIONS:
            raise ValueError(f"unsupported browser tool: {name}")
        if not callable(getattr(session, "browser_request", None)):
            raise TypeError("browser session must implement browser_request")
        self._session = session
        self._operation = name
        description, properties, required = _DEFINITIONS[name]
        self.spec = ToolSpec(
            name=name,
            description=description,
            input_schema={
                "type": "object",
                "properties": {key: {"type": value} for key, value in properties.items()},
                "required": required,
                "additionalProperties": False,
            },
        )

    def execute(self, arguments: Mapping[str, JSONValue]) -> JSONValue:
        if self._operation == "browser_navigate":
            url = arguments["url"]
            if len(url) > 2048:
                raise ToolExecutionError("invalid_url", "browser URL exceeds the configured limit")
            parsed = urlsplit(url)
            if (parsed.scheme, parsed.netloc) != ("http", "yojana-parivar:8080") or parsed.username or parsed.password:
                raise ToolExecutionError("blocked_origin", "browser navigation is limited to Yojana Parivar")
            if not parsed.path:
                url = url + "/"
                arguments = {**arguments, "url": url}
        element_id = arguments.get("element_id")
        if element_id is not None and (not isinstance(element_id, str) or not _ELEMENT_ID.fullmatch(element_id)):
            raise ToolExecutionError("invalid_element_id", "element ID must come from the latest browser inspection")
        if self._operation == "browser_fill" and len(arguments["value"].encode("utf-8")) > 2000:
            raise ToolExecutionError("value_too_large", "field value exceeds the configured limit")
        try:
            result = self._session.browser_request(self._operation, dict(arguments))
        except SandboxOperationError as exc:
            raise ToolExecutionError(exc.code, exc.message) from exc
        if not isinstance(result, Mapping):
            raise ToolExecutionError("invalid_browser_response", "browser returned an invalid result")
        try:
            encoded = json.dumps(dict(result), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ToolExecutionError("invalid_browser_response", "browser result was not serializable") from exc
        if len(encoded.encode("utf-8")) > 24576:
            raise ToolExecutionError("browser_response_too_large", "browser result exceeds the configured limit")
        return json.loads(encoded)


def browser_tools(session: BrowserSession) -> tuple[BrowserTool, ...]:
    """Create one adapter for each supported operation on an episode browser."""
    return tuple(BrowserTool(session, name) for name in _DEFINITIONS)
