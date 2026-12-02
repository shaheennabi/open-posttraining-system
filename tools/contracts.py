"""Definitions and results shared by tools, dispatch, and runtimes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Protocol

from core.types import AgentSpec, JSONValue


class ToolErrorKind(str, Enum):
    EXPECTED = "expected"
    UNEXPECTED = "unexpected"


class ToolExecutionError(Exception):
    """An expected, user-visible failure from a tool or sandbox operation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        if not code.strip() or not message.strip():
            raise ValueError("tool execution errors need a code and message")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolSpec:
    """Model-facing description and strict JSON Schema input contract."""

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or self.name != self.name.strip():
            raise ValueError("tool name must be a non-empty string without surrounding whitespace")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("tool description must be a non-empty string")
        if not isinstance(self.input_schema, Mapping):
            raise ValueError("input_schema must be an object")
        try:
            schema = json.loads(json.dumps(dict(self.input_schema), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("input_schema must be JSON-compatible") from exc
        _validate_object_schema(schema)
        object.__setattr__(self, "input_schema", _freeze_mapping(schema))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": _thaw(self.input_schema),
        }


@dataclass(frozen=True)
class ToolResult:
    """Serializable result of one tool call, with expected/unexpected errors distinguished."""

    tool_name: str
    success: bool
    output: JSONValue | None = None
    error: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool_name, str) or not self.tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        if not isinstance(self.success, bool):
            raise ValueError("success must be a boolean")
        if self.success == (self.error is not None):
            raise ValueError("successful results cannot have an error; failed results must have one")
        if self.output is not None:
            try:
                object.__setattr__(self, "output", json.loads(json.dumps(self.output, allow_nan=False)))
            except (TypeError, ValueError) as exc:
                raise ValueError("output must be JSON-compatible") from exc
        if self.error is not None:
            if not isinstance(self.error, Mapping) or not {"kind", "code", "message"} <= set(self.error) or set(self.error) - {"kind", "code", "message", "reason_code"}:
                raise ValueError("error must contain kind, code, and message, with an optional reason_code")
            data = dict(self.error)
            if data["kind"] not in {kind.value for kind in ToolErrorKind}:
                raise ValueError("error.kind must be expected or unexpected")
            if any(not isinstance(data[key], str) or not data[key] for key in ("kind", "code", "message")):
                raise ValueError("error fields must be non-empty strings")
            if "reason_code" in data and (not isinstance(data["reason_code"], str) or not data["reason_code"]):
                raise ValueError("error.reason_code must be a non-empty string")
            object.__setattr__(self, "error", MappingProxyType(data))

    @classmethod
    def failed(cls, tool_name: str, kind: ToolErrorKind, code: str, message: str, *, reason_code: str | None = None) -> ToolResult:
        error = {"kind": kind.value, "code": code, "message": message}
        if reason_code is not None:
            error["reason_code"] = reason_code
        return cls(tool_name, False, error=error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "output": self.output,
            "error": dict(self.error) if self.error is not None else None,
        }


class Tool(Protocol):
    """A tool specification paired with an implementation."""

    @property
    def spec(self) -> ToolSpec: ...

    def execute(self, arguments: Mapping[str, JSONValue]) -> JSONValue: ...


def validate_arguments(spec: ToolSpec, arguments: Mapping[str, Any]) -> None:
    """Validate the strict object-schema subset used by the initial tools."""
    if not isinstance(arguments, Mapping):
        raise ValueError("arguments must be an object")
    schema = spec.input_schema
    properties = schema["properties"]
    required = schema.get("required", ())
    missing = set(required) - arguments.keys()
    extra = arguments.keys() - properties.keys()
    if missing:
        raise ValueError(f"missing required arguments: {', '.join(sorted(missing))}")
    if extra and schema.get("additionalProperties", True) is False:
        raise ValueError(f"unexpected arguments: {', '.join(sorted(extra))}")
    for name, value in arguments.items():
        property_schema = properties.get(name)
        if property_schema is not None and not _matches_type(value, property_schema["type"]):
            raise ValueError(f"argument {name!r} must be {property_schema['type']}")


def _validate_object_schema(schema: Any) -> None:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("input_schema must describe an object")
    properties = schema.get("properties")
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        raise ValueError("object schema needs properties and a required list")
    if any(not isinstance(key, str) or not isinstance(value, dict) for key, value in properties.items()):
        raise ValueError("schema properties must be named schema objects")
    if any(value.get("type") not in {"string", "integer", "number", "boolean", "object", "array"}
           for value in properties.values()):
        raise ValueError("schema properties must use supported JSON types")
    if any(not isinstance(name, str) or name not in properties for name in required):
        raise ValueError("required entries must name declared properties")
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        raise ValueError("additionalProperties must be a boolean")


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, (list, tuple))
    return False


def _freeze_mapping(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_mapping(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_mapping(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value
