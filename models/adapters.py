"""Provider-independent request, response, and backend contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType
from typing import Protocol, TypeAlias


MetadataValue: TypeAlias = str | int | float | bool | None


@dataclass(frozen=True)
class GenerationConfig:
    """Generation options shared by model backends."""

    max_new_tokens: int = 128

    def __post_init__(self) -> None:
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int):
            raise ValueError("max_new_tokens must be an integer")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")


@dataclass(frozen=True)
class ModelRequest:
    """A fully rendered prompt and its generation configuration."""

    prompt: str
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    response_schema: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(self.generation, GenerationConfig):
            raise ValueError("generation must be a GenerationConfig")
        if self.response_schema is not None:
            if not isinstance(self.response_schema, Mapping):
                raise ValueError("response_schema must be a mapping or None")
            try:
                schema = json.loads(json.dumps(dict(self.response_schema), ensure_ascii=False, allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise ValueError("response_schema must contain JSON-compatible values") from exc
            object.__setattr__(self, "response_schema", MappingProxyType(schema))


@dataclass(frozen=True)
class ModelResponse:
    """Generated text, token usage, finish reason, and backend metadata."""

    generated_text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)
    reasoning: str | None = None
    reasoning_details: object | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.generated_text, str):
            raise ValueError("generated_text must be a string")
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.finish_reason, str) or not self.finish_reason:
            raise ValueError("finish_reason must be a non-empty string")
        if self.reasoning is not None and not isinstance(self.reasoning, str):
            raise ValueError("reasoning must be a string or None")
        if self.reasoning_details is not None:
            try:
                json.dumps(self.reasoning_details, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("reasoning_details must contain JSON-compatible values") from exc
        metadata = dict(self.metadata)
        if any(not isinstance(key, str) or not isinstance(value, (str, int, float, bool, type(None)))
               for key, value in metadata.items()):
            raise ValueError("metadata must contain string keys and scalar values")
        object.__setattr__(self, "metadata", MappingProxyType(metadata))


@dataclass(frozen=True)
class ModelCallRecord:
    """Provider-neutral evidence about one model request and its parsed response."""

    request_status: str
    backend: str | None = None
    model_name: str | None = None
    device: str | None = None
    latency_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    parse_status: str = "not_run"
    action_type: str | None = None
    validation_status: str = "not_run"
    error_type: str | None = None
    error_message: str | None = None
    raw_generated_text: str | None = None
    requested_device: str | None = None
    provider: str | None = None
    request_id: str | None = None
    total_tokens: int | None = None
    served_model: str | None = None
    model_input: str | None = None
    generation_config: Mapping[str, object] | None = None
    response_metadata: Mapping[str, object] | None = None
    reasoning_status: str = "unavailable"
    reasoning: str | None = None
    reasoning_details: object | None = None

    def __post_init__(self) -> None:
        if self.request_status not in {"succeeded", "failed"}:
            raise ValueError("request_status must be succeeded or failed")
        if self.parse_status not in {"not_run", "passed", "failed"}:
            raise ValueError("parse_status must be not_run, passed, or failed")
        if self.validation_status not in {"not_run", "passed", "failed"}:
            raise ValueError("validation_status must be not_run, passed, or failed")
        if self.reasoning_status not in {"available", "unavailable"}:
            raise ValueError("reasoning_status must be available or unavailable")
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if self.latency_seconds is not None and (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(self.latency_seconds)
            or self.latency_seconds < 0
        ):
            raise ValueError("latency_seconds must be finite and nonnegative or None")
        for name in (
            "backend", "model_name", "device", "requested_device", "finish_reason", "action_type",
            "provider", "request_id", "served_model",
            "error_type", "error_message", "raw_generated_text",
            "model_input", "reasoning",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a string or None")
        for name in ("generation_config", "response_metadata"):
            value = getattr(self, name)
            if value is None:
                continue
            try:
                config = json.loads(json.dumps(dict(value), ensure_ascii=False, allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must contain JSON-compatible values") from exc
            object.__setattr__(self, name, MappingProxyType(config))
        if self.reasoning_details is not None:
            try:
                details = json.loads(json.dumps(self.reasoning_details, ensure_ascii=False, allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise ValueError("reasoning_details must contain JSON-compatible values") from exc
            object.__setattr__(self, "reasoning_details", details)

    def to_dict(self, *, include_raw_output: bool = False, include_model_input: bool = False) -> dict[str, object]:
        result = {
            "request_status": self.request_status,
            "backend": self.backend,
            "model_name": self.model_name,
            "device": self.device,
            "requested_device": self.requested_device,
            "latency_seconds": self.latency_seconds,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "finish_reason": self.finish_reason,
            "parse_status": self.parse_status,
            "action_type": self.action_type,
            "validation_status": self.validation_status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "provider": self.provider,
            "request_id": self.request_id,
            "total_tokens": self.total_tokens,
            "served_model": self.served_model,
            "generation_config": dict(self.generation_config) if self.generation_config is not None else None,
            "response_metadata": dict(self.response_metadata) if self.response_metadata is not None else None,
            "reasoning_status": self.reasoning_status,
            "reasoning": self.reasoning,
            "reasoning_details": self.reasoning_details,
        }
        if include_raw_output:
            result["raw_generated_text"] = self.raw_generated_text
        if include_model_input:
            result["model_input"] = self.model_input
        return result


class ModelBackend(Protocol):
    """Interface used by a future agent runtime, independent of model provider."""

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response for one fully rendered prompt."""
        ...
