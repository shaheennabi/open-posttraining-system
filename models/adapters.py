"""Provider-independent request, response, and backend contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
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

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(self.generation, GenerationConfig):
            raise ValueError("generation must be a GenerationConfig")


@dataclass(frozen=True)
class ModelResponse:
    """Generated text, token usage, finish reason, and backend metadata."""

    generated_text: str
    input_tokens: int
    output_tokens: int
    finish_reason: str
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.generated_text, str):
            raise ValueError("generated_text must be a string")
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.finish_reason, str) or not self.finish_reason:
            raise ValueError("finish_reason must be a non-empty string")
        metadata = dict(self.metadata)
        if any(not isinstance(key, str) or not isinstance(value, (str, int, float, bool, type(None)))
               for key, value in metadata.items()):
            raise ValueError("metadata must contain string keys and scalar values")
        object.__setattr__(self, "metadata", MappingProxyType(metadata))


class ModelBackend(Protocol):
    """Interface used by a future agent runtime, independent of model provider."""

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response for one fully rendered prompt."""
        ...
