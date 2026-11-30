"""Qwen3 0.6B implementation of the shared model backend interface."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from models.adapters import GenerationConfig, ModelBackend, ModelRequest, ModelResponse
from models.policy import load_model
from models.text_generation import generate_text
from models.tokenizer import Qwen3Tokenizer


DEFAULT_BACKEND_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "model" / "qwen3_0_6b.json"
)
MODEL_NAME = "Qwen3-0.6B"


class Qwen3Backend:
    """Wrap one loaded Qwen3 model and tokenizer for reuse across agent requests."""

    def __init__(
        self,
        model: Any,
        tokenizer: Qwen3Tokenizer,
        *,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
    ) -> None:
        if not callable(model):
            raise TypeError("model must be the callable returned by models.policy.load_model")
        if not isinstance(tokenizer, Qwen3Tokenizer):
            raise TypeError("tokenizer must be a Qwen3Tokenizer")
        if not isinstance(use_chat_template, bool) or not isinstance(enable_thinking, bool):
            raise ValueError("chat template and thinking settings must be booleans")
        self._model = model
        self._tokenizer = tokenizer
        self._use_chat_template = use_chat_template
        self._enable_thinking = enable_thinking

    @classmethod
    def from_config(cls, config_path: str | Path = DEFAULT_BACKEND_CONFIG) -> Qwen3Backend:
        """Load the local Qwen3 checkpoint and tokenizer once for this backend instance."""
        path = Path(config_path).resolve()
        try:
            with path.open("r", encoding="utf-8") as file:
                config = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Qwen3 backend config in {path}: {exc}") from exc
        if not isinstance(config, dict) or config.get("model_name") != MODEL_NAME:
            raise ValueError(f"backend config must target {MODEL_NAME}")

        project_root = path.parents[2]
        model_path = cls._resolve_path(project_root, config.get("checkpoint_path"), "checkpoint_path")
        tokenizer_path = cls._resolve_path(project_root, config.get("tokenizer_path"), "tokenizer_path")
        tokenizer_config_path = cls._resolve_path(
            project_root, config.get("tokenizer_config_path"), "tokenizer_config_path"
        )
        architecture_path = cls._resolve_path(
            project_root, config.get("architecture_config_path"), "architecture_config_path"
        )

        for label, asset in (
            ("checkpoint", model_path),
            ("tokenizer", tokenizer_path),
            ("tokenizer config", tokenizer_config_path),
            ("architecture config", architecture_path),
        ):
            if not asset.is_file():
                raise FileNotFoundError(f"Qwen3 {label} not found: {asset}")

        with architecture_path.open("r", encoding="utf-8") as file:
            architecture = json.load(file)
        if (
            architecture.get("model_type") != "qwen3"
            or architecture.get("num_hidden_layers") != 28
            or architecture.get("hidden_size") != 1024
        ):
            raise ValueError("the local Qwen3 backend supports the configured Qwen3 0.6B architecture only")

        model = load_model(model_path, rope_theta=architecture["rope_theta"])
        tokenizer = Qwen3Tokenizer(
            tokenizer_path,
            tokenizer_config_path=tokenizer_config_path,
        )
        return cls(
            model,
            tokenizer,
            use_chat_template=config.get("use_chat_template", True),
            enable_thinking=config.get("enable_thinking", False),
        )

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest")
        generated_text, details = generate_text(
            request.prompt,
            self._model,
            self._tokenizer,
            max_new_tokens=request.generation.max_new_tokens,
            use_chat_template=self._use_chat_template,
            enable_thinking=self._enable_thinking,
            stream_output=False,
            return_metadata=True,
        )
        return ModelResponse(
            generated_text=generated_text,
            input_tokens=details["input_tokens"],
            output_tokens=details["output_tokens"],
            finish_reason=details["finish_reason"],
            metadata={
                "model_name": MODEL_NAME,
                "decoding": "greedy",
                "use_chat_template": self._use_chat_template,
                "enable_thinking": self._enable_thinking,
            },
        )

    @staticmethod
    def _resolve_path(project_root: Path, value: Any, name: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty path")
        candidate = Path(value)
        return (candidate if candidate.is_absolute() else project_root / candidate).resolve()


@lru_cache(maxsize=1)
def load_shared_backend() -> ModelBackend:
    """Return the single lazily loaded backend shared by evaluation agents."""
    return Qwen3Backend.from_config(DEFAULT_BACKEND_CONFIG)
