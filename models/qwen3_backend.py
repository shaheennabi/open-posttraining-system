"""Qwen3 0.6B implementation of the shared model backend interface."""

from __future__ import annotations

import json
import hashlib
from threading import RLock
from pathlib import Path
from typing import Any

from models.adapters import GenerationConfig, ModelBackend, ModelRequest, ModelResponse
from models.device import DeviceSelection, resolve_device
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
        selection: DeviceSelection | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        config_path: str | Path | None = None,
    ) -> None:
        if not callable(model):
            raise TypeError("model must be the callable returned by models.policy.load_model")
        if not isinstance(tokenizer, Qwen3Tokenizer):
            raise TypeError("tokenizer must be a Qwen3Tokenizer")
        if not isinstance(use_chat_template, bool) or not isinstance(enable_thinking, bool):
            raise ValueError("chat template and thinking settings must be booleans")
        self._model = model
        self._tokenizer = tokenizer
        self._selection = selection or resolve_device("auto")
        self._use_chat_template = use_chat_template
        self._enable_thinking = enable_thinking
        self._config_path = Path(config_path).resolve() if config_path is not None else None
        self._last_generation_diagnostics: dict[str, Any] = {}

    @property
    def observability_metadata(self) -> dict[str, str]:
        """Return the selected model implementation and device without exposing weights."""
        return {
            "backend": type(self).__name__,
            "model_name": MODEL_NAME,
            "device": f"{self._selection.platform}:{self._selection.device.id}",
            "requested_device": self._selection.requested_backend,
        }

    @property
    def runtime_diagnostics(self) -> dict[str, Any]:
        """Expose scalar placement and size facts without exposing parameter arrays."""
        diagnostic = getattr(self._model, "runtime_diagnostics", None)
        if not callable(diagnostic):
            return {"availability": "unavailable"}
        return dict(diagnostic())

    @property
    def last_generation_diagnostics(self) -> dict[str, Any]:
        return dict(self._last_generation_diagnostics)

    @property
    def configuration_metadata(self) -> dict[str, Any]:
        config_path = self._config_path
        config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest() if config_path is not None else None
        configuration = None
        if config_path is not None:
            with config_path.open("r", encoding="utf-8") as source:
                configuration = json.load(source)
        return {
            **self.observability_metadata,
            "configuration_ref": str(config_path) if config_path is not None else None,
            "configuration_sha256": config_hash,
            "configuration": configuration,
            "decoding": "greedy",
            "use_chat_template": self._use_chat_template,
            "enable_thinking": self._enable_thinking,
        }

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = DEFAULT_BACKEND_CONFIG,
        *,
        device_backend: str = "auto",
    ) -> Qwen3Backend:
        """Load the local Qwen3 checkpoint and tokenizer once for this backend instance."""
        selection = resolve_device(device_backend)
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

        model = load_model(model_path, rope_theta=architecture["rope_theta"], device=selection.device)
        tokenizer = Qwen3Tokenizer(
            tokenizer_path,
            tokenizer_config_path=tokenizer_config_path,
        )
        return cls(
            model,
            tokenizer,
            selection=selection,
            use_chat_template=config.get("use_chat_template", True),
            enable_thinking=config.get("enable_thinking", False),
            config_path=path,
        )

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest")
        self._last_generation_diagnostics = {}
        generated_text, details = generate_text(
            request.prompt,
            self._model,
            self._tokenizer,
            max_new_tokens=request.generation.max_new_tokens,
            use_chat_template=self._use_chat_template,
            enable_thinking=self._enable_thinking,
            stream_output=False,
            return_metadata=True,
            device=self._selection.device,
        )
        self._last_generation_diagnostics = {
            key: value for key, value in details.items()
            if key not in {"input_tokens", "output_tokens", "finish_reason"}
        }
        return ModelResponse(
            generated_text=generated_text,
            input_tokens=details["input_tokens"],
            output_tokens=details["output_tokens"],
            finish_reason=details["finish_reason"],
            metadata={
                **self.observability_metadata,
                "decoding": "greedy",
                "use_chat_template": self._use_chat_template,
                "enable_thinking": self._enable_thinking,
                **{key: value for key, value in details.items()
                   if key not in {"input_tokens", "output_tokens", "finish_reason"}},
            },
        )

    @staticmethod
    def _resolve_path(project_root: Path, value: Any, name: str) -> Path:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty path")
        candidate = Path(value)
        return (candidate if candidate.is_absolute() else project_root / candidate).resolve()


_shared_backend: Qwen3Backend | None = None
_shared_openrouter: dict[Path, ModelBackend] = {}
_shared_lock = RLock()


def load_shared_backend(
    device_backend: str = "auto",
    *,
    config_path: str | Path = DEFAULT_BACKEND_CONFIG,
    replica: int = 0,
) -> ModelBackend:
    """Load the explicitly configured shared model backend."""
    global _shared_backend
    requested_config = Path(config_path).resolve()
    if requested_config != DEFAULT_BACKEND_CONFIG.resolve():
        try:
            with requested_config.open("r", encoding="utf-8-sig") as source:
                requested_model_name = json.load(source).get("model_name")
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read model backend configuration {requested_config}: {exc}") from exc
        if requested_model_name == "OpenRouter":
            with _shared_lock:
                if requested_config not in _shared_openrouter:
                    from models.openrouter_backend import OpenRouterBackend
                    _shared_openrouter[requested_config] = OpenRouterBackend(requested_config)
                return _shared_openrouter[requested_config]
        if requested_model_name == "Qwen3-4B-Instruct-2507":
            return _load_shared_qwen3_4b(device_backend, requested_config, replica)
    with _shared_lock:
        if _shared_backend is not None:
            if device_backend != "auto":
                requested = resolve_device(device_backend)
                if requested.device != _shared_backend._selection.device:
                    raise ValueError(
                        "the shared Qwen3 backend is already loaded on "
                        f"{_shared_backend._selection.platform}; restart the process to select another device"
                    )
            if _shared_backend._config_path != requested_config:
                raise ValueError(
                    "the shared Qwen3 backend is already loaded from another configuration; "
                    "restart the process to select another model configuration"
                )
            return _shared_backend
        _shared_backend = Qwen3Backend.from_config(
            requested_config, device_backend=device_backend
        )
        return _shared_backend


_shared_qwen3_4b: dict[tuple[Path, int], ModelBackend] = {}


def _load_shared_qwen3_4b(device_backend: str, config_path: Path, replica: int) -> ModelBackend:
    """Route an explicitly selected 4B config through the same backend entry point."""
    if replica not in (0, 1):
        raise ValueError("replica must be 0 or 1")
    key = (config_path, replica)
    with _shared_lock:
        if key not in _shared_qwen3_4b:
            from models.qwen3_4b_backend import Qwen3_4BBackend
            _shared_qwen3_4b[key] = Qwen3_4BBackend.from_config(
                config_path, device_backend=device_backend, replica=replica)
        elif device_backend != "auto":
            backend = _shared_qwen3_4b[key]
            if backend.tensor_parallel is not None:
                if device_backend != backend.selection.platform:
                    raise ValueError(f"the shared Qwen3-4B backend is already loaded on {backend.selection.platform}")
            else:
                from models.device import resolve_device
                if backend.selection.device != resolve_device(device_backend).device:
                    raise ValueError("the shared Qwen3-4B backend is already loaded on another device")
        return _shared_qwen3_4b[key]
