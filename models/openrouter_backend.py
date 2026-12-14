"""OpenRouter Chat Completions adapter for the existing model contract."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from threading import local
import time
from typing import Any

import requests

from models.adapters import ModelRequest, ModelResponse

OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENPTS_ACTION_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "openpts_action",
        "strict": False,
        "schema": {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": ["send_message", "tool_call", "end_turn"]},
                "payload": {"type": "object"},
            },
            "required": ["action_type", "payload"],
            "additionalProperties": False,
        },
    },
}


class OpenRouterError(RuntimeError):
    """Sanitized OpenRouter request or response failure."""


class OpenRouterBackend:
    """Send the runtime's fully rendered prompt to OpenRouter."""

    def __init__(self, config_path: str | Path, *, session: Any | None = None) -> None:
        self._config_path = Path(config_path).resolve()
        try:
            self._config = json.loads(self._config_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("cannot read OpenRouter model configuration") from exc
        if not isinstance(self._config, dict) or self._config.get("model_name") != "OpenRouter":
            raise ValueError("model configuration must target OpenRouter")
        self._model = self._required_string("model")
        self._url = self._required_string("base_url")
        if self._url != OPENROUTER_CHAT_COMPLETIONS_URL:
            raise ValueError("OpenRouter base_url must use the official Chat Completions endpoint")
        self._timeout = self._config.get("timeout_seconds", 90)
        self._max_retries = self._config.get("max_retries", 1)
        self._reasoning_enabled = self._config.get("reasoning_enabled", True)
        self._response_format_type = self._config.get("response_format_type", "json_schema")
        self._max_completion_tokens = self._config.get("max_completion_tokens", 4096)
        if not isinstance(self._reasoning_enabled, bool):
            raise ValueError("reasoning_enabled must be a boolean")
        if self._response_format_type not in {"json_schema", "json_object"}:
            raise ValueError("response_format_type must be 'json_schema' or 'json_object'")
        if (isinstance(self._max_completion_tokens, bool)
                or not isinstance(self._max_completion_tokens, int)
                or self._max_completion_tokens < 1):
            raise ValueError("max_completion_tokens must be a positive integer")
        if (isinstance(self._timeout, bool) or not isinstance(self._timeout, (int, float))
                or self._timeout <= 0):
            raise ValueError("timeout_seconds must be positive")
        if isinstance(self._max_retries, bool) or not isinstance(self._max_retries, int) or not 0 <= self._max_retries <= 2:
            raise ValueError("max_retries must be between 0 and 2")
        self._api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        self._provided_session = session
        self._thread_sessions = local()

    def _request_session(self):
        """Use one requests.Session per worker thread for concurrent agent turns."""
        if self._provided_session is not None:
            return self._provided_session
        session = getattr(self._thread_sessions, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_sessions.session = session
        return session

    def _required_string(self, key: str) -> str:
        value = self._config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"OpenRouter configuration requires {key}")
        return value.strip()

    @property
    def observability_metadata(self) -> dict[str, str]:
        return {"backend": type(self).__name__, "model_name": self._model, "device": "remote:openrouter"}

    @property
    def max_completion_tokens(self) -> int:
        """Configured OpenRouter output ceiling for the selected model."""
        return self._max_completion_tokens

    @property
    def supports_response_schema(self) -> bool:
        """Whether this configuration requests JSON Schema structured output."""
        return self._response_format_type == "json_schema"

    @property
    def configuration_metadata(self) -> dict[str, Any]:
        import hashlib
        return {
            **self.observability_metadata,
            "configuration_ref": str(self._config_path),
            "configuration_sha256": hashlib.sha256(self._config_path.read_bytes()).hexdigest(),
            "configuration": dict(self._config),
        }

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest")
        if not self._api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is required")

        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": request.prompt}],
            "max_tokens": request.generation.max_new_tokens,
            "stream": False,
            "response_format": self._response_format(request),
            "provider": {"require_parameters": True},
        }
        if self._reasoning_enabled:
            # Low effort plus a larger total completion budget leaves room for
            # provider-returned reasoning and the agent's final action.
            body["reasoning"] = {"enabled": True, "effort": "low", "exclude": False}
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        started = time.perf_counter()
        for attempt in range(self._max_retries + 1):
            try:
                response = self._request_session().post(
                    self._url, headers=headers, json=body, timeout=self._timeout
                )
            except requests.Timeout as exc:
                raise OpenRouterError("OpenRouter request timed out") from exc
            except requests.RequestException as exc:
                raise OpenRouterError("OpenRouter connection failed") from exc

            status = response.status_code
            if status in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                continue
            if status in (401, 403):
                raise OpenRouterError("OpenRouter authentication failed")
            if status == 429:
                raise OpenRouterError("OpenRouter rate limit exceeded")
            if status < 200 or status >= 300:
                raise OpenRouterError(f"OpenRouter request failed with HTTP {status}")
            try:
                data = response.json()
                choice = data["choices"][0]
                message = choice["message"]
                usage = data.get("usage") or {}
                finish = choice.get("finish_reason") or "unknown"
                if not isinstance(finish, str):
                    raise ValueError
                text = message.get("content")
                if finish == "length":
                    raise OpenRouterError(
                        "OpenRouter exhausted max_tokens before completing the response "
                        "(finish_reason=length); generated content may be truncated"
                    )
                if not isinstance(text, str) or not text.strip():
                    raise OpenRouterError("OpenRouter returned empty final content")
                input_tokens = _token_count(usage.get("prompt_tokens"))
                output_tokens = _token_count(usage.get("completion_tokens"))
            except OpenRouterError:
                raise
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                raise OpenRouterError("OpenRouter returned an empty or malformed response") from exc
            provider = data.get("provider")
            cost = usage.get("cost")
            cost_usd = (
                float(cost)
                if isinstance(cost, (int, float)) and not isinstance(cost, bool)
                and math.isfinite(cost) and cost >= 0
                else None
            )
            metadata = {
                **self.observability_metadata,
                "served_model": data.get("model") if isinstance(data.get("model"), str) else self._model,
                "request_id": data.get("id") if isinstance(data.get("id"), str) else None,
                "provider": provider if isinstance(provider, str) else None,
                "total_tokens": _token_count(usage.get("total_tokens"), default=input_tokens + output_tokens),
                "latency_seconds": time.perf_counter() - started,
                "cost_usd": cost_usd,
            }
            reasoning = message.get("reasoning")
            if reasoning is not None and not isinstance(reasoning, str):
                raise OpenRouterError("OpenRouter returned malformed reasoning content")
            reasoning_details = message.get("reasoning_details")
            try:
                return ModelResponse(
                    text, input_tokens, output_tokens, finish, metadata,
                    reasoning=reasoning, reasoning_details=reasoning_details,
                )
            except ValueError as exc:
                raise OpenRouterError("OpenRouter returned malformed reasoning metadata") from exc
        raise OpenRouterError("OpenRouter request failed")

    def _response_format(self, request: ModelRequest) -> dict[str, Any]:
        if self._response_format_type == "json_object":
            return {"type": "json_object"}
        if request.response_schema is None:
            return OPENPTS_ACTION_FORMAT
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "openpts_action",
                "strict": True,
                "schema": dict(request.response_schema),
            },
        }


def _token_count(value: Any, *, default: int = 0) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return default
