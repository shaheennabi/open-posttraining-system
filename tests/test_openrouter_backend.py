"""Offline unit coverage for the OpenRouter model adapter."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock

import pytest
import requests

from models.adapters import GenerationConfig, ModelRequest, ModelResponse
from models.openrouter_backend import OPENPTS_ACTION_FORMAT, OpenRouterBackend, OpenRouterError


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/model/openrouter_qwen4_35b_a3b.json"


class FakeResponse:
    def __init__(self, status=200, data=None):
        self.status_code = status
        self._data = data if data is not None else {
            "id": "req-test", "model": "qwen/qwen4-35b-a3b", "provider": "test-provider",
            "choices": [{"message": {"content": "generated"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def _backend(monkeypatch, session):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return OpenRouterBackend(CONFIG, session=session)


def test_serializes_model_auth_prompt_and_generation_and_parses_metadata(monkeypatch):
    session = FakeSession([FakeResponse()])
    backend = _backend(monkeypatch, session)
    prompt = "System instructions: preserve these\n\nConversation history: first, second\nCurrent observation: ..."
    result = backend.generate(ModelRequest(prompt, GenerationConfig(max_new_tokens=37)))

    url, call = session.calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert call["json"] == {
        "model": "qwen/qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 37,
        "stream": False,
        "reasoning": {"enabled": True, "effort": "low", "exclude": False},
        "response_format": OPENPTS_ACTION_FORMAT,
        "provider": {"require_parameters": True},
    }
    assert call["timeout"] == 90
    assert isinstance(result, ModelResponse)
    assert (result.generated_text, result.input_tokens, result.output_tokens, result.finish_reason) == (
        "generated", 12, 4, "stop",
    )
    assert result.metadata["total_tokens"] == 16
    assert result.metadata["provider"] == "test-provider"
    assert result.metadata["request_id"] == "req-test"
    assert result.metadata["model_name"] == "qwen/qwen4-35b-a3b"
    assert result.metadata["latency_seconds"] >= 0


def test_sends_per_agent_strict_response_schema(monkeypatch):
    session = FakeSession([FakeResponse()])
    backend = _backend(monkeypatch, session)
    schema = {
        "type": "object",
        "properties": {"recipient_id": {"type": "string", "enum": ["agent_2"]}},
        "required": ["recipient_id"],
        "additionalProperties": False,
    }

    backend.generate(ModelRequest("prompt", response_schema=schema))

    response_format = session.calls[0][1]["json"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == schema


def test_model_identifier_can_be_changed_without_runtime_changes(monkeypatch, tmp_path):
    data = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    data["model"] = "deepseek/deepseek-v4.1-flash-1017"
    config = tmp_path / "openrouter.json"
    config.write_text(json.dumps(data), encoding="utf-8")
    session = FakeSession([FakeResponse()])
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    backend = OpenRouterBackend(config, session=session)
    backend.generate(ModelRequest("one prompt"))
    assert session.calls[0][1]["json"]["model"] == "deepseek/deepseek-v4.1-flash-1017"


def test_preserves_returned_reasoning_separately_from_final_response(monkeypatch):
    response_data = {
        "choices": [{"message": {
            "content": "{\"action_type\":\"send_message\",\"payload\":{}}",
            "reasoning": "The agent considered the available message.",
            "reasoning_details": [{"type": "reasoning.text", "text": "provider trace"}],
        }, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
    }
    result = _backend(monkeypatch, FakeSession([FakeResponse(data=response_data)])).generate(ModelRequest("prompt"))
    assert result.generated_text.startswith("{\"action_type\"")
    assert result.reasoning == "The agent considered the available message."
    assert result.reasoning_details == [{"type": "reasoning.text", "text": "provider trace"}]


def test_records_reasoning_unavailable_when_provider_omits_it(monkeypatch):
    result = _backend(monkeypatch, FakeSession([FakeResponse()])).generate(ModelRequest("prompt"))
    assert result.reasoning is None
    assert result.reasoning_details is None


def test_identifies_reasoning_that_exhausts_output_budget(monkeypatch):
    response_data = {
        "choices": [{"message": {"content": None, "reasoning": "provider reasoning"},
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5156, "completion_tokens": 512},
    }
    backend = _backend(monkeypatch, FakeSession([FakeResponse(data=response_data)]))
    with pytest.raises(OpenRouterError, match="exhausted max_tokens.*finish_reason=length"):
        backend.generate(ModelRequest("prompt", GenerationConfig(max_new_tokens=512)))


def test_rejects_truncated_nonempty_response_when_output_budget_is_exhausted(monkeypatch):
    response_data = {
        "choices": [{"message": {"content": '{"action_type":"send_message","payload":{"messages":['},
                     "finish_reason": "length"}],
        "usage": {"prompt_tokens": 7212, "completion_tokens": 4096},
    }
    backend = _backend(monkeypatch, FakeSession([FakeResponse(data=response_data)]))
    with pytest.raises(OpenRouterError, match="before completing the response.*truncated"):
        backend.generate(ModelRequest("prompt", GenerationConfig(max_new_tokens=4096)))


def test_missing_api_key_is_explicit_and_never_sends(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    session = FakeSession([])
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY is required"):
        OpenRouterBackend(CONFIG, session=session).generate(ModelRequest("prompt"))
    assert session.calls == []


def test_authentication_error_does_not_include_response_body_or_key(monkeypatch):
    session = FakeSession([FakeResponse(401, {"error": {"message": "Bearer leaked-secret"}})])
    with pytest.raises(OpenRouterError, match="authentication failed") as exc:
        _backend(monkeypatch, session).generate(ModelRequest("prompt"))
    assert "leaked-secret" not in str(exc.value)
    assert "test-key" not in str(exc.value)


def test_invalid_model_error_is_reported_without_response_details(monkeypatch):
    session = FakeSession([FakeResponse(404, {"error": {"message": "private upstream detail"}})])
    with pytest.raises(OpenRouterError, match="HTTP 404") as exc:
        _backend(monkeypatch, session).generate(ModelRequest("prompt"))
    assert "private upstream detail" not in str(exc.value)


def test_rate_limit_retry_is_bounded(monkeypatch):
    session = FakeSession([FakeResponse(429), FakeResponse(429), FakeResponse(429)])
    with pytest.raises(OpenRouterError, match="rate limit"):
        _backend(monkeypatch, session).generate(ModelRequest("prompt"))
    assert len(session.calls) == 2


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (requests.Timeout("secret timeout detail"), "timed out"),
        (requests.ConnectionError("secret connection detail"), "connection failed"),
    ],
)
def test_timeout_and_connection_errors_are_sanitized(monkeypatch, failure, message):
    session = FakeSession([failure])
    with pytest.raises(OpenRouterError, match=message) as exc:
        _backend(monkeypatch, session).generate(ModelRequest("prompt"))
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("data", [{}, {"choices": []}])
def test_empty_or_malformed_response_fails_without_fabricating_output(monkeypatch, data):
    session = FakeSession([FakeResponse(data=data)])
    with pytest.raises(OpenRouterError, match="malformed response"):
        _backend(monkeypatch, session).generate(ModelRequest("prompt"))


def test_invalid_json_response_is_sanitized(monkeypatch):
    class InvalidJsonResponse(FakeResponse):
        def json(self):
            raise ValueError("private malformed body")

    session = FakeSession([InvalidJsonResponse()])
    with pytest.raises(OpenRouterError, match="malformed response") as exc:
        _backend(monkeypatch, session).generate(ModelRequest("prompt"))
    assert "private malformed body" not in str(exc.value)


def test_runtime_accepts_backend_contract_without_provider_specific_adaptation(monkeypatch):
    from agents.runtime import AgentRuntime

    backend = _backend(monkeypatch, FakeSession([FakeResponse()]))
    runtime = AgentRuntime(backend=backend)
    assert runtime.backend_metadata["model_name"] == "qwen/qwen4-35b-a3b"


def test_existing_backend_selector_routes_openrouter_before_device_selection(monkeypatch):
    from models import device
    from models.qwen3_backend import load_shared_backend

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(device, "resolve_device", lambda *_args, **_kwargs: pytest.fail("hardware selected"))
    backend = load_shared_backend("tpu", config_path=CONFIG)
    assert load_shared_backend("gpu", config_path=CONFIG) is backend
    assert isinstance(backend, OpenRouterBackend)
    assert backend.observability_metadata["model_name"] == "qwen/qwen4-35b-a3b"


def test_default_http_sessions_are_thread_local_for_concurrent_agent_requests(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-key")
    barrier = Barrier(2)
    lock = Lock()
    sessions = []

    class ConcurrentFakeSession:
        def post(self, _url, **_kwargs):
            barrier.wait(timeout=3)
            return FakeResponse()

    def make_session():
        session = ConcurrentFakeSession()
        with lock:
            sessions.append(session)
        return session

    monkeypatch.setattr("models.openrouter_backend.requests.Session", make_session)
    backend = OpenRouterBackend(CONFIG)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda prompt: backend.generate(ModelRequest(prompt)), ("first", "second")))

    assert len(sessions) == 2
    assert sessions[0] is not sessions[1]
    assert [response.generated_text for response in responses] == ["generated", "generated"]
