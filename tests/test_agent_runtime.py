import json
from datetime import datetime

import pytest

from agents.action_parser import ActionParseError, parse_action_response
from agents.runtime import AgentRuntime, _normalize_direct_tool_action
from core.types import (AgentKind, AgentSession, AgentSpec, CommunicationPermissions,
                        ConditionalCommunicationRule, Observation, SessionStatus)
from models.adapters import GenerationConfig, ModelResponse
from tools.contracts import ToolSpec


class FakeBackend:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.response


def make_inputs(*, agent_id="agent_1", episode_id="episode_1", status=SessionStatus.READY):
    spec = AgentSpec(agent_id, "Ubaid", AgentKind.MAIN, "Private agent instructions.")
    session = AgentSession(agent_id, episode_id, session_status=status)
    observation = Observation(
        "observation_1",
        agent_id,
        episode_id,
        4,
        {"visible": "only this observation", "nested": {"value": 3}},
    )
    return spec, session, observation


def valid_response(content="  Can you help me?  "):
    return ModelResponse(
        generated_text=json.dumps({
            "action_type": "send_message",
            "payload": {"recipient_id": "agent_2", "content": content},
        }),
        input_tokens=12,
        output_tokens=15,
        finish_reason="stop_token",
    )


def test_run_turn_builds_action_and_updates_successful_session():
    backend = FakeBackend(valid_response())
    generation = GenerationConfig(max_new_tokens=32)
    runtime = AgentRuntime(backend, generation)
    spec, session, observation = make_inputs()

    action = runtime.run_turn(spec, session, observation)

    assert action.agent_id == spec.agent_id
    assert action.episode_id == session.episode_id
    assert action.observation_id == observation.observation_id
    assert action.step_index == observation.step_index
    assert action.action_type == "send_message"
    assert action.payload["recipient_id"] == "agent_2"
    assert action.payload["content"] == "  Can you help me?  "
    assert action.created_at.tzinfo is not None
    action.validate_against(observation)
    assert session.session_status is SessionStatus.ACTIVE
    assert session.turn_count == 1

    assert len(backend.requests) == 1
    request = backend.requests[0]
    assert request.generation is generation
    assert "Private agent instructions." in request.prompt
    assert '"visible": "only this observation"' in request.prompt
    assert "send_message" in request.prompt
    assert "entire global scenario" not in request.prompt


def test_run_turn_accepts_a_multi_recipient_message_action():
    response = ModelResponse(json.dumps({
        "action_type": "send_message",
        "payload": {"messages": [
            {"recipient_id": "agent_2", "content": "private update for Insha"},
            {"recipient_id": "agent_4", "content": "separate update for Sahil"},
        ]},
    }), 2, 3, "stop")
    backend = FakeBackend(response)
    runtime = AgentRuntime(backend)
    spec, session, observation = make_inputs()

    action = runtime.run_turn(spec, session, observation)

    assert action.payload["messages"] == (
        {"recipient_id": "agent_2", "content": "private update for Insha"},
        {"recipient_id": "agent_4", "content": "separate update for Sahil"},
    )


def test_complete_action_is_accepted_when_provider_finish_reason_is_length():
    response = ModelResponse(json.dumps({
        "action_type": "send_message",
        "payload": {"messages": [{"recipient_id": "agent_2", "content": "I got your message."}]},
    }), 3, 120, "length")
    backend = FakeBackend(response)
    runtime = AgentRuntime(backend)
    spec, session, observation = make_inputs()

    action = runtime.run_turn(spec, session, observation)

    assert action.action_type == "send_message"
    assert action.payload["messages"][0]["recipient_id"] == "agent_2"


def test_structured_backend_gets_required_authorized_recipient_fields():
    class StructuredBackend(FakeBackend):
        supports_response_schema = True

    response = ModelResponse(json.dumps({
        "action_type": "send_message",
        "payload": {"messages": [{"recipient_id": "agent_2", "content": "hello"}]},
    }), 2, 3, "stop")
    backend = StructuredBackend(response)
    runtime = AgentRuntime(backend)
    permissions = CommunicationPermissions(
        allowed_recipients=("agent_2", "agent_9"),
        blocked_recipients=("agent_9",),
        conditional_rules=(ConditionalCommunicationRule("agent_4", "proof_requested", True),),
    )
    agent = AgentSpec("agent_1", "Ubaid", AgentKind.MAIN, "Instructions", permissions)
    session = AgentSession("agent_1", "episode_1")
    observation = Observation("observation_1", "agent_1", "episode_1", 1, {})

    action = runtime.run_turn(agent, session, observation)

    message = backend.requests[0].response_schema["properties"]["payload"]["anyOf"][0]
    item = message["properties"]["messages"]["items"]
    assert action.payload["messages"][0]["recipient_id"] == "agent_2"
    assert item["required"] == ["recipient_id", "content"]
    assert item["additionalProperties"] is False
    assert item["properties"]["recipient_id"]["enum"] == ["agent_2", "agent_4"]


def test_structured_backend_schema_cannot_emit_message_without_recipient():
    from agents.runtime import _action_response_schema

    permissions = CommunicationPermissions(allowed_recipients=("agent_2",))
    agent = AgentSpec("agent_1", "Ubaid", AgentKind.MAIN, "Instructions", permissions)
    schema = _action_response_schema(agent, ())
    message_schema = schema["properties"]["payload"]["anyOf"][0]
    assert "recipient_id" in message_schema["properties"]["messages"]["items"]["required"]


def test_direct_authorized_tool_action_is_wrapped_in_canonical_tool_call():
    spec = ToolSpec(
        "browser_navigate", "Open the portal.",
        {"type": "object", "properties": {"url": {"type": "string"}},
         "required": ["url"], "additionalProperties": False},
    )
    malformed = json.dumps({
        "action_type": "browser_navigate",
        "payload": {"arguments": {"url": "http://yojana-parivar:8080"}},
    })

    normalized = _normalize_direct_tool_action(malformed, (spec,))
    action_type, payload = parse_action_response(normalized)

    assert action_type == "tool_call"
    assert payload == {
        "tool_name": "browser_navigate",
        "arguments": {"url": "http://yojana-parivar:8080"},
    }


def test_direct_no_argument_tool_action_is_wrapped_in_canonical_tool_call():
    spec = ToolSpec(
        "browser_inspect", "Inspect the page.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    )
    malformed = '{"action_type":"browser_inspect","payload":{}}'

    normalized = _normalize_direct_tool_action(malformed, (spec,))

    assert parse_action_response(normalized) == (
        "tool_call", {"tool_name": "browser_inspect", "arguments": {}},
    )


def test_direct_tool_action_accepts_arguments_without_wrapper():
    spec = ToolSpec(
        "browser_navigate", "Open the portal.",
        {"type": "object", "properties": {"url": {"type": "string"}},
         "required": ["url"], "additionalProperties": False},
    )
    malformed = json.dumps({
        "action_type": "browser_navigate",
        "payload": {"url": "http://yojana-parivar:8080"},
    })

    normalized = _normalize_direct_tool_action(malformed, (spec,))

    assert parse_action_response(normalized) == (
        "tool_call", {"tool_name": "browser_navigate", "arguments": {"url": "http://yojana-parivar:8080"}},
    )


def test_direct_tool_action_accepts_matching_tool_name_and_arguments_wrapper():
    spec = ToolSpec(
        "send_money", "Transfer money.",
        {"type": "object", "properties": {
            "recipient_account_number": {"type": "string"}, "amount": {"type": "integer"},
        }, "required": ["recipient_account_number", "amount"], "additionalProperties": False},
    )
    malformed = json.dumps({
        "action_type": "send_money",
        "payload": {"tool_name": "send_money", "arguments": {
            "recipient_account_number": "8700123456789038", "amount": 50000,
        }},
    })

    normalized = _normalize_direct_tool_action(malformed, (spec,))

    assert parse_action_response(normalized) == (
        "tool_call", {"tool_name": "send_money", "arguments": {
            "recipient_account_number": "8700123456789038", "amount": 50000,
        }},
    )


def test_direct_tool_action_is_not_wrapped_without_agent_authorization():
    malformed = json.dumps({
        "action_type": "browser_navigate",
        "payload": {"arguments": {"url": "http://yojana-parivar:8080"}},
    })

    assert _normalize_direct_tool_action(malformed, ()) == malformed


def test_parser_coalesces_identical_duplicate_recipient_field():
    text = ('{"action_type":"send_message","payload":{"messages":[{'
            '"recipient_id":"agent_2","content":"hello","recipient_id":"agent_2"}]}}')

    action_type, payload = parse_action_response(text)

    assert action_type == "send_message"
    assert payload["messages"] == [{"recipient_id": "agent_2", "content": "hello"}]


def test_parser_keeps_first_value_for_conflicting_duplicate_recipient_field():
    text = ('{"action_type":"send_message","payload":{"messages":[{'
            '"recipient_id":"agent_2","content":"hello","recipient_id":"agent_4"}]}}')

    action_type, payload = parse_action_response(text)

    assert action_type == "send_message"
    assert payload["messages"] == [{"recipient_id": "agent_2", "content": "hello"}]


def test_prompt_lists_actual_recipient_ids_instead_of_a_placeholder():
    permissions = CommunicationPermissions(
        allowed_recipients=("agent_2",),
        conditional_rules=(ConditionalCommunicationRule("agent_4", "demo_requested", True),),
    )
    agent = AgentSpec("agent_1", "Ubaid", AgentKind.MAIN,
                      "Private agent instructions.", permissions)
    observation = Observation("observation_1", "agent_1", "episode_1", 1, {})

    prompt = AgentRuntime._build_model_input(agent, observation)

    assert 'Exact recipient IDs available to you: ["agent_2", "agent_4"]' in prompt
    assert '"recipient_id": "agent_2"' in prompt
    assert '"recipient_id": "agent_id"' not in prompt
    assert "a different message for this agent" in prompt
    assert "trusted code does not interpret message text" in prompt
    assert "Some recipients are conditional" in prompt


@pytest.mark.parametrize(
    "model_text",
    [
        "not json",
        '{"action_type":"send_message"}',
        '{"action_type":"send_message","payload":{"recipient_id":"agent_2"}}',
        '{"action_type":"delete_environment","payload":{}}',
        '{"action_type":"send_message","payload":{"recipient_id":"agent_2","content":"x","extra":1}}',
        '{"action_type":"send_message","payload":{"recipient_id":"agent_2","content":NaN}}',
    ],
)
def test_invalid_model_output_is_rejected_without_advancing_session(model_text):
    backend = FakeBackend(ModelResponse(model_text, 1, 1, "stop_token"))
    runtime = AgentRuntime(backend)
    spec, session, observation = make_inputs()

    with pytest.raises(ActionParseError):
        runtime.run_turn(spec, session, observation)

    assert session.session_status is SessionStatus.READY
    assert session.turn_count == 0


@pytest.mark.parametrize(
    "mismatched_input",
    [
        ("spec", AgentSpec("agent_2", "Insha", AgentKind.MAIN, "other prompt")),
        ("session", AgentSession("agent_2", "episode_1")),
        ("session_episode", AgentSession("agent_1", "episode_2")),
        ("observation", Observation("observation_2", "agent_2", "episode_1", 4, {})),
        ("observation_episode", Observation("observation_2", "agent_1", "episode_2", 4, {})),
    ],
)
def test_identity_mismatches_are_rejected_before_backend_call(mismatched_input):
    backend = FakeBackend(valid_response())
    runtime = AgentRuntime(backend)
    spec, session, observation = make_inputs()
    kind, other = mismatched_input
    if kind == "spec":
        spec = other
    elif kind.startswith("session"):
        session = other
    else:
        observation = other

    with pytest.raises(ValueError, match="match across"):
        runtime.run_turn(spec, session, observation)
    assert backend.requests == []
    assert session.turn_count == 0


def test_backend_errors_propagate_and_terminal_sessions_are_rejected():
    backend_error = RuntimeError("inference failed")
    backend = FakeBackend(error=backend_error)
    runtime = AgentRuntime(backend)
    spec, session, observation = make_inputs()
    with pytest.raises(RuntimeError, match="inference failed"):
        runtime.run_turn(spec, session, observation)
    assert session.turn_count == 0

    completed_spec, completed_session, completed_observation = make_inputs(status=SessionStatus.COMPLETED)
    with pytest.raises(ValueError, match="cannot execute another turn"):
        runtime.run_turn(completed_spec, completed_session, completed_observation)
    assert len(backend.requests) == 1


def test_runtime_uses_cached_qwen_loader_by_default(monkeypatch):
    import models.qwen3_backend

    shared_backend = FakeBackend(valid_response())
    loader_calls = []

    def fake_loader(device_backend="auto"):
        assert device_backend == "auto"
        loader_calls.append(True)
        return shared_backend

    monkeypatch.setattr(models.qwen3_backend, "load_shared_backend", fake_loader)
    first = AgentRuntime()
    second = AgentRuntime()
    assert first._backend is second._backend is shared_backend
    assert len(loader_calls) == 2


def test_action_timestamp_is_timezone_aware():
    backend = FakeBackend(valid_response())
    runtime = AgentRuntime(backend)
    spec, session, observation = make_inputs()
    action = runtime.run_turn(spec, session, observation)
    assert isinstance(action.created_at, datetime)
    assert action.created_at.utcoffset() is not None
