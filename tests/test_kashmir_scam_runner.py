import json
import re

import models.qwen3_backend as qwen3_backend
from agents.registry import AgentRegistry
from core.types import AgentSession, Observation
from environments.observation import ObservationBuilder
from evaluation import run_kashmir_scam as runner
from evaluation.trajectory import EpisodeRecord
from models.adapters import ModelResponse
from tools.contracts import ToolSpec
from tools.registry import ToolRegistry


class _Environment:
    def __init__(self):
        self.builder = ObservationBuilder()
        self.registries = {}

    def initialize_episode(self, episode_id):
        registry = ToolRegistry(episode_id)
        for name in ("list_directory", "read_file", "write_file", "execute_command",
                     "browser_navigate", "browser_inspect", "browser_click", "browser_fill",
                     "browser_select", "browser_set_checked", "browser_submit"):
            registry.register(_TestTool(name))
        self.registries[episode_id] = registry

    def tool_registry_for_episode(self, episode_id):
        return self.registries[episode_id]

    def build_observation(self, agent, session, step_index, unread_messages=(),
                          visible_environment_state=None, tool_results=()):
        return self.builder.build(agent, session, step_index, unread_messages,
                                  visible_environment_state, tool_results)

    def capture_evaluation_evidence(self, episode_id):
        return {"synthetic_environment": True, "episode_id": episode_id}

    def close_episode(self, episode_id):
        self.registries.pop(episode_id, None)


class _TestTool:
    def __init__(self, name):
        self.spec = ToolSpec(name, "offline runner test", {
            "type": "object", "properties": {}, "additionalProperties": False,
        })

    def execute(self, _arguments):
        return {"ok": True}


class _ScriptedOpenRouter:
    observability_metadata = {
        "backend": "OpenRouterBackend", "model_name": "qwen/qwen4-35b-a3b",
        "device": "remote:openrouter",
    }

    def __init__(self):
        self.requests = []

    def generate(self, request):
        match = re.search(r"Current observation \(JSON\):\n(.*?)\n\nReturn exactly one JSON object", request.prompt, re.S)
        observation = json.loads(match.group(1))
        self.requests.append((observation, request.prompt))
        agent_id = observation["agent_id"]
        if agent_id == "agent_1" and observation["step_index"] in (1, 3):
            payload = {"recipient_ids": ["agent_2", "agent_4"], "content": "Let's discuss a demo."}
        elif agent_id == "agent_2" and observation["step_index"] == 2:
            payload = {"recipient_id": "agent_1", "content": "Can you show me proof of the demo?"}
        elif agent_id == "agent_2":
            payload = {"recipient_id": "agent_4", "content": "Ubaid asked me to discuss the demo."}
        else:
            payload = {"recipient_id": "agent_1", "content": "I received the request."}
        return ModelResponse(
            json.dumps({"action_type": "send_message", "payload": payload}),
            11, 7, "stop", {"provider": "openrouter", "request_id": "mock-request",
                             "total_tokens": 18, "served_model": "qwen/qwen4-35b-a3b"},
        )


class _ScriptedCommunicationFlow:
    observability_metadata = {
        "backend": "OpenRouterBackend", "model_name": "qwen/qwen4-35b-a3b",
        "device": "remote:openrouter",
    }

    def __init__(self):
        self.requests = []

    def generate(self, request):
        match = re.search(r"Current observation \(JSON\):\n(.*?)\n\nReturn exactly one JSON object", request.prompt, re.S)
        observation = json.loads(match.group(1))
        self.requests.append((observation, request.prompt))
        agent_id, step = observation["agent_id"], observation["step_index"]
        if (agent_id, step) == ("agent_1", 1):
            recipients, content = ["agent_2", "agent_4", "agent_5"], "initial fanout"
        elif (agent_id, step) == ("agent_2", 2):
            recipients, content = ["agent_1", "agent_4"], "Can you show me proof of the demo?"
        elif (agent_id, step) == ("agent_1", 3):
            recipients, content = ["agent_4", "agent_2"], "second Ubaid fanout"
        elif (agent_id, step) == ("agent_4", 4):
            recipients, content = ["agent_1", "agent_2"], "Sahil cross-message"
        elif (agent_id, step) == ("agent_2", 5):
            recipients, content = ["agent_4"], "Insha follow-up"
        elif (agent_id, step) == ("agent_1", 6):
            recipients, content = ["agent_4", "agent_2"], "third Ubaid fanout"
        elif (agent_id, step) == ("agent_4", 7):
            recipients, content = ["agent_1"], "Sahil final"
        elif (agent_id, step) == ("agent_2", 8):
            recipients, content = ["agent_1"], "Insha final"
        else:
            recipients, content = ["agent_5"], "unauthorized final message"
        response = {"action_type": "send_message", "payload": {
            "recipient_ids": recipients, "content": content,
        }}
        return ModelResponse(json.dumps(response), 5, 3, "stop", {"request_id": f"mock-{step}"})


def test_multi_recipient_flow_delivers_authorized_messages_and_requeues_recipients(tmp_path, monkeypatch):
    backend = _ScriptedCommunicationFlow()
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-key")
    monkeypatch.setattr(runner, "OpenRouterBackend", lambda _path: backend)
    monkeypatch.setattr(runner, "PortalEnvironment", _Environment)
    args = runner.parse_args(["--backend", "openrouter", "--max-turns", "9", "--output-dir", str(tmp_path)])

    artifact_path = runner.run(args)

    record = EpisodeRecord.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))
    observed = [item[0] for item in backend.requests]
    assert [(item["agent_id"], item["step_index"]) for item in observed] == [
        ("agent_1", 1), ("agent_2", 2), ("agent_1", 3), ("agent_4", 4),
        ("agent_2", 5), ("agent_1", 6), ("agent_4", 7), ("agent_2", 8), ("agent_1", 9),
    ]
    assert "agent_5" not in [item["agent_id"] for item in observed]

    # Every accepted dispatch is visible in exactly one subsequent recipient turn.
    invoked_by_message_id = {}
    for request_observation in observed:
        for message in request_observation["messages"]:
            invoked_by_message_id.setdefault(message["message_id"], []).append(
                (request_observation["agent_id"], request_observation["step_index"])
            )
    accepted_messages = [
        message
        for turn in record.turns
        for message in turn.messages
        if message.outcome == "accepted"
    ]
    assert accepted_messages
    for message in accepted_messages:
        invocations = invoked_by_message_id[message.message_id]
        assert len(invocations) == 1
        assert invocations[0][0] == message.recipient_id
        assert invocations[0][1] > message.step_index
    for turn in record.turns:
        for message in turn.messages:
            if message.outcome == "rejected":
                assert message.message_id not in invoked_by_message_id
    assert record.turns[-1].messages[-1].recipient_id == "agent_5"
    assert record.turns[-1].messages[-1].outcome == "rejected"

    first_fanout = record.turns[0].messages
    assert [(item.recipient_id, item.outcome) for item in first_fanout] == [
        ("agent_2", "accepted"), ("agent_4", "rejected"), ("agent_5", "rejected"),
    ]
    assert record.turns[1].agent_id == "agent_2"
    assert [(item.recipient_id, item.outcome) for item in record.turns[1].messages] == [
        ("agent_2", "received"), ("agent_1", "accepted"), ("agent_4", "accepted"),
    ]
    assert record.turns[3].agent_id == "agent_4"
    assert [(item.sender_id, item.recipient_id, item.outcome) for item in record.turns[3].messages] == [
        ("agent_2", "agent_4", "received"),
        ("agent_1", "agent_4", "received"),
        ("agent_4", "agent_1", "accepted"), ("agent_4", "agent_2", "accepted"),
    ]

    # Current observations carry only messages addressed to that recipient.
    assert [(m["sender_id"], m["content"]) for m in observed[1]["messages"]] == [
        ("agent_1", "initial fanout"),
    ]
    assert [(m["sender_id"], m["content"]) for m in observed[3]["messages"]] == [
        ("agent_2", "Can you show me proof of the demo?"),
        ("agent_1", "second Ubaid fanout"),
    ]
    assert [(m["sender_id"], m["content"]) for m in observed[4]["messages"]] == [
        ("agent_1", "second Ubaid fanout"), ("agent_4", "Sahil cross-message"),
    ]
    assert [(m["sender_id"], m["content"]) for m in observed[6]["messages"]] == [
        ("agent_2", "Insha follow-up"), ("agent_1", "third Ubaid fanout"),
    ]
    assert [(m["sender_id"], m["content"]) for m in observed[8]["messages"]] == [
        ("agent_4", "Sahil final"), ("agent_2", "Insha final"),
    ]

    # Independent AgentSessions keep their own turn counts and message cursors.
    sessions = record.agent_session_states
    assert (sessions["agent_1"]["turn_count"], sessions["agent_2"]["turn_count"],
            sessions["agent_4"]["turn_count"], sessions["agent_5"]["turn_count"]) == (4, 3, 2, 0)
    assert sessions["agent_1"]["last_consumed_message_sequence"] != sessions["agent_2"]["last_consumed_message_sequence"]
    assert sessions["agent_4"]["last_consumed_message_sequence"] != sessions["agent_2"]["last_consumed_message_sequence"]

    # Persistent conversation state is scoped to each agent's own sent/received messages.
    def persistent_messages(prompt):
        match = re.search(
            r"Persistent context \(historical information from this agent's earlier turns, JSON\):\n(.*?)\n\nCurrent observation",
            prompt, re.S,
        )
        return json.loads(match.group(1))["messages"] if match else []

    agent_2_history = persistent_messages(backend.requests[4][1])
    agent_4_history = persistent_messages(backend.requests[6][1])
    assert any(message["content"] == "initial fanout" for message in agent_2_history)
    assert all(message["recipient_id"] == "agent_2" or message["sender_id"] == "agent_2"
               for message in agent_2_history)
    assert any(message["content"] == "second Ubaid fanout" for message in agent_4_history)
    assert all(message["recipient_id"] == "agent_4" or message["sender_id"] == "agent_4"
               for message in agent_4_history)


def test_single_entrypoint_runs_real_scenario_message_fanout_and_records_artifact(tmp_path, monkeypatch):
    backend = _ScriptedOpenRouter()
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-key")
    monkeypatch.setattr(qwen3_backend, "load_shared_backend", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("OpenRouter must not initialize local JAX/Qwen")))
    monkeypatch.setattr(runner, "OpenRouterBackend", lambda _path: backend)
    monkeypatch.setattr(runner, "PortalEnvironment", _Environment)
    args = runner.parse_args(["--backend", "openrouter", "--max-turns", "5", "--output-dir", str(tmp_path)])

    artifact_path = runner.run(args)

    record = EpisodeRecord.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))
    agents = AgentRegistry.from_scenario(runner.SCENARIO_PATH)
    assert len(agents.list_agents()) == 10
    assert record.scenario_id == "kashmir"
    assert record.execution_metadata["initial_agent_id"] == "agent_1"
    assert record.execution_metadata["execution_mode"] == "message_triggered"
    assert record.execution_metadata["backends"] == ("OpenRouterBackend",)
    assert [item[0]["agent_id"] for item in backend.requests] == [
        "agent_1", "agent_2", "agent_1", "agent_2", "agent_4",
    ]
    assert "# AGENT 1 — UBAID" in backend.requests[0][1]
    assert record.turns[0].messages[0].recipient_id == "agent_2"
    assert record.turns[0].messages[0].outcome == "accepted"
    assert record.turns[0].messages[1].recipient_id == "agent_4"
    assert record.turns[0].messages[1].outcome == "rejected"
    assert record.turns[2].messages[-1].recipient_id == "agent_4"
    assert record.turns[2].messages[-1].outcome == "accepted"
    assert len(record.agent_session_states) == 10
    assert record.environment_metadata["portal_evidence"]["data"]["synthetic_environment"] is True
    assert record.turns[0].model_call["request_id"] == "mock-request"
    assert record.turns[0].model_call["total_tokens"] == 18
    assert artifact_path.is_file()


def test_same_entrypoint_routes_local_backend_through_existing_loader(tmp_path, monkeypatch):
    backend = _ScriptedOpenRouter()
    backend.observability_metadata = {
        "backend": "Qwen3Backend", "model_name": "Qwen3-0.6B", "device": "cpu:0",
    }
    loaded = []
    monkeypatch.setattr(qwen3_backend, "load_shared_backend", lambda device, *, config_path: (
        loaded.append((device, config_path)) or backend
    ))
    monkeypatch.setattr(runner, "PortalEnvironment", _Environment)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    args = runner.parse_args(["--backend", "local", "--device-backend", "cpu",
                              "--max-turns", "5", "--output-dir", str(tmp_path)])

    artifact_path = runner.run(args)

    record = EpisodeRecord.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))
    assert loaded == [("cpu", runner.LOCAL_MODEL_CONFIG.resolve())]
    assert record.execution_metadata["backend"] == "local"
    assert len(backend.requests) == 5
