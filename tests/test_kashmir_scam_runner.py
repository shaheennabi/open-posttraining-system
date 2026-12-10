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
