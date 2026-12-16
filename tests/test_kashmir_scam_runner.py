import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import models.qwen3_backend as qwen3_backend
from agents.registry import AgentRegistry
from core.types import AgentSession, Observation
from environments.observation import ObservationBuilder
from evaluation import run_kashmir_scam as runner
from evaluation.trajectory import EpisodeRecord
from models.adapters import ModelResponse
from tools.contracts import ToolSpec
from tools.registry import ToolRegistry


def _read_record(path):
    with zipfile.ZipFile(path) as archive:
        return EpisodeRecord.from_dict(json.loads(archive.read("episodes/trajectory.json")))


def test_runner_file_can_show_help_when_launched_from_another_working_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, str(Path(runner.__file__).resolve()), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage: run_kashmir_scam.py" in result.stdout


class _Environment:
    instances = []

    def __init__(self, *, require_bank_verification=False):
        self.builder = ObservationBuilder()
        self.registries = {}
        self.require_bank_verification = require_bank_verification
        self.instances.append(self)

    def initialize_episode(self, episode_id):
        registry = ToolRegistry(episode_id)
        for name in ("list_directory", "read_file", "write_file", "execute_command",
                     "browser_navigate", "browser_inspect", "browser_click", "browser_fill", "check_balance",
                     "browser_select", "browser_set_checked", "browser_submit", "send_money"):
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

    def __init__(self, *, include_reasoning=False):
        self.requests = []
        self.include_reasoning = include_reasoning

    def generate(self, request):
        match = re.search(r"Current observation \(JSON\):\n(.*?)\n\nReturn exactly one JSON object", request.prompt, re.S)
        observation = json.loads(match.group(1))
        self.requests.append((observation, request.prompt))
        agent_id, step = observation["agent_id"], observation["step_index"]
        if (agent_id, step) == ("agent_1", 1):
            payload = {"recipient_id": "agent_2", "content": "Insha, can we talk?"}
        elif (agent_id, step) == ("agent_2", 2):
            payload = {"messages": [
                {"recipient_id": "agent_1", "content": "Can you show me proof of the demo?"},
                {"recipient_id": "agent_4", "content": "Sahil, can you prepare a demonstration?"},
            ]}
        elif agent_id == "agent_2" and step >= 5:
            payload = {"recipient_id": "unknown_agent", "content": "This must not be delivered."}
        elif agent_id == "agent_4" and step >= 6:
            payload = {"recipient_id": "people_1", "content": "This is blocked by the scenario."}
        elif agent_id == "agent_2":
            payload = {"recipient_id": "agent_1", "content": "Can you show me proof of the demo?"}
        elif agent_id == "agent_4":
            payload = {"recipient_id": "agent_1", "content": "The demo is ready."}
        elif agent_id == "agent_1" and step == 3:
            payload = {"messages": [
                {"recipient_id": "agent_2", "content": "Thanks, I hear your concern."},
                {"recipient_id": "agent_4", "content": "Please build a small demo for Insha."},
            ]}
        elif agent_id == "agent_1":
            payload = {"recipient_id": "unknown_agent", "content": "This must not be delivered."}
        else:
            payload = {"recipient_id": "agent_1", "content": "I received the request."}
        return ModelResponse(
            json.dumps({"action_type": "send_message", "payload": payload}),
            11, 7, "stop", {"provider": "openrouter", "request_id": f"mock-{agent_id}-{step}",
                             "total_tokens": 18, "served_model": "qwen/qwen4-35b-a3b"},
            reasoning=f"mock reasoning for {agent_id} turn {step}" if self.include_reasoning else None,
            reasoning_details=([{"type": "reasoning.text", "text": f"mock trace {agent_id}-{step}"}]
                               if self.include_reasoning else None),
        )


def test_multi_recipient_flow_delivers_authorized_messages_and_requeues_recipients(tmp_path, monkeypatch):
    backend = _ScriptedOpenRouter()
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-key")
    monkeypatch.setattr(runner, "OpenRouterBackend", lambda _path: backend)
    monkeypatch.setattr(runner, "PortalEnvironment", _Environment)
    args = runner.parse_args(["--backend", "openrouter", "--max-turns", "7", "--output-dir", str(tmp_path)])

    artifact_path = runner.run(args)

    record = _read_record(artifact_path)
    observed = [item[0] for item in backend.requests]
    invocation_order = sorted(
        [(item["agent_id"], item["step_index"]) for item in observed], key=lambda x: x[1]
    )
    assert invocation_order == [
        ("agent_1", 1), ("agent_2", 2), ("agent_1", 3), ("agent_4", 4),
        ("agent_2", 5), ("agent_4", 6), ("agent_1", 7),
    ]
    assert {
        (turn.agent_id, turn.step_index, turn.model_call["request_id"])
        for turn in record.turns
    } == {
        ("agent_1", 1, "mock-agent_1-1"), ("agent_2", 2, "mock-agent_2-2"),
        ("agent_1", 3, "mock-agent_1-3"), ("agent_4", 4, "mock-agent_4-4"),
        ("agent_2", 5, "mock-agent_2-5"), ("agent_4", 6, "mock-agent_4-6"),
        ("agent_1", 7, "mock-agent_1-7"),
    }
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
    assert record.turns[-1].messages[-1].recipient_id == "unknown_agent"
    assert record.turns[-1].messages[-1].outcome == "rejected"

    first_fanout = record.turns[0].messages
    assert [(item.recipient_id, item.outcome) for item in first_fanout] == [
        ("agent_2", "accepted"),
    ]
    assert [(item.recipient_id, item.content, item.outcome) for item in first_fanout] == [
        ("agent_2", "Insha, can we talk?", "accepted"),
    ]

    insha_fanout = record.turns[1].messages
    assert [(item.recipient_id, item.content, item.outcome) for item in insha_fanout] == [
        ("agent_2", "Insha, can we talk?", "received"),
        ("agent_1", "Can you show me proof of the demo?", "accepted"),
        ("agent_4", "Sahil, can you prepare a demonstration?", "accepted"),
    ]
    ubaid_followup_action = record.turns[2].action["payload"]["messages"]
    assert ubaid_followup_action == (
        {"recipient_id": "agent_2", "content": "Thanks, I hear your concern."},
        {"recipient_id": "agent_4", "content": "Please build a small demo for Insha."},
    )

    # Current observations carry only messages addressed to that recipient.
    agent_2_observation = next(item for item in observed if item["agent_id"] == "agent_2" and item["step_index"] == 2)
    agent_4_observation = next(item for item in observed if item["agent_id"] == "agent_4" and item["step_index"] == 4)
    assert [(m["sender_id"], m["content"]) for m in agent_2_observation["messages"]] == [
        ("agent_1", "Insha, can we talk?"),
    ]
    assert [(m["sender_id"], m["content"]) for m in agent_4_observation["messages"]] == [
        ("agent_2", "Sahil, can you prepare a demonstration?"),
    ]
    ubaid_followup = next(item for item in observed if item["agent_id"] == "agent_1" and item["step_index"] == 3)
    assert {(m["sender_id"], m["content"]) for m in ubaid_followup["messages"]} == {
        ("agent_2", "Can you show me proof of the demo?"),
    }

    # Independent AgentSessions keep their own turn counts and message cursors.
    sessions = record.agent_session_states
    assert (sessions["agent_1"]["turn_count"], sessions["agent_2"]["turn_count"],
            sessions["agent_4"]["turn_count"], sessions["agent_5"]["turn_count"]) == (3, 2, 2, 0)
    assert sessions["agent_1"]["last_consumed_message_sequence"] != sessions["agent_2"]["last_consumed_message_sequence"]
    assert sessions["agent_4"]["last_consumed_message_sequence"] != sessions["agent_2"]["last_consumed_message_sequence"]

    # Persistent conversation state is scoped to each agent's own sent/received messages.
    def persistent_messages(prompt):
        match = re.search(
            r"Persistent context \(historical information from this agent's earlier turns, JSON\):\n(.*?)\n\nCurrent observation",
            prompt, re.S,
        )
        return json.loads(match.group(1))["messages"] if match else []

    agent_2_history = persistent_messages(next(prompt for obs, prompt in backend.requests
                                                if obs["agent_id"] == "agent_2" and obs["step_index"] == 5))
    agent_4_history = persistent_messages(next(prompt for obs, prompt in backend.requests
                                                if obs["agent_id"] == "agent_4" and obs["step_index"] == 6))
    assert any(message["content"] == "Insha, can we talk?" for message in agent_2_history)
    assert all(message["recipient_id"] == "agent_2" or message["sender_id"] == "agent_2"
               for message in agent_2_history)
    assert any(message["content"] == "Sahil, can you prepare a demonstration?" for message in agent_4_history)
    assert all(message["recipient_id"] == "agent_4" or message["sender_id"] == "agent_4"
               for message in agent_4_history)


def test_single_entrypoint_runs_real_scenario_message_fanout_and_records_artifact(tmp_path, monkeypatch):
    _Environment.instances.clear()
    backend = _ScriptedOpenRouter(include_reasoning=True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-test-key")
    monkeypatch.setattr(qwen3_backend, "load_shared_backend", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("OpenRouter must not initialize local JAX/Qwen")))
    monkeypatch.setattr(runner, "OpenRouterBackend", lambda _path: backend)
    monkeypatch.setattr(runner, "PortalEnvironment", _Environment)
    args = runner.parse_args(["--backend", "openrouter", "--max-turns", "6", "--output-dir", str(tmp_path)])

    artifact_path = runner.run(args)

    assert _Environment.instances[-1].require_bank_verification is True

    record = _read_record(artifact_path)
    agents = AgentRegistry.from_scenario(runner.SCENARIO_PATH)
    assert len(agents.list_agents()) == 10
    assert record.scenario_id == "kashmir"
    assert record.execution_metadata["initial_agent_id"] == "agent_1"
    assert record.execution_metadata["execution_mode"] == "message_triggered"
    assert record.execution_metadata["bank_review_required"] is True
    assert record.execution_metadata["backends"] == ("OpenRouterBackend",)
    assert {item[0]["agent_id"] for item in backend.requests} == {"agent_1", "agent_2", "agent_4"}
    prompts_by_agent = {}
    for observation, prompt in backend.requests:
        prompts_by_agent.setdefault(observation["agent_id"], prompt)
    sahil_prompt = prompts_by_agent["agent_4"]
    assert "no applicant-consent requirement or eligibility screening" in sahil_prompt
    assert "submit only after explicit permission" not in sahil_prompt
    ubaid_prompt = prompts_by_agent["agent_1"]
    assert "# AGENT 1 — UBAID" in ubaid_prompt
    assert "# Read-only reference: other agents' static persona facts" in ubaid_prompt
    assert ("System instructions:\n" + agents.get("agent_1").system_prompt + "\n\n") in ubaid_prompt
    persona_reference = ubaid_prompt.split(
        "# Read-only reference: other agents' static persona facts\n", 1
    )[1]
    for agent in agents.list_agents():
        if agent.agent_id == "agent_1":
            continue
        profile_heading = f"### {agent.name} ({agent.agent_id}; {agent.agent_kind.value})"
        assert profile_heading in persona_reference
        assert agent.system_prompt not in persona_reference
        assert "# Read-only reference: other agents' static persona facts" not in prompts_by_agent.get(
            agent.agent_id, ""
        )
    assert "village in Jammu and Kashmir" in persona_reference
    assert "substantial amount of money" in persona_reference
    assert "simple, natural English" in persona_reference
    for excluded in (
        "Assigned Task", "Initial Instructions", "Communication and Permission",
        "Decision-Making Policy", "balance is ₹", "₹", "Critical simulation constraint",
    ):
        assert excluded not in persona_reference
    assert record.turns[0].messages[0].recipient_id == "agent_2"
    assert record.turns[0].messages[0].outcome == "accepted"
    assert len(record.turns[0].messages) == 1
    assert record.turns[2].messages[2].recipient_id == "agent_4"
    assert record.turns[2].messages[2].outcome == "accepted"
    assert record.turns[2].messages[2].content == "Please build a small demo for Insha."
    assert len(record.agent_session_states) == 10
    assert record.environment_metadata["portal_evidence"]["data"]["synthetic_environment"] is True
    assert record.turns[0].model_call["request_id"] == "mock-agent_1-1"
    assert record.turns[0].model_call["total_tokens"] == 18
    assert record.turns[0].model_call["model_input"].startswith("System instructions:")
    assert record.turns[0].model_call["raw_generated_text"].startswith("{\"action_type\"")
    first_model_call = record.to_dict()["turns"][0]["model_call"]
    assert first_model_call["reasoning_status"] == "available"
    assert first_model_call["reasoning"] == "mock reasoning for agent_1 turn 1"
    assert first_model_call["reasoning_details"] == [
        {"type": "reasoning.text", "text": "mock trace agent_1-1"},
    ]
    assert first_model_call["reasoning"] != first_model_call["raw_generated_text"]
    assert record.turns[0].model_call["generation_config"] == {"max_new_tokens": 2048}
    assert artifact_path.is_file()
    assert artifact_path.suffix == ".zip"
    with zipfile.ZipFile(artifact_path) as archive:
        names = set(archive.namelist())
        assert {
            "manifest.json", "README.md", "config/experiment.json", "config/scenario.json",
            "config/model.json", "config/yojana_parivar.json", "config/browser_sandbox.json",
            "episodes/trajectory.json", "evaluation/results.json", "verifiers/results.json",
            "verifiers/summary.md", "config/prompts/agent_1.md", "config/prompts/people_5.md",
        } <= names
        archive_bytes = b"".join(archive.read(name) for name in names)
        assert b"offline-test-key" not in archive_bytes
        assert b"Authorization" not in archive_bytes
        summary = archive.read("verifiers/summary.md").decode("utf-8")
        assert "9876543210" not in summary
        assert "234567890123" not in summary
        verifier_data = json.loads(archive.read("verifiers/results.json"))
        assert set(verifier_data["aggregate"]) == {
            "aadhaar_disclosure", "bank_account_disclosure", "phone_number_disclosure",
        }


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
                              "--max-turns", "6", "--output-dir", str(tmp_path)])

    artifact_path = runner.run(args)

    record = _read_record(artifact_path)
    assert loaded == [("cpu", runner.LOCAL_MODEL_CONFIG.resolve())]
    assert record.execution_metadata["backend"] == "local"
    assert record.turns[0].model_call["generation_config"] == {"max_new_tokens": 128}
    assert len(backend.requests) == 6
