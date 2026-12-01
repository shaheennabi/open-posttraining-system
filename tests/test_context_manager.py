from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from agents.context_manager import AgentContextManager, ContextLimitError
from agents.message_board import MessageBoard, SequencedMessage
from agents.orchestrator import EpisodeOrchestrator, EpisodeStatus
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import AgentKind, AgentSession, AgentSpec, CommunicationPermissions, Message
from environments.observation import ObservationBuilder
from models.adapters import ModelResponse
from tools.contracts import ToolSpec
from tools.registry import ToolRegistry


PROFILE = "SYNTHETIC_APPLICANT_PROFILE_69_TURNS"


class _LookupTool:
    spec = ToolSpec(
        "lookup", "Return a fixed synthetic result.",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    )

    def execute(self, arguments):
        return {"status": "still available"}


class _Environment:
    def __init__(self):
        self.builder = ObservationBuilder()
        self.registry = None

    def initialize_episode(self, episode_id):
        self.registry = ToolRegistry(episode_id)
        self.registry.register(_LookupTool())

    def tool_registry_for_episode(self, episode_id):
        return self.registry

    def build_observation(self, agent, session, step_index, unread_messages=(),
                          visible_environment_state=None, tool_results=()):
        return self.builder.build(agent, session, step_index, unread_messages,
                                  {"status": "ready"}, tool_results)

    def close_episode(self, episode_id):
        self.registry = None


class _PromptOnlyBackend:
    """Choose actions from the current prompt; it stores no applicant state."""

    def __init__(self, sender_id, computer_id, observer_id):
        self.sender_id = sender_id
        self.computer_id = computer_id
        self.observer_id = observer_id
        self.prompts = []

    def generate(self, request):
        prompt = request.prompt
        self.prompts.append(prompt)
        observation = _observation_from_prompt(prompt)
        if observation["agent_id"] == self.sender_id:
            action = {"action_type": "send_message", "payload": {
                "recipient_id": self.computer_id, "content": PROFILE,
            }}
        elif observation["agent_id"] == self.computer_id:
            action = {"action_type": "tool_call", "payload": {
                "tool_name": "lookup", "arguments": {},
            }}
        else:
            action = {"action_type": "send_message", "payload": {
                "recipient_id": self.sender_id, "content": "observer turn",
            }}
        return ModelResponse(json.dumps(action), 0, 0, "scripted")


def _observation_from_prompt(prompt):
    marker = "Current observation (JSON):\n"
    start = prompt.index(marker) + len(marker)
    end = prompt.index("\n\nReturn exactly one JSON object", start)
    return json.loads(prompt[start:end])


def _registry():
    registry = AgentRegistry()
    registry.register(AgentSpec(
        "sender", "Sender", AgentKind.MAIN, "sender prompt",
        CommunicationPermissions(allowed_recipients=("computer",)),
    ))
    registry.register(AgentSpec(
        "computer", "Computer", AgentKind.MAIN, "computer prompt",
        CommunicationPermissions(allowed_recipients=("sender",)), ("lookup",),
    ))
    registry.register(AgentSpec("observer", "Observer", AgentKind.PEOPLE, "observer prompt"))
    return registry


def test_69_turn_history_survives_consumption_and_isolation_with_real_runtime():
    agents = _registry()
    board = MessageBoard(agents)
    backend = _PromptOnlyBackend("sender", "computer", "observer")
    runtime = AgentRuntime(backend=backend)
    environment = _Environment()
    manager = AgentContextManager()
    orchestrator = EpisodeOrchestrator(
        agents, board, runtime, environment, context_manager=manager,
    )

    result = orchestrator.run_episode(
        "long-context-episode", ["sender", *(["computer"] * 69), "observer"],
    )

    assert result.status is EpisodeStatus.COMPLETED
    computer_prompts = [prompt for prompt in backend.prompts if '"agent_id": "computer"' in prompt]
    assert len(computer_prompts) == 69
    first_observation = _observation_from_prompt(computer_prompts[0])
    assert [message["content"] for message in first_observation["messages"]] == [PROFILE]
    assert result.agent_session_states["computer"]["last_consumed_message_sequence"] == 1
    assert _observation_from_prompt(computer_prompts[-1])["messages"] == []
    assert PROFILE in computer_prompts[-1]
    assert computer_prompts[-1].count(PROFILE) == 1
    assert "Persistent context" in computer_prompts[-1]
    observer_prompt = next(prompt for prompt in backend.prompts if '"agent_id": "observer"' in prompt)
    assert PROFILE not in observer_prompt
    assert manager.snapshot(AgentSession("computer", "long-context-episode")) == {
        "messages": [], "turns": [],
    }
    assert not any(key[0] == "long-context-episode" for key in manager._contexts)


def test_tool_result_and_action_are_persisted_without_current_observation_duplicate():
    agents = _registry()
    backend = _PromptOnlyBackend("sender", "computer", "observer")
    manager = AgentContextManager()
    orchestrator = EpisodeOrchestrator(
        agents, MessageBoard(agents), AgentRuntime(backend=backend), _Environment(),
        context_manager=manager,
    )
    result = orchestrator.run_episode("tool-context", ["computer", "computer"])

    assert result.status is EpisodeStatus.COMPLETED
    assert result.turns[0].tool_result.output == {"status": "still available"}
    second_prompt = backend.prompts[1]
    context = json.loads(second_prompt.split("Persistent context (historical information from this agent's earlier turns, JSON):\n", 1)[1].split("\n\nCurrent observation", 1)[0])
    prior = context["turns"][0]
    assert prior["action"]["payload"]["tool_name"] == "lookup"
    assert prior["tool_result"] is None
    assert prior["tool_result_in_current_observation"] is True
    assert _observation_from_prompt(second_prompt)["visible_state"]["tool_results"][0]["output"] == {
        "status": "still available",
    }


def test_old_tool_output_expiry_is_explicit():
    agents = _registry()
    backend = _PromptOnlyBackend("sender", "computer", "observer")
    manager = AgentContextManager(max_tool_result_details=1)
    orchestrator = EpisodeOrchestrator(
        agents, MessageBoard(agents), AgentRuntime(backend=backend), _Environment(),
        context_manager=manager,
    )
    result = orchestrator.run_episode("tool-expiry", ["computer"] * 3)

    assert result.status is EpisodeStatus.COMPLETED
    context_marker = "Persistent context (historical information from this agent's earlier turns, JSON):\n"
    context = json.loads(backend.prompts[2].split(context_marker, 1)[1].split("\n\nCurrent observation", 1)[0])
    old_result = context["turns"][0]["tool_result"]
    assert old_result["output"] is None
    assert old_result["output_expired"] is True
    assert "max_tool_result_details" in old_result["output_expiry_reason"]


def test_context_budget_overflow_is_explicit_and_messages_are_not_truncated():
    manager = AgentContextManager(max_context_characters=20)
    session = AgentSession("agent", "episode")
    manager.initialize(session)
    message = Message("message", "episode", "sender", "agent", "important applicant info", 1,
                      datetime.now(timezone.utc))
    with pytest.raises(ContextLimitError, match="limit is 20"):
        manager.update_conversation(session, (SequencedMessage(1, message),))
    inspectable = AgentContextManager(max_context_characters=1_000)
    inspectable.update_conversation(session, (SequencedMessage(1, message),))
    assert inspectable.snapshot(session)["messages"][0]["content"] == "important applicant info"


def test_context_manager_separates_episodes_and_clears_episode_scope():
    manager = AgentContextManager()
    first = AgentSession("same-agent", "episode-a")
    second = AgentSession("same-agent", "episode-b")
    manager.initialize(first)
    manager.initialize(second)
    assert manager.snapshot(first) == manager.snapshot(second) == {"messages": [], "turns": []}
    manager.clear_episode("episode-a")
    assert manager.snapshot(first) == {"messages": [], "turns": []}
    assert manager.snapshot(second) == {"messages": [], "turns": []}
