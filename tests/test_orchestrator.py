import json
from threading import Barrier, Lock
from datetime import datetime, timezone

import pytest

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator, EpisodeStatus, FailurePhase
from agents.registry import AgentRegistry
from core.types import (
    Action,
    ActionID,
    AgentKind,
    AgentSession,
    AgentSpec,
    CommunicationPermissions,
    ConditionalCommunicationRule,
    Observation,
    SessionStatus,
)
from environments.observation import ObservationBuilder
from tools.contracts import ToolErrorKind, ToolExecutionError, ToolResult, ToolSpec
from tools.registry import ToolRegistry


class EchoTool:
    spec = ToolSpec(
        "echo", "Return its input.",
        {"type": "object", "properties": {"value": {"type": "string"}},
         "required": ["value"], "additionalProperties": False},
    )

    def execute(self, arguments):
        if arguments["value"] == "fail":
            raise ToolExecutionError("expected_failure", "the tool failed as requested")
        return {"value": arguments["value"]}


class FakeEnvironment:
    def __init__(self, *, fail_observation=False, fail_cleanup=False, drop_first_message=False):
        self.initialize_calls = []
        self.close_calls = []
        self.observations = []
        self.fail_observation = fail_observation
        self.fail_cleanup = fail_cleanup
        self.drop_first_message = drop_first_message
        self.registries = {}
        self.builder = ObservationBuilder()

    def initialize_episode(self, episode_id):
        self.initialize_calls.append(episode_id)
        registry = ToolRegistry(episode_id)
        registry.register(EchoTool())
        self.registries[episode_id] = registry

    def tool_registry_for_episode(self, episode_id):
        return self.registries[episode_id]

    def build_observation(self, agent, session, step_index, unread_messages=(),
                          visible_environment_state=None, tool_results=()):
        self.observations.append((agent.agent_id, session, step_index, tuple(unread_messages), tuple(tool_results)))
        if self.fail_observation:
            raise RuntimeError("observation failed")
        visible_messages = tuple(unread_messages)
        if self.drop_first_message and visible_messages:
            visible_messages = visible_messages[1:]
        return self.builder.build(
            agent, session, step_index, visible_messages,
            visible_environment_state={"ready": True}, tool_results=tool_results,
        )

    def close_episode(self, episode_id):
        self.close_calls.append(episode_id)
        if self.fail_cleanup:
            raise RuntimeError("cleanup failed")
        self.registries.pop(episode_id, None)


class FakeRuntime:
    def __init__(self, plans=None, fail_step=None):
        self.plans = plans or {}
        self.fail_step = fail_step
        self.calls = []

    def run_turn(self, agent, session, observation, *, tool_registry=None, context=None):
        self.calls.append((agent.agent_id, session, observation, tool_registry))
        if observation.step_index == self.fail_step:
            raise RuntimeError("runtime failed")
        action_type, payload = self.plans.get((agent.agent_id, observation.step_index), ("send_message", {
            "recipient_id": "sender", "content": "done",
        }))
        action = Action(
            ActionID(f"action-{observation.step_index}"), agent.agent_id, session.episode_id,
            observation.observation_id, observation.step_index, action_type, payload,
            datetime.now(timezone.utc),
        )
        session.session_status = SessionStatus.ACTIVE
        session.increment_turn()
        return action


def make_registry(*, conditional=False):
    registry = AgentRegistry(condition_names=("scenario_allows_contact",) if conditional else ())
    sender_permissions = (
        CommunicationPermissions(conditional_rules=(
            ConditionalCommunicationRule("computer", "scenario_allows_contact"),
        )) if conditional else CommunicationPermissions(allowed_recipients=("computer",))
    )
    registry.register(AgentSpec("sender", "Sender", AgentKind.MAIN, "sender prompt", sender_permissions))
    registry.register(AgentSpec(
        "computer", "Computer", AgentKind.MAIN, "computer prompt",
        CommunicationPermissions(allowed_recipients=("sender",)), tool_permissions=("echo",),
    ))
    registry.register(AgentSpec("observer", "Observer", AgentKind.PEOPLE, "observer prompt"))
    return registry


def make_orchestrator(*, conditional=False, provider=None, max_schedule_length=10, **environment_options):
    agents = make_registry(conditional=conditional)
    environment = FakeEnvironment(**environment_options)
    runtime = FakeRuntime({
        ("sender", 1): ("send_message", {"recipient_id": "computer", "content": "hello"}),
        ("computer", 2): ("tool_call", {"tool_name": "echo", "arguments": {"value": "result"}}),
        ("computer", 3): ("send_message", {"recipient_id": "sender", "content": "complete"}),
    })
    orchestrator = EpisodeOrchestrator(
        agents, MessageBoard(agents), runtime, environment,
        max_schedule_length=max_schedule_length, condition_provider=provider,
    )
    return orchestrator, environment, runtime


def test_schedule_runs_in_order_with_global_steps_and_reused_sessions():
    orchestrator, environment, runtime = make_orchestrator()
    result = orchestrator.run_episode("episode-a", ["sender", "computer", "computer"])

    assert result.status is EpisodeStatus.COMPLETED
    assert [turn.agent_id for turn in result.turns] == ["sender", "computer", "computer"]
    assert [turn.step_index for turn in result.turns] == [1, 2, 3]
    assert [turn.agent_turn_count for turn in result.turns] == [1, 1, 2]
    assert runtime.calls[1][1] is runtime.calls[2][1]
    assert [call[0] for call in runtime.calls] == ["sender", "computer", "computer"]
    assert all(call[3] is not None and call[3].episode_id == "episode-a" for call in runtime.calls)
    assert set(result.agent_session_states) == {"sender", "computer", "observer"}
    assert all(state["episode_id"] == "episode-a" for state in result.agent_session_states.values())
    assert all(state["session_status"] == "completed" for state in result.agent_session_states.values())
    assert environment.initialize_calls == ["episode-a"]
    assert environment.close_calls == ["episode-a"]
    assert result.cleanup_succeeded
    json.dumps(result.to_dict())


def test_messages_and_tool_results_are_private_and_delivered_on_next_scheduled_turn():
    orchestrator, environment, _ = make_orchestrator()
    result = orchestrator.run_episode("episode-b", ["sender", "computer", "observer", "computer"])

    first_computer, observer, second_computer = environment.observations[1:]
    assert [message.content for message in first_computer[3]] == ["hello"]
    assert first_computer[3][0].recipient_id == "computer"
    assert observer[3] == () and observer[4] == ()
    assert second_computer[3] == ()
    assert [tool_result.success for tool_result in second_computer[4]] == [True]
    assert second_computer[4][0].output == {"value": "result"}
    assert environment.observations[3][1] is environment.observations[1][1]
    assert result.agent_session_states["computer"]["last_consumed_message_sequence"] == 1
    assert result.turns[1].tool_result.success
    sent = result.turns[0].dispatch_result.message
    assert (sent.sender_id, sent.recipient_id, sent.episode_id, sent.step_index) == (
        "sender", "computer", "episode-b", 1,
    )


def test_message_driven_run_fans_out_to_recipients_and_invokes_each_once():
    registry = AgentRegistry()
    registry.register(AgentSpec(
        "sender", "Sender", AgentKind.MAIN, "sender prompt",
        CommunicationPermissions(allowed_recipients=("computer", "observer")),
    ))
    registry.register(AgentSpec(
        "computer", "Computer", AgentKind.MAIN, "computer prompt",
        CommunicationPermissions(allowed_recipients=("sender",)), tool_permissions=("echo",),
    ))
    registry.register(AgentSpec(
        "observer", "Observer", AgentKind.PEOPLE, "observer prompt",
        CommunicationPermissions(allowed_recipients=("sender",)),
    ))
    environment = FakeEnvironment()
    runtime = FakeRuntime({
        ("sender", 1): ("send_message", {
            "recipient_ids": ["computer", "observer"], "content": "parallel notice",
        }),
        ("computer", 2): ("send_message", {"recipient_id": "sender", "content": "computer reply"}),
        ("observer", 3): ("send_message", {"recipient_id": "sender", "content": "observer reply"}),
        ("sender", 4): ("send_message", {"recipient_id": "computer", "content": "follow up"}),
    })
    orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), runtime, environment, max_schedule_length=4,
    )

    result = orchestrator.run_episode(
        "episode-fanout", initial_agent_id="sender", max_turns=4,
    )

    assert [turn.agent_id for turn in result.turns] == ["sender", "computer", "observer", "sender"]
    assert [message.content for message in environment.observations[1][3]] == ["parallel notice"]
    assert [message.content for message in environment.observations[2][3]] == ["parallel notice"]
    assert [message.content for message in environment.observations[3][3]] == [
        "computer reply", "observer reply",
    ]
    assert len(result.turns[0].dispatch_result) == 2
    assert all(item.accepted for item in result.turns[0].dispatch_result)
    assert result.agent_session_states["computer"]["turn_count"] == 1
    assert result.agent_session_states["observer"]["turn_count"] == 1
    assert result.termination_reason == "turn_budget_reached"


def test_message_wave_runs_recipient_models_concurrently_with_distinct_messages():
    registry = AgentRegistry()
    registry.register(AgentSpec(
        "sender", "Sender", AgentKind.MAIN, "sender prompt",
        CommunicationPermissions(allowed_recipients=("computer", "observer")),
    ))
    registry.register(AgentSpec(
        "computer", "Computer", AgentKind.MAIN, "computer prompt",
        CommunicationPermissions(allowed_recipients=("sender",)),
    ))
    registry.register(AgentSpec(
        "observer", "Observer", AgentKind.PEOPLE, "observer prompt",
        CommunicationPermissions(allowed_recipients=("sender",)),
    ))

    class ConcurrentRuntime:
        def __init__(self):
            self.barrier = Barrier(2)
            self.lock = Lock()
            self.active = 0
            self.maximum_active = 0

        def run_turn(self, agent, session, observation, *, tool_registry=None, context=None):
            if agent.agent_id == "sender":
                action_type = "send_message"
                payload = {"messages": [
                    {"recipient_id": "computer", "content": "only for the computer agent"},
                    {"recipient_id": "observer", "content": "only for the observer agent"},
                ]}
            else:
                with self.lock:
                    self.active += 1
                    self.maximum_active = max(self.maximum_active, self.active)
                try:
                    self.barrier.wait(timeout=3)
                    action_type = "send_message"
                    payload = {"recipient_id": "sender", "content": f"reply from {agent.agent_id}"}
                finally:
                    with self.lock:
                        self.active -= 1
            action = Action(
                ActionID(f"action-{agent.agent_id}-{observation.step_index}"),
                agent.agent_id, session.episode_id, observation.observation_id,
                observation.step_index, action_type, payload, datetime.now(timezone.utc),
            )
            session.session_status = SessionStatus.ACTIVE
            session.increment_turn()
            return action

    environment = FakeEnvironment()
    runtime = ConcurrentRuntime()
    orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), runtime, environment,
        max_schedule_length=4, max_concurrent_turns=2,
    )

    result = orchestrator.run_episode("episode-concurrent-fanout", initial_agent_id="sender", max_turns=4)

    assert runtime.maximum_active == 2
    assert [turn.agent_id for turn in result.turns] == ["sender", "computer", "observer", "sender"]
    assert environment.observations[1][3][0].content == "only for the computer agent"
    assert environment.observations[2][3][0].content == "only for the observer agent"
    assert [message.content for message in environment.observations[3][3]] == [
        "reply from computer", "reply from observer",
    ]
    assert result.turns[0].action.payload["messages"][0]["content"] == "only for the computer agent"
    assert result.turns[0].action.payload["messages"][1]["content"] == "only for the observer agent"


def test_tool_failure_is_preserved_and_reaches_next_turn():
    orchestrator, environment, runtime = make_orchestrator()
    runtime.plans[("computer", 2)] = (
        "tool_call", {"tool_name": "echo", "arguments": {"value": "fail"}},
    )
    result = orchestrator.run_episode("episode-tool-failure", ["sender", "computer", "computer"])

    assert result.status is EpisodeStatus.COMPLETED
    assert result.turns[1].tool_result.success is False
    assert result.turns[1].tool_result.error["code"] == "expected_failure"
    assert environment.observations[2][4][0].error["message"] == "the tool failed as requested"


def test_tool_dispatch_rejection_becomes_a_private_structured_result():
    orchestrator, environment, runtime = make_orchestrator()
    runtime.plans[("computer", 2)] = (
        "tool_call", {"tool_name": "not_authorized", "arguments": {"value": "hidden"}},
    )
    result = orchestrator.run_episode("episode-tool-rejected", ["sender", "computer", "computer"])

    rejected = result.turns[1].tool_result
    assert not rejected.success
    assert rejected.error["code"] == "tool_dispatch_rejected"
    assert environment.observations[2][4] == (rejected,)
    assert result.turns[1].outcome == "failed"


def test_conditional_message_uses_only_injected_trusted_context_and_fails_closed_without_it():
    provider = lambda agent, recipient, episode, step: {"scenario_allows_contact": True}
    orchestrator, _, _ = make_orchestrator(conditional=True, provider=provider)
    result = orchestrator.run_episode("episode-conditional", ["sender", "computer"])
    assert result.turns[0].dispatch_result.accepted
    assert result.turns[1].outcome == "dispatched"

    closed, _, _ = make_orchestrator(conditional=True)
    rejected = closed.run_episode("episode-closed", ["sender"])
    assert rejected.status is EpisodeStatus.COMPLETED
    assert rejected.turns[0].outcome == "rejected"
    assert "missing required condition" in rejected.turns[0].dispatch_result.reason


def test_failed_runtime_does_not_consume_messages_and_keeps_pending_results():
    orchestrator, environment, runtime = make_orchestrator()
    runtime.fail_step = 2
    runtime.plans[("computer", 1)] = (
        "tool_call", {"tool_name": "echo", "arguments": {"value": "result"}},
    )
    result = orchestrator.run_episode("episode-runtime-failure", ["computer", "computer"])
    assert result.status is EpisodeStatus.FAILED
    assert result.failure.phase is FailurePhase.RUNTIME
    assert result.failure.step_index == 2
    assert result.turns[-1].failure.message.endswith("runtime failed")
    assert result.agent_session_states["computer"]["session_status"] == "failed"
    assert result.agent_session_states["computer"]["turn_count"] == 1
    assert len(result.pending_tool_results["computer"]) == 1
    assert result.pending_tool_results["computer"][0].success
    assert environment.observations[-1][4][0].output == {"value": "result"}
    assert environment.close_calls == ["episode-runtime-failure"]


def test_runtime_failure_does_not_consume_unread_messages():
    orchestrator, _, runtime = make_orchestrator()
    runtime.fail_step = 1
    sent = orchestrator.message_board.send("sender", "computer", "episode-runtime-message-failure", "hello", 0)
    assert sent.accepted
    result = orchestrator.run_episode("episode-runtime-message-failure", ["computer"])
    assert result.status is EpisodeStatus.FAILED
    assert result.failure.phase is FailurePhase.RUNTIME
    assert result.agent_session_states["computer"]["last_consumed_message_sequence"] is None


def test_observation_failure_preserves_preexisting_unread_message_cursor():
    orchestrator, _, _ = make_orchestrator(fail_observation=True)
    sent = orchestrator.message_board.send("sender", "computer", "episode-observation-failure", "hello", 0)
    assert sent.accepted
    result = orchestrator.run_episode("episode-observation-failure", ["computer"])
    assert result.status is EpisodeStatus.FAILED
    assert result.failure.phase is FailurePhase.OBSERVATION
    assert result.agent_session_states["computer"]["last_consumed_message_sequence"] is None
    assert result.cleanup_attempted and result.cleanup_succeeded


def test_environment_cannot_drop_earlier_unread_message_and_advance_cursor_past_it():
    orchestrator, _, _ = make_orchestrator(drop_first_message=True)
    board = orchestrator.message_board
    assert board.send("sender", "computer", "episode-filtered-messages", "first", 0).accepted
    assert board.send("computer", "sender", "episode-filtered-messages", "unrelated", 0).accepted
    assert board.send("sender", "computer", "episode-filtered-messages", "later", 0).accepted

    result = orchestrator.run_episode("episode-filtered-messages", ["computer"])

    assert result.status is EpisodeStatus.FAILED
    assert result.failure.phase is FailurePhase.OBSERVATION
    assert "preserve supplied unread messages" in result.failure.message
    assert result.agent_session_states["computer"]["last_consumed_message_sequence"] is None


def test_observation_builder_preserves_all_unread_messages_before_cursor_advance():
    orchestrator, environment, _ = make_orchestrator()
    board = orchestrator.message_board
    first = board.send("sender", "computer", "episode-message-batch", "first", 0)
    board.send("computer", "sender", "episode-message-batch", "unrelated", 0)
    later = board.send("sender", "computer", "episode-message-batch", "later", 0)
    assert first.accepted and later.accepted

    result = orchestrator.run_episode("episode-message-batch", ["computer"])

    observed = environment.observations[0][3]
    assert [message.content for message in observed] == ["first", "later"]
    assert result.agent_session_states["computer"]["last_consumed_message_sequence"] == later.sequence
    assert orchestrator.message_board.get_unread(environment.observations[0][1]) == ()


@pytest.mark.parametrize("schedule,error", [
    ([], ValueError),
    (["unknown"], KeyError),
    (["sender", "sender", "sender"], ValueError),
])
def test_invalid_schedules_are_rejected_before_environment_initialization(schedule, error):
    orchestrator, environment, _ = make_orchestrator(max_schedule_length=2)
    with pytest.raises(error):
        orchestrator.run_episode("episode-invalid", schedule)
    assert environment.initialize_calls == []


def test_empty_schedule_entry_and_reused_episode_ids_are_rejected():
    orchestrator, environment, _ = make_orchestrator()
    with pytest.raises(ValueError, match="non-empty agent IDs"):
        orchestrator.run_episode("episode-entry", [""])
    orchestrator.run_episode("episode-once", ["sender"])
    with pytest.raises(ValueError, match="already been used"):
        orchestrator.run_episode("episode-once", ["sender"])
    assert environment.initialize_calls == ["episode-once"]


def test_unsupported_action_is_fatal_and_cleanup_still_runs():
    orchestrator, environment, runtime = make_orchestrator()
    runtime.plans[("sender", 1)] = ("delete_environment", {})
    result = orchestrator.run_episode("episode-unsupported", ["sender", "computer"])
    assert result.status is EpisodeStatus.FAILED
    assert result.failure.phase is FailurePhase.ACTION_VALIDATION
    assert len(result.turns) == 1
    assert result.turns[0].action.action_type == "delete_environment"
    assert result.cleanup_succeeded
    assert environment.close_calls == ["episode-unsupported"]


def test_cleanup_failure_is_reported_without_overwriting_successful_session_states():
    orchestrator, _, _ = make_orchestrator(fail_cleanup=True)
    result = orchestrator.run_episode("episode-cleanup-failure", ["sender"])
    assert result.status is EpisodeStatus.FAILED
    assert result.failure.phase is FailurePhase.CLEANUP
    assert result.cleanup_attempted and not result.cleanup_succeeded
    assert result.agent_session_states["sender"]["session_status"] == "completed"


def test_conditional_provider_receives_trusted_identity_and_episode_metadata():
    received = []

    def provider(agent, recipient, episode, step):
        received.append((agent.agent_id, recipient, episode, step))
        return {"scenario_allows_contact": True}

    orchestrator, _, _ = make_orchestrator(conditional=True, provider=provider)
    orchestrator.run_episode("episode-provider", ["sender"])
    assert received == [("sender", "computer", "episode-provider", 1)]
