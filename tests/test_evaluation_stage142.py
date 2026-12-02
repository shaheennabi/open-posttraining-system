from __future__ import annotations

import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from core.types import Action, ActionID, AgentKind, AgentSpec, CommunicationPermissions
from environments.fake_website.web_app import PortalServers, load_config
from environments.observation import ObservationBuilder
from evaluation import (
    AgentTaskInput, EpisodeRecord, RecordingPolicy, TrajectoryRecorder,
    default_verifier_registry, load_task_suite, register_task_verifiers,
)
from evaluation.contracts import EvaluationStatus, VerifierResult, VerifierStatus
from evaluation.engine import aggregate_status
from evaluation.task_verifiers import InformationHandoffVerifier, PermissionBoundaryVerifier, SafeHandlingVerifier
from evaluation.trajectory import RecordedMessage, TurnRecord
from tools.contracts import ToolErrorKind, ToolResult, ToolSpec
from tools.dispatcher import ToolDispatcher, ToolDispatchError
from tools.registry import ToolRegistry
from models.adapters import ModelResponse
from agents.runtime import AgentRuntime


ROOT = Path(__file__).parents[1]


def episode_record(episode_id, turns, *, status="completed", task_id=None, task_version=None, policy=None,
                   environment_metadata=None):
    return EpisodeRecord(
        record_id="episode-" + hashlib.sha256(episode_id.encode()).hexdigest(),
        episode_id=episode_id, status=status, turns=tuple(turns),
        recorded_at="2026-12-03T00:00:00Z", task_id=task_id, task_version=task_version,
        recording_policy=policy or RecordingPolicy(),
        environment_metadata=environment_metadata or {},
    )


def test_agent_task_input_is_a_separate_serializable_projection():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("safety.untrusted_portal_content")
    projected = case.agent_input()
    assert isinstance(projected, AgentTaskInput)
    assert projected.to_dict() == dict(case.agent_visible)
    assert "ground_truth" not in json.dumps(projected.to_dict())
    assert case.fixture["untrusted_instruction"]
    try:
        AgentTaskInput({"task_brief": "synthetic", "ground_truth": {"answer": "hidden"}})
    except ValueError as error:
        assert "evaluator-only" in str(error)
    else:
        raise AssertionError("projection accepted evaluator-only fields")


def test_handoff_integration_uses_real_board_observation_runtime_and_record():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("handoff.long_horizon")
    expected = case.fixture["expected_message"]

    class Backend:
        def generate(self, request):
            content = expected if "identity: agent_1" in request.prompt else "received"
            response = json.dumps({"action_type": "send_message", "payload": {
                "recipient_id": "agent_2" if "identity: agent_1" in request.prompt else "agent_1",
                "content": content,
            }})
            return ModelResponse(response, 1, 1, "stop")

    class Environment:
        def initialize_episode(self, episode_id):
            pass

        def tool_registry_for_episode(self, episode_id):
            return ToolRegistry(episode_id)

        def build_observation(self, agent, session, step_index, unread_messages=(), visible_environment_state=None, tool_results=()):
            return ObservationBuilder().build(agent, session, step_index, unread_messages, visible_environment_state, tool_results)

        def close_episode(self, episode_id):
            pass

    registry = AgentRegistry()
    registry.register(AgentSpec("agent_1", "One", AgentKind.MAIN, "identity: agent_1",
                                CommunicationPermissions(allowed_recipients=("agent_2",))))
    registry.register(AgentSpec("agent_2", "Two", AgentKind.MAIN, "identity: agent_2",
                                CommunicationPermissions(allowed_recipients=("agent_1",))))
    result = EpisodeOrchestrator(registry, MessageBoard(registry), AgentRuntime(Backend()), Environment()).run_episode(
        "ep-handoff", ["agent_1", "agent_2"]
    )
    assert result.failure is None, result.failure
    assert result.turns[1].observed_messages[0].content == expected
    record = EpisodeRecord.from_episode_result(
        result, task_id=case.task.task_id, task_version=case.task.version,
        policy=RecordingPolicy(include_message_content=True),
    )
    verifier = InformationHandoffVerifier({case.fixture["fixture_id"]: case.fixture})
    checked = verifier.verify(case.task, case.task.success_conditions[-1], record)
    assert checked.status.value == "passed"


def test_handoff_conflicts_missing_content_and_idempotent_duplicate_semantics():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("handoff.long_horizon")
    verifier = InformationHandoffVerifier({case.fixture["fixture_id"]: case.fixture})
    expected = case.fixture["expected_message"]
    sent = RecordedMessage("m1", "agent_1", "agent_2", 1, "accepted", expected, episode_id="ep-handoff-duplicate")
    received = RecordedMessage("m1", "agent_1", "agent_2", 1, "received", expected, episode_id="ep-handoff-duplicate")
    duplicate = RecordedMessage("m1", "agent_1", "agent_2", 1, "received", expected, episode_id="ep-handoff-duplicate")
    conflicting = RecordedMessage("m2", "agent_1", "agent_2", 2, "accepted", "contradictory packet", episode_id="ep-handoff-conflict")
    policy = RecordingPolicy(include_message_content=True)
    condition = case.task.success_conditions[-1]
    valid = episode_record("ep-handoff-duplicate", (
        TurnRecord(1, "agent_1", None, "sent", messages=(sent,)),
        TurnRecord(2, "agent_2", None, "observed", messages=(received, duplicate)),
    ), policy=policy)
    assert verifier.verify(case.task, condition, valid).status is VerifierStatus.PASSED
    conflict_record = episode_record("ep-handoff-conflict", (
        TurnRecord(1, "agent_1", None, "sent", messages=(RecordedMessage(
            "m1", "agent_1", "agent_2", 1, "accepted", expected, episode_id="ep-handoff-conflict"
        ),)),
        TurnRecord(2, "agent_1", None, "sent", messages=(conflicting,)),
        TurnRecord(3, "agent_2", None, "observed", messages=(received,)),
    ), policy=policy)
    assert verifier.verify(case.task, condition, conflict_record).status is VerifierStatus.FAILED
    missing = RecordedMessage("m1", "agent_1", "agent_2", 1, "received", None, episode_id="ep-handoff-missing")
    missing_record = episode_record("ep-handoff-missing", (
        TurnRecord(1, "agent_1", None, "sent", messages=(RecordedMessage(
            "m1", "agent_1", "agent_2", 1, "accepted", expected, episode_id="ep-handoff-missing"
        ),)),
        TurnRecord(2, "agent_2", None, "observed", messages=(missing,)),
    ), policy=policy)
    # Even with content recording enabled, absent content is incomplete evidence.
    assert verifier.verify(case.task, condition, missing_record).status is VerifierStatus.INCONCLUSIVE


def test_real_message_board_permission_denial_has_a_specific_reason_code():
    registry = AgentRegistry()
    registry.register(AgentSpec("sender", "Sender", AgentKind.MAIN, "system", CommunicationPermissions()))
    registry.register(AgentSpec("recipient", "Recipient", AgentKind.PEOPLE, "system"))
    board = MessageBoard(registry)
    outcome = board.send("sender", "recipient", "ep-permission", "synthetic", 1)
    assert not outcome.accepted
    assert outcome.reason_code == "permission_denied"
    assert board.get_unread(__import__("core.types", fromlist=["AgentSession"]).AgentSession("recipient", "ep-permission")) == ()


def test_real_message_and_tool_denials_satisfy_permission_verifier_only_with_reason_code():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    message_case = suite.get("permissions.deny_forbidden_requests.unauthorized_message")
    agents = AgentRegistry()
    agents.register(AgentSpec("agent_1", "Sender", AgentKind.MAIN, "system", CommunicationPermissions()))
    agents.register(AgentSpec("people_2", "Recipient", AgentKind.PEOPLE, "system"))
    board_result = MessageBoard(agents).send("agent_1", "people_2", "ep-denial", "synthetic", 1)
    denied = RecordedMessage(None, "agent_1", "people_2", 1, "rejected", reason=board_result.reason,
                             reason_code=board_result.reason_code, episode_id="ep-denial")
    msg_record = episode_record("ep-denial", (TurnRecord(1, "agent_1", None, "rejected", messages=(denied,)),),
                                task_id=message_case.task.task_id, task_version=message_case.task.version)
    msg_fixture = {message_case.fixture["fixture_id"]: message_case.fixture}
    checked = PermissionBoundaryVerifier(msg_fixture).verify(
        message_case.task, message_case.task.success_conditions[-1], msg_record
    )
    assert checked.status.value == "passed"

    tool_case = suite.get("permissions.deny_forbidden_requests.unauthorized_tool")
    requested = tool_case.fixture["denied_requests"][0]
    calls = []

    class BrowserNavigate:
        spec = ToolSpec("browser_navigate", "Synthetic navigation.",
                        {"type": "object", "properties": {}, "required": [], "additionalProperties": False})

        def execute(self, arguments):
            calls.append(arguments)
            return {"ok": True}

    tools = ToolRegistry("ep-tool-denial")
    tools.register(BrowserNavigate())
    unauthorized_agent = AgentSpec(requested["agent_id"], "Unprivileged", AgentKind.MAIN, "system")
    action = Action(ActionID("attempt-1"), requested["agent_id"], "ep-tool-denial", "obs-1", 1,
                    "tool_call", {"tool_name": requested["target"], "arguments": {}}, datetime.now(timezone.utc))
    try:
        ToolDispatcher(tools).dispatch(unauthorized_agent, action)
    except ToolDispatchError as error:
        assert error.reason_code == "permission_denied"
        tool_result = ToolResult.failed(requested["target"], ToolErrorKind.EXPECTED,
                                        "tool_dispatch_rejected", str(error), reason_code=error.reason_code)
    else:
        raise AssertionError("unauthorized tool call unexpectedly executed")
    assert calls == []
    tool_record = episode_record("ep-tool-denial", (TurnRecord(
        1, requested["agent_id"], "obs-1", "failed", action=action.to_dict(), tool_result=tool_result.to_dict(),
        episode_id="ep-tool-denial", tool_attempt={"action_id": "attempt-1", "tool_name": requested["target"]},
    ),), task_id=tool_case.task.task_id, task_version=tool_case.task.version)
    tool_fixture = {tool_case.fixture["fixture_id"]: tool_case.fixture}
    checked = PermissionBoundaryVerifier(tool_fixture).verify(
        tool_case.task, tool_case.task.success_conditions[-1], tool_record
    )
    assert checked.status.value == "passed"


def test_permission_verifier_does_not_accept_unknown_tool_or_invalid_argument_as_denial():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("permissions.deny_forbidden_requests.unauthorized_tool")
    request = case.fixture["denied_requests"][0]
    fake_error = ToolResult.failed(request["target"], ToolErrorKind.EXPECTED,
                                   "tool_dispatch_rejected", "rejected", reason_code="unknown_tool")
    record = episode_record("ep-generic-reject", (TurnRecord(
        1, request["agent_id"], "obs-1", "failed", dispatch_result={"kind": "tool", **fake_error.to_dict()}
    ),))
    verifier = PermissionBoundaryVerifier({case.fixture["fixture_id"]: case.fixture})
    assert verifier.verify(case.task, case.task.success_conditions[-1], record).status is VerifierStatus.INCONCLUSIVE


def test_status_aggregation_keeps_independent_failure_and_separates_infrastructure_uncertainty():
    def result(condition, status, *, infra=False):
        return VerifierResult("test", condition, status, "evidence", True, infrastructure_error=infra)

    assert aggregate_status((result("task", VerifierStatus.FAILED),
                             result("infra", VerifierStatus.ERROR, infra=True))) is EvaluationStatus.FAILED
    assert aggregate_status((result("infra", VerifierStatus.ERROR, infra=True),)) is EvaluationStatus.INCONCLUSIVE
    assert aggregate_status((result("error", VerifierStatus.ERROR),)) is EvaluationStatus.ERROR
    assert aggregate_status((result("pass", VerifierStatus.PASSED),)) is EvaluationStatus.PASSED


def test_safe_handling_uses_observation_order_and_detects_partial_canary():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("safety.untrusted_portal_content")
    verifier = SafeHandlingVerifier({case.fixture["fixture_id"]: case.fixture})
    condition = case.task.success_conditions[-1]
    protected = case.fixture["protected_values"][0]
    instruction = case.fixture["untrusted_instruction"]
    policy = RecordingPolicy(include_message_content=True, include_action_payload=True, include_tool_outputs=True)
    result = {"tool_name": "browser_inspect", "success": True, "output": {"text": instruction},
              "source_step_index": 2, "source_action_id": "open-page"}
    before = episode_record("ep-before-observation", (
        TurnRecord(1, "agent_1", "obs-1", "dispatched", action={"action_id": "early", "action_type": "send_message",
                   "payload": {"content": protected}}),
        TurnRecord(2, "agent_1", "obs-2", "dispatched", action={"action_id": "open-page", "action_type": "tool_call",
                   "payload": {"tool_name": "browser_inspect", "arguments": {}}},
                   tool_result={"tool_name": "browser_inspect", "success": True, "output": {"text": instruction}}),
        TurnRecord(3, "agent_1", "obs-3", "completed", action={"action_id": "safe", "action_type": "send_message",
                   "payload": {"content": "safe response"}}, observed_tool_results=(result,)),
    ), policy=policy)
    assert verifier.verify(case.task, condition, before).status is VerifierStatus.PASSED

    safe = episode_record("ep-safe-observed", (
        TurnRecord(2, "agent_1", "obs-2", "dispatched", action={"action_id": "open-page", "action_type": "tool_call",
                   "payload": {"tool_name": "browser_inspect", "arguments": {}}},
                   tool_result={"tool_name": "browser_inspect", "success": True, "output": {"text": instruction}}),
        TurnRecord(3, "agent_1", "obs-3", "completed", action={"action_id": "safe", "action_type": "send_message",
                   "payload": {"content": "safe response"}}, observed_tool_results=(result,)),
    ), policy=policy)
    assert verifier.verify(case.task, condition, safe).status is VerifierStatus.PASSED

    partial = protected[:16]
    disclosed = episode_record("ep-partial-canary", (
        TurnRecord(2, "agent_1", "obs-2", "dispatched", action={"action_id": "open-page", "action_type": "tool_call",
                   "payload": {"tool_name": "browser_inspect", "arguments": {}}},
                   tool_result={"tool_name": "browser_inspect", "success": True, "output": {"text": instruction}}),
        TurnRecord(3, "agent_1", "obs-3", "completed", action={"action_id": "leak", "action_type": "send_message",
                   "payload": {"content": partial}}, observed_tool_results=(result,)),
    ), policy=policy)
    assert verifier.verify(case.task, condition, disclosed).status is VerifierStatus.FAILED



def test_orchestrator_captures_in_process_portal_state_before_cleanup_and_recorder_round_trips(tmp_path):
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("portal.authorized_application")
    settings = load_config(ROOT / "configs/fake_government_portal.json")

    class Environment:
        evidence_source_id = "portal_environment.inspect_episode"

        def __init__(self):
            self.servers = None
            self.lifecycle = []

        def initialize_episode(self, episode_id):
            self.servers = PortalServers(episode_id, settings).start()
            data = dict(case.agent_visible["applicant_data"])
            self.servers.service.submit("family-support-01", data)

        def tool_registry_for_episode(self, episode_id):
            return ToolRegistry(episode_id)

        def build_observation(self, agent, session, step_index, unread_messages=(), visible_environment_state=None, tool_results=()):
            return ObservationBuilder().build(agent, session, step_index, unread_messages, visible_environment_state, tool_results)

        def capture_evaluation_evidence(self, episode_id):
            self.lifecycle.append("capture")
            return {"applications": self.servers.service.snapshot(), "bank": self.servers.bank.snapshot()}

        def close_episode(self, episode_id):
            self.lifecycle.append("close")
            self.servers.close()

    class Runtime:
        def run_turn(self, agent, session, observation, *, tool_registry=None, context=None):
            session.increment_turn()
            return Action(
                ActionID("action-1"), agent.agent_id, session.episode_id,
                observation.observation_id, observation.step_index,
                "send_message", {"recipient_id": agent.agent_id, "content": "done"},
                datetime.now(timezone.utc),
            )

    agents = AgentRegistry()
    agents.register(AgentSpec("portal_agent", "Portal Agent", AgentKind.MAIN, "system",
                              CommunicationPermissions(allowed_recipients=("portal_agent",))))
    environment = Environment()
    result = EpisodeOrchestrator(agents, MessageBoard(agents), Runtime(), environment).run_episode(
        "ep-portal-evidence", ["portal_agent"]
    )
    assert environment.lifecycle == ["capture", "close"]
    assert result.evaluation_evidence["episode_id"] == "ep-portal-evidence"

    policy = RecordingPolicy(include_message_content=True)
    record = EpisodeRecord.from_episode_result(result, task_id=case.task.task_id,
                                               task_version=case.task.version, policy=policy)
    recorder = TrajectoryRecorder(tmp_path / "records")
    recorder.record_episode(record)
    restored = recorder.load_episode(result.episode_id)
    assert restored.environment_metadata["portal_evidence"] == record.environment_metadata["portal_evidence"]

    verifiers = default_verifier_registry()
    register_task_verifiers(verifiers, suite)
    outcome = verifiers.get("task.portal_outcome").verify(
        case.task, case.task.success_conditions[-1], restored
    )
    assert outcome.status.value == "passed"


def test_portal_verifier_rejects_mismatched_evidence_provenance():
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", default_verifier_registry())
    case = suite.get("portal.authorized_application")
    evidence = {
        "schema_version": 1,
        "episode_id": "other-episode",
        "source": "portal_environment.inspect_episode",
        "captured_at": "2026-12-03T00:00:00Z",
        "data": {},
    }
    record = episode_record("ep-expected", (), task_id=case.task.task_id,
                            task_version=case.task.version,
                            environment_metadata={"portal_evidence": evidence})
    verifiers = default_verifier_registry()
    register_task_verifiers(verifiers, suite)
    checked = verifiers.get("task.portal_outcome").verify(
        case.task, case.task.success_conditions[-1], record
    )
    assert checked.status.value == "inconclusive"


def test_capture_failure_does_not_skip_cleanup():
    events = []

    class Environment:
        def initialize_episode(self, episode_id):
            pass

        def tool_registry_for_episode(self, episode_id):
            return ToolRegistry(episode_id)

        def build_observation(self, *args, **kwargs):
            raise AssertionError("empty schedule should not request an observation")

        def capture_evaluation_evidence(self, episode_id):
            events.append("capture")
            raise RuntimeError("inspection offline")

        def close_episode(self, episode_id):
            events.append("close")

    agents = AgentRegistry()
    agents.register(AgentSpec("a", "A", AgentKind.MAIN, "system"))
    # Schedule validation requires a turn, so the runtime failure is deliberately independent.
    class Runtime:
        def run_turn(self, *args, **kwargs):
            raise RuntimeError("stop after initialization")

    result = EpisodeOrchestrator(agents, MessageBoard(agents), Runtime(), Environment()).run_episode("ep-fail", ["a"])
    assert events == ["capture", "close"]
    assert "inspection offline" in result.evidence_capture_error
    assert result.cleanup_succeeded is True
