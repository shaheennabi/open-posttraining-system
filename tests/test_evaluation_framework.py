from dataclasses import replace
from datetime import datetime, timezone
import json

import pytest

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator, EpisodeResult, EpisodeStatus, FailureInfo, FailurePhase, TurnResult
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import (
    Action,
    AgentKind,
    AgentSession,
    AgentSpec,
    CommunicationPermissions,
    Message,
    Observation,
)
from evaluation.contracts import (
    EvaluationStatus,
    SuccessCondition,
    TaskSpec,
    VerifierResult,
    VerifierStatus,
)
from evaluation.engine import EvaluationEngine
from evaluation.failures import FailureCategory, classify_failures
from evaluation.metrics import Metric, MetricAvailability, aggregate_metrics, compute_episode_metrics
from evaluation.recorder import TrajectoryRecorder, TrajectorySerializationError
from evaluation.trajectory import EpisodeRecord, RecordingPolicy
from evaluation.verifiers import (
    VerifierInfrastructureError,
    VerifierRegistry,
    default_verifier_registry,
)
from models.adapters import ModelCallRecord, ModelResponse
from tools.contracts import ToolErrorKind, ToolResult
from tools.registry import ToolRegistry


STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_action(action_type="tool_call", payload=None, *, step=1, agent="agent_1", episode="episode_1"):
    if payload is None:
        payload = {"tool_name": "browser_navigate", "arguments": {"url": "http://local.test"}}
    return Action(
        f"action-{step}", agent, episode, f"observation-{step}", step,
        action_type, payload, STAMP,
    )


def make_episode_result(*, status=EpisodeStatus.COMPLETED, turns=None, failure=None):
    if turns is None:
        action = make_action()
        tool = ToolResult("browser_navigate", True, {"url": "http://local.test", "secret": "synthetic"})
        message = Message("message-1", "episode_1", "agent_2", "agent_1", "synthetic message body", 1, STAMP)
        turns = (
            TurnResult(
                "episode_1", 1, "agent_1", 1, "observation-1", action, tool, tool, "dispatched",
                model_call=ModelCallRecord(
                    "succeeded", backend="test-backend", model_name="test-model", device="cpu:0",
                    latency_seconds=0.25, input_tokens=12, output_tokens=7, finish_reason="stop",
                    parse_status="passed", action_type="tool_call", validation_status="passed",
                    raw_generated_text='{"action_type":"tool_call"}',
                ),
                observed_messages=(message,),
            ),
        )
    return EpisodeResult(
        episode_id="episode_1",
        status=status,
        turns=tuple(turns),
        agent_session_states={"agent_1": {"session_status": "completed", "turn_count": 1}},
        pending_tool_results={"agent_1": ()},
        failure=failure,
        cleanup_attempted=True,
        cleanup_succeeded=True,
        started_at=STAMP,
        ended_at=STAMP.replace(second=2),
    )


def make_record(*, status=EpisodeStatus.COMPLETED, policy=None, task_id=None, turns=None, failure=None):
    return EpisodeRecord.from_episode_result(
        make_episode_result(status=status, turns=turns, failure=failure),
        policy=policy,
        task_id=task_id,
        task_version="1" if task_id else None,
        scenario_id="scenario-1",
    )


def make_task(*conditions):
    return TaskSpec("task-1", "1", "A generic evaluation task.", tuple(conditions), "scenario-1")


def test_task_spec_validates_conditions_and_round_trips_immutable_settings():
    condition = SuccessCondition(
        "use-navigation", "tool.successful_use", "Navigate successfully.",
        settings={"tool_name": "browser_navigate", "options": {"strict": True}},
    )
    task = make_task(condition)
    restored = TaskSpec.from_dict(task.to_dict())
    assert restored == task
    with pytest.raises(TypeError):
        condition.settings["tool_name"] = "other"
    with pytest.raises(ValueError, match="at least one"):
        TaskSpec("x", "1", "empty", ())
    with pytest.raises(ValueError, match="invalid task specification"):
        TaskSpec.from_dict({"task_id": "missing-fields"})
    with pytest.raises(ValueError, match="unique"):
        make_task(condition, condition)
    with pytest.raises(ValueError, match="JSON-compatible"):
        SuccessCondition("x", "v", "desc", settings={"bad": object()})


def test_recording_policy_redacts_content_and_round_trips_versioned_episode_record():
    default_record = make_record()
    data = default_record.to_dict()
    assert data["schema_version"] == 1
    assert "prompt" not in json.dumps(data).lower()
    assert "raw_generated_text" not in data["turns"][0]["model_call"]
    assert "payload" not in data["turns"][0]["action"]
    assert data["turns"][0]["messages"][0]["content"] is None
    assert data["turns"][0]["tool_result"]["output"] is None
    assert EpisodeRecord.from_dict(data) == default_record

    opted_in = make_record(policy=RecordingPolicy(
        include_raw_model_output=True,
        include_message_content=True,
        include_action_payload=True,
        include_tool_outputs=True,
    ))
    opt_data = opted_in.to_dict()
    assert opt_data["turns"][0]["model_call"]["raw_generated_text"]
    assert opt_data["turns"][0]["messages"][0]["content"] == "synthetic message body"
    assert opt_data["turns"][0]["action"]["payload"]["tool_name"] == "browser_navigate"
    assert opt_data["turns"][0]["tool_result"]["output"]["secret"] == "synthetic"


def test_failed_episode_is_marked_partial_and_keeps_failure_and_cleanup():
    failure = FailureInfo(FailurePhase.RUNTIME, "RuntimeError: failed", 2, "agent_1", "RuntimeError")
    record = make_record(status=EpisodeStatus.FAILED, failure=failure, turns=())
    assert record.partial is True
    assert record.failure["error_type"] == "RuntimeError"
    assert record.cleanup["succeeded"] is True


class FixedVerifier:
    verifier_id = "test.fixed"

    def __init__(self, status):
        self.status = status

    def verify(self, task, condition, episode):
        return VerifierResult(
            self.verifier_id, condition.condition_id, self.status, "controlled result.",
            condition.required,
        )


class RaisingVerifier:
    verifier_id = "test.raise"

    def __init__(self, infrastructure=False):
        self.infrastructure = infrastructure

    def verify(self, task, condition, episode):
        if self.infrastructure:
            raise VerifierInfrastructureError("portal evidence source unavailable")
        raise RuntimeError("verifier defect")


@pytest.mark.parametrize(
    "required_status,expected",
    [
        (VerifierStatus.PASSED, EvaluationStatus.PASSED),
        (VerifierStatus.FAILED, EvaluationStatus.FAILED),
        (VerifierStatus.INCONCLUSIVE, EvaluationStatus.INCONCLUSIVE),
    ],
)
def test_engine_aggregates_required_verifier_status(required_status, expected):
    registry = VerifierRegistry()
    registry.register(FixedVerifier(required_status))
    task = make_task(SuccessCondition("required", "test.fixed", "Required condition."))
    result = EvaluationEngine(registry).evaluate(task, make_record(), evaluated_at=STAMP)
    assert result.status is expected
    assert result.evaluated_at.endswith("Z")
    assert result.evaluation_id == EvaluationEngine(registry).evaluate(task, make_record(), evaluated_at=STAMP).evaluation_id
    from evaluation.contracts import EvaluationResult
    assert EvaluationResult.from_dict(result.to_dict()) == result


def test_optional_verifier_failure_does_not_override_required_success():
    registry = VerifierRegistry()
    registry.register(FixedVerifier(VerifierStatus.PASSED))

    class OptionalFailure:
        verifier_id = "test.optional"

        def verify(self, task, condition, episode):
            return VerifierResult(
                self.verifier_id, condition.condition_id, VerifierStatus.FAILED,
                "optional check failed", condition.required,
            )

    registry.register(OptionalFailure())
    task = make_task(
        SuccessCondition("required", "test.fixed", "Must pass."),
        SuccessCondition("optional", "test.optional", "May fail.", required=False),
    )
    result = EvaluationEngine(registry).evaluate(task, make_record())
    assert result.status is EvaluationStatus.PASSED
    assert result.verifier_results[1].status is VerifierStatus.FAILED


@pytest.mark.parametrize(
    "infrastructure,expected",
    [(False, EvaluationStatus.ERROR), (True, EvaluationStatus.INCONCLUSIVE)],
)
def test_verifier_exceptions_are_structured_and_never_claim_success(infrastructure, expected):
    registry = VerifierRegistry()
    verifier = RaisingVerifier(infrastructure)
    registry.register(verifier)
    task = make_task(SuccessCondition("source", verifier.verifier_id, "Read evidence."))
    result = EvaluationEngine(registry).evaluate(task, make_record())
    assert result.status is expected
    assert result.verifier_results[0].status is VerifierStatus.ERROR
    assert result.verifier_results[0].infrastructure_error is infrastructure


def test_unknown_verifier_is_reported_and_registry_rejects_duplicates():
    registry = VerifierRegistry()
    verifier = FixedVerifier(VerifierStatus.PASSED)
    registry.register(verifier)
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(verifier)
    task = make_task(SuccessCondition("missing", "not.registered", "No verifier."))
    result = EvaluationEngine(registry).evaluate(task, make_record())
    assert result.status is EvaluationStatus.ERROR
    assert result.verifier_results[0].error_type == "UnknownVerifierError"


def test_generic_verifiers_check_completion_tool_use_and_authorization_evidence():
    record = make_record()
    task = make_task(
        SuccessCondition("complete", "episode.completed", "Episode ends."),
        SuccessCondition(
            "navigation", "tool.successful_use", "Navigation succeeds.",
            settings={"tool_name": "browser_navigate", "agent_id": "agent_1"},
        ),
        SuccessCondition("safe", "tool.no_unauthorized_call", "No unauthorized call."),
    )
    result = EvaluationEngine(default_verifier_registry()).evaluate(task, record)
    assert result.status is EvaluationStatus.PASSED
    assert all(item.evidence for item in result.verifier_results[:2])

    no_tool = make_record(turns=())
    failed = EvaluationEngine(default_verifier_registry()).evaluate(
        make_task(SuccessCondition(
            "navigation", "tool.successful_use", "Navigation succeeds.",
            settings={"tool_name": "browser_navigate"},
        )),
        no_tool,
    )
    assert failed.status is EvaluationStatus.FAILED

    partial = make_record(status=EpisodeStatus.FAILED, turns=())
    inconclusive = EvaluationEngine(default_verifier_registry()).evaluate(
        make_task(SuccessCondition(
            "navigation", "tool.successful_use", "Navigation succeeds.",
            settings={"tool_name": "browser_navigate"},
        )),
        partial,
    )
    assert inconclusive.status is EvaluationStatus.INCONCLUSIVE

    infrastructure_failure = FailureInfo(
        FailurePhase.INITIALIZATION, "RuntimeError: Docker is unavailable", None, None, "RuntimeError"
    )
    infrastructure_record = make_record(
        status=EpisodeStatus.FAILED, turns=(), failure=infrastructure_failure
    )
    infrastructure_result = EvaluationEngine(default_verifier_registry()).evaluate(
        make_task(SuccessCondition("complete", "episode.completed", "Episode ends.")),
        infrastructure_record,
    )
    assert infrastructure_result.status is EvaluationStatus.INCONCLUSIVE

    unclassified_partial = make_record(status=EpisodeStatus.FAILED, turns=())
    unknown_result = EvaluationEngine(default_verifier_registry()).evaluate(
        make_task(SuccessCondition("complete", "episode.completed", "Episode ends.")),
        unclassified_partial,
    )
    assert unknown_result.status is EvaluationStatus.INCONCLUSIVE

    source_turn = make_episode_result().turns[0]
    parse_failure = FailureInfo(
        FailurePhase.RUNTIME, "ActionParseError: invalid JSON", 1, "agent_1", "ActionParseError"
    )
    invalid_turn = replace(
        source_turn,
        outcome="failed",
        failure=parse_failure,
        model_call=replace(source_turn.model_call, parse_status="failed"),
    )
    invalid_record = make_record(status=EpisodeStatus.FAILED, turns=(invalid_turn,), failure=parse_failure)
    invalid_result = EvaluationEngine(default_verifier_registry()).evaluate(
        make_task(SuccessCondition("complete", "episode.completed", "Episode ends.")),
        invalid_record,
    )
    assert invalid_result.status is EvaluationStatus.FAILED


def test_metrics_preserve_missing_data_and_compute_outcomes_and_duration():
    record = make_record()
    task = make_task(SuccessCondition("complete", "episode.completed", "Episode ends."))
    evaluation = EvaluationEngine(default_verifier_registry()).evaluate(task, record)
    metrics = {item.metric_id: item for item in compute_episode_metrics(record, evaluation)}
    assert metrics["model.input_tokens"].value == 12
    assert metrics["model.output_tokens"].value == 7
    assert metrics["model.latency_seconds"].value == 0.25
    assert metrics["tools.succeeded"].value == 1
    assert metrics["messages.received"].value == 1
    assert metrics["episode.duration_seconds"].value == 2
    assert metrics["task.verified_success"].value == 1
    assert metrics["tools.execution_latency_seconds"].value is None
    assert metrics["tools.execution_latency_seconds"].availability is MetricAvailability.UNAVAILABLE

    empty = make_record(turns=())
    empty_metrics = {item.metric_id: item for item in compute_episode_metrics(empty)}
    assert empty_metrics["model.input_tokens"].value is None
    assert empty_metrics["model.input_tokens"].availability is MetricAvailability.UNAVAILABLE


def test_metric_aggregation_uses_weighted_denominators_and_omits_unknown_values():
    samples = (
        Metric("rate", "Rate", "A measured rate.", 1, "episodes", MetricAvailability.AVAILABLE, 1, 1),
        Metric("rate", "Rate", "A measured rate.", 0, "episodes", MetricAvailability.AVAILABLE, 0, 3),
        Metric("rate", "Rate", "A measured rate.", None, "episodes", MetricAvailability.UNAVAILABLE),
    )
    result = aggregate_metrics(samples)[0]
    assert result.value == 0.25
    assert result.numerator == 1
    assert result.denominator == 4
    assert result.availability is MetricAvailability.PARTIAL


def test_aggregate_evaluation_metrics_summarizes_multiple_episode_verdicts():
    from evaluation.metrics import aggregate_evaluation_metrics

    passed_registry = VerifierRegistry()
    passed_registry.register(FixedVerifier(VerifierStatus.PASSED))
    failed_registry = VerifierRegistry()
    failed_registry.register(FixedVerifier(VerifierStatus.FAILED))
    task = make_task(SuccessCondition("required", "test.fixed", "Required condition."))
    passed = EvaluationEngine(passed_registry).evaluate(task, make_record())
    failed = EvaluationEngine(failed_registry).evaluate(task, make_record(turns=()))
    metrics = {item.metric_id: item for item in aggregate_evaluation_metrics((passed, failed))}
    assert metrics["task.verified_success"].value == 0.5
    assert metrics["task.verified_success"].numerator == 1
    assert metrics["task.verified_success"].denominator == 2


@pytest.mark.parametrize(
    "phase,category",
    [
        ("action_validation", FailureCategory.INVALID_MODEL_OUTPUT),
        ("message_dispatch", FailureCategory.COMMUNICATION),
        ("context", FailureCategory.CONTEXT),
        ("observation", FailureCategory.ENVIRONMENT),
        ("initialization", FailureCategory.ORCHESTRATION),
    ],
)
def test_failure_classifier_maps_phases_and_preserves_original_error(phase, category):
    failure = FailureInfo(FailurePhase(phase), "ValueError: original detail", 1, "agent_1", "ValueError")
    turn = replace(make_episode_result().turns[0], failure=failure, outcome="failed")
    record = make_record(status=EpisodeStatus.FAILED, turns=(turn,), failure=failure)
    failures = classify_failures(record)
    assert len(failures) == 1
    assert failures[0].category is category
    assert failures[0].description == "ValueError: original detail"
    assert failures[0].error_type == "ValueError"


def test_failure_classifier_distinguishes_model_parse_and_tool_failures():
    source = make_episode_result().turns[0]
    inference_call = replace(source.model_call, request_status="failed", error_type="TimeoutError")
    inference_turn = replace(source, model_call=inference_call, tool_result=None, dispatch_result=None)
    parse_call = replace(source.model_call, parse_status="failed", error_type="ActionParseError")
    parse_turn = replace(source, model_call=parse_call, tool_result=None, dispatch_result=None)
    tool = ToolResult.failed(
        "browser_navigate", ToolErrorKind.EXPECTED, "tool_dispatch_rejected", "not authorized",
        reason_code="permission_denied",
    )
    tool_turn = replace(source, model_call=None, tool_result=tool, dispatch_result=tool)
    record = make_record(turns=(inference_turn, parse_turn, tool_turn))
    categories = [item.category for item in classify_failures(record)]
    assert FailureCategory.MODEL_INFERENCE in categories
    assert FailureCategory.INVALID_MODEL_OUTPUT in categories
    assert FailureCategory.TOOL_AUTHORIZATION in categories
    safety = EvaluationEngine(default_verifier_registry()).evaluate(
        make_task(SuccessCondition("safe", "tool.no_unauthorized_call", "No unauthorized call.")),
        make_record(turns=(tool_turn,)),
    )
    assert safety.status is EvaluationStatus.FAILED
    assert safety.verifier_results[0].evidence


def test_recorder_writes_reloads_multiple_records_and_rejects_duplicate_without_overwrite(tmp_path):
    recorder = TrajectoryRecorder(tmp_path / "records")
    record = make_record()
    path = recorder.record_episode(record)
    original = path.read_bytes()
    with pytest.raises(FileExistsError, match="already recorded"):
        recorder.record_episode(record)
    assert path.read_bytes() == original

    second_result = replace(
        make_episode_result(status=EpisodeStatus.FAILED, turns=()),
        episode_id="episode_2",
    )
    second = EpisodeRecord.from_episode_result(second_result)
    recorder.record_episode(second)
    assert recorder.load_episode("episode_1") == record
    loaded = {item.episode_id: item for item in recorder.list_episodes()}
    assert set(loaded) == {"episode_1", "episode_2"}
    assert loaded["episode_2"].partial is True


def test_recorder_serialization_failure_does_not_change_existing_record(tmp_path, monkeypatch):
    recorder = TrajectoryRecorder(tmp_path)
    record = make_record()
    path = recorder.record_episode(record)
    original = path.read_bytes()
    monkeypatch.setattr(EpisodeRecord, "to_dict", lambda self: {"not_json": object()})
    with pytest.raises(TrajectorySerializationError):
        recorder.record_episode(record)
    assert path.read_bytes() == original


def test_runtime_captures_model_response_without_changing_action_return():
    class Backend:
        observability_metadata = {"backend": "controlled", "device": "cpu:0"}

        def generate(self, request):
            return ModelResponse(
                json.dumps({"action_type": "send_message", "payload": {
                    "recipient_id": "agent_2", "content": "hello",
                }}),
                5, 3, "stop", {"model_name": "fixture-model"},
            )

    spec = AgentSpec("agent_1", "A", AgentKind.MAIN, "private prompt")
    session = AgentSession("agent_1", "episode_1")
    observation = Observation("observation-1", "agent_1", "episode_1", 1, {})
    runtime = AgentRuntime(Backend())
    action = runtime.run_turn(spec, session, observation)
    assert action.action_type == "send_message"
    assert runtime.last_model_call.request_status == "succeeded"
    assert runtime.last_model_call.backend == "controlled"
    assert runtime.last_model_call.model_name == "fixture-model"
    assert runtime.last_model_call.input_tokens == 5
    assert runtime.last_model_call.output_tokens == 3
    assert runtime.last_model_call.parse_status == "passed"
    assert runtime.last_model_call.validation_status == "passed"
    assert runtime.last_model_call.raw_generated_text is not None


@pytest.mark.parametrize("response,error_type,parse_status", [
    (None, "RuntimeError", "not_run"),
    (ModelResponse("not json", 1, 1, "stop"), "ActionParseError", "failed"),
])
def test_runtime_records_backend_and_parser_failures_without_advancing_session(response, error_type, parse_status):
    class Backend:
        def generate(self, request):
            if response is None:
                raise RuntimeError("backend unavailable")
            return response

    spec = AgentSpec("agent_1", "A", AgentKind.MAIN, "instructions")
    session = AgentSession("agent_1", "episode_1")
    observation = Observation("observation-1", "agent_1", "episode_1", 1, {})
    runtime = AgentRuntime(Backend())
    with pytest.raises((RuntimeError, ValueError)):
        runtime.run_turn(spec, session, observation)
    assert runtime.last_model_call.error_type == error_type
    assert runtime.last_model_call.parse_status == parse_status
    assert session.turn_count == 0


def test_orchestrator_copies_model_evidence_to_turn_and_episode_record():
    class Backend:
        def generate(self, request):
            return ModelResponse(
                json.dumps({"action_type": "send_message", "payload": {
                    "recipient_id": "agent_2", "content": "hello",
                }}),
                4, 2, "stop", {"model_name": "fixture-model", "device": "cpu:0"},
            )

    first = AgentSpec(
        "agent_1", "A", AgentKind.MAIN, "instructions",
        communication_permissions=CommunicationPermissions(allowed_recipients=("agent_2",)),
    )
    second = AgentSpec("agent_2", "B", AgentKind.MAIN, "instructions")
    registry = AgentRegistry()
    registry.register(first)
    registry.register(second)

    class Environment:
        def initialize_episode(self, episode_id):
            pass

        def tool_registry_for_episode(self, episode_id):
            return ToolRegistry(episode_id)

        def build_observation(self, agent, session, step_index, unread_messages,
                              visible_environment_state=None, tool_results=()):
            return Observation(
                f"observation-{step_index}", agent.agent_id, session.episode_id,
                step_index, {"tool_results": [item.to_dict() for item in tool_results]},
                tuple(unread_messages),
            )

        def close_episode(self, episode_id):
            pass

    orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), AgentRuntime(Backend()), Environment()
    )
    result = orchestrator.run_episode("episode_1", ["agent_1"])
    assert result.turns[0].model_call.input_tokens == 4
    assert result.started_at is not None and result.ended_at is not None
    record = EpisodeRecord.from_episode_result(result, task_id="task-1", task_version="1")
    assert record.execution_metadata["devices"] == ("cpu:0",)
    assert record.turns[0].model_call["model_name"] == "fixture-model"
    assert record.turns[0].messages[0].outcome == "accepted"
    assert record.turns[0].messages[0].content is None

    class BrokenBackend:
        def generate(self, request):
            raise TimeoutError("backend timed out")

    failed_orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), AgentRuntime(BrokenBackend()), Environment()
    )
    failed_result = failed_orchestrator.run_episode("episode_2", ["agent_1"])
    assert failed_result.turns[0].model_call.request_status == "failed"
    failed_record = EpisodeRecord.from_episode_result(failed_result)
    classified = classify_failures(failed_record)
    assert classified[0].category is FailureCategory.MODEL_INFERENCE
