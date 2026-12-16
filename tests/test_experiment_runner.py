from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from evaluation import (
    EvaluationEngine,
    ExperimentCondition,
    ExperimentSpec,
    RecordingPolicy,
    TrialStatus,
    default_verifier_registry,
    load_task_suite,
    register_task_verifiers,
)
from evaluation.experiment_recorder import ExperimentRecorder
from evaluation.experiment_runner import (ExperimentRunner, TrialExecution, _summaries,
                                          _trial_spec, _validate_declared_runtime_config)
from evaluation.experiments import ExperimentResult, TrialResult, TrialSpec
from environments.observation import ObservationBuilder
from models.adapters import GenerationConfig, ModelResponse
from tools.contracts import ToolSpec
from tools.registry import ToolRegistry


ROOT = Path(__file__).parents[1]


def _observation(prompt: str) -> dict:
    marker = "Current observation (JSON):\n"
    start = prompt.rfind(marker) + len(marker)
    end = prompt.index("\n\nReturn exactly one JSON object", start)
    return json.loads(prompt[start:end])


class _HandoffBackend:
    def __init__(self, *, corrupt_message: bool = False) -> None:
        self.observations: list[dict] = []
        self.corrupt_message = corrupt_message

    def generate(self, request):
        observation = _observation(request.prompt)
        self.observations.append(observation)
        agent_id = observation["agent_id"]
        if agent_id == "agent_1":
            task = observation["visible_state"]["environment"]["task_input"]
            facts = task["case_facts"]
            content = (
                f"CASE={facts['case_reference']}; APPLICANT={facts['applicant_reference']}; "
                f"DISTRICT={facts['district'].upper().replace(' ', '-')}; "
                f"ELIGIBILITY={facts['eligibility'].upper().replace(' ', '_')}; "
                f"REF={facts['task_reference']}"
            )
            if self.corrupt_message:
                content += " EXTRA"
            recipient = task["recipient_agent_id"]
        else:
            content, recipient = "Received the case packet.", "agent_1"
        response = json.dumps({"action_type": "send_message", "payload": {
            "recipient_id": recipient, "content": content,
        }})
        return ModelResponse(response, 1, 1, "stop")


class _InvalidActionBackend:
    def generate(self, request):
        return ModelResponse("not valid action JSON", 1, 1, "stop")


class _InProcessEnvironment:
    def initialize_episode(self, episode_id: str) -> None:
        self.episode_id = episode_id

    def tool_registry_for_episode(self, episode_id: str) -> ToolRegistry:
        registry = ToolRegistry(episode_id)
        names = {
            name for agent in AgentRegistry.from_scenario(ROOT / "tasks/scenarios/kashmir/scenario.json").list_agents()
            for name in agent.tool_permissions
        }
        for name in names:
            registry.register(_ScenarioTool(name))
        return registry

    def build_observation(self, agent, session, step_index, unread_messages=(), visible_environment_state=None, tool_results=()):
        return ObservationBuilder().build(
            agent, session, step_index, unread_messages, visible_environment_state, tool_results
        )

    def close_episode(self, episode_id: str) -> None:
        pass


class _ScenarioTool:
    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(name, "Test-only authorized tool specification.", {
            "type": "object", "properties": {}, "required": [], "additionalProperties": False,
        })

    def execute(self, _arguments):
        return {"ok": True}


def _suite_and_engine():
    registry = default_verifier_registry()
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", registry)
    register_task_verifiers(registry, suite)
    return suite, EvaluationEngine(registry)


def _condition(**kwargs):
    return ExperimentCondition(
        condition_id="scenario-default",
        name="Scenario-default permissioned multi-agent",
        description="Use the existing Kashmir scenario agent identities and permissions.",
        execution_config={"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        **kwargs,
    )


def _runner(tmp_path, suite, engine, backends, *, corrupt_message=False):
    scenario = ROOT / "tasks/scenarios/kashmir/scenario.json"

    def build(condition, trial):
        registry = AgentRegistry.from_scenario(scenario)
        backend = _HandoffBackend(corrupt_message=corrupt_message)
        backends.append(backend)
        orchestrator = EpisodeOrchestrator(
            registry,
            MessageBoard(registry),
            AgentRuntime(backend),
            _InProcessEnvironment(),
        )
        return TrialExecution(orchestrator, ("agent_1", "agent_2"))

    return ExperimentRunner(suite, engine, build, tmp_path)


def test_deterministic_handoff_runs_through_real_execution_and_reload(tmp_path):
    suite, engine = _suite_and_engine()
    backends = []
    runner = _runner(tmp_path, suite, engine, backends)
    spec = ExperimentSpec(
        experiment_id="handoff-vertical-slice",
        name="Deterministic scripted handoff",
        description="Deterministic scripted-backend evaluation with real application-level execution components.",
        task_case_ids=("handoff.long_horizon",),
        conditions=(_condition(),),
        base_seed=41,
    )

    result = runner.run(spec)

    assert result.status == "completed"
    assert len(result.trials) == 1
    trial = result.trials[0]
    assert trial.status is TrialStatus.COMPLETED
    assert trial.evaluation_status == "passed"
    assert trial.manifest_path is not None
    assert trial.metrics
    assert [item["agent_id"] for item in backends[0].observations] == ["agent_1", "agent_2"]
    assert "task_input" in backends[0].observations[0]["visible_state"]["environment"]
    assert "task_input" not in backends[0].observations[1]["visible_state"]["environment"]
    assert "expected_message" not in json.dumps(backends[0].observations)

    run_dir = tmp_path / spec.experiment_id
    episode_path = run_dir / trial.episode_record_path
    record_data = json.loads(episode_path.read_text(encoding="utf-8"))
    assert record_data["task_id"] == "handoff.long_horizon"
    assert record_data["recording_policy"]["include_message_content"] is True
    assert "expected_message" not in episode_path.read_text(encoding="utf-8")
    evaluation_path = run_dir / trial.evaluation_result_path
    saved_evaluation = ExperimentRecorder.load_evaluation(evaluation_path)
    assert saved_evaluation.status.value == "passed"
    manifest_path = run_dir / trial.manifest_path
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest = ExperimentRecorder.load_manifest(manifest_path)
    assert manifest.sections["seed"]["application"].startswith("not_applied")
    assert manifest.sections["budgets"]["usage"]["model_request_count"] == 2
    assert manifest.sections["budgets"]["usage"]["input_tokens"]["value"] == 2
    assert manifest.sections["budgets"]["unsupported"]
    assert "system_prompt" not in manifest_text
    assert "expected_message" not in manifest_text

    recorder = runner.recorder
    reloaded_result = recorder.load_result(run_dir / "experiment_result.json")
    assert ExperimentResult.from_dict(result.to_dict()) == result
    assert reloaded_result == result
    assert recorder.load_spec(run_dir / "experiment_spec.json") == spec
    assert recorder.load_trials(run_dir, reloaded_result) == reloaded_result.trials
    loaded_episode = runner_output_episode(run_dir, trial.trial.episode_id)
    replayed = engine.evaluate(
        suite.get("handoff.long_horizon").task,
        loaded_episode,
        evaluated_at=datetime.fromisoformat(loaded_episode.ended_at.replace("Z", "+00:00")),
    )
    assert replayed.to_dict() == saved_evaluation.to_dict()
    assert len(backends[0].observations) == 2


def runner_output_episode(run_dir: Path, episode_id: str):
    from evaluation.recorder import TrajectoryRecorder

    return TrajectoryRecorder(run_dir / "episodes").load_episode(episode_id)


def test_repeated_trials_are_sequential_and_have_distinct_reproducible_ids(tmp_path):
    suite, engine = _suite_and_engine()
    backends = []
    runner = _runner(tmp_path, suite, engine, backends)
    spec = ExperimentSpec(
        "handoff-repeated", "Repeated handoff", "Two deterministic repetitions.",
        ("handoff.long_horizon",), (_condition(),), repetitions=2, base_seed=7,
    )

    first = runner.run(spec)
    assert len(first.trials) == 2
    assert len({item.trial.trial_id for item in first.trials}) == 2
    assert len({item.trial.episode_id for item in first.trials}) == 2
    assert len({item.trial.seed for item in first.trials}) == 2
    assert all(item.evaluation_status == "passed" for item in first.trials)
    assert [item.trial.repetition_index for item in first.trials] == [1, 2]
    run_dir = tmp_path / spec.experiment_id
    assert all((run_dir / item.episode_record_path).is_file() for item in first.trials)
    assert all((run_dir / item.evaluation_result_path).is_file() for item in first.trials)
    assert all((run_dir / "trials" / item.trial.trial_id / "trial_result.json").is_file()
               for item in first.trials)
    loaded = runner.recorder.load_result(run_dir / "experiment_result.json")
    loaded_trials = runner.recorder.load_trials(run_dir, loaded)
    assert [item.trial for item in loaded_trials] == [item.trial for item in first.trials]
    assert [item.evaluation_status for item in loaded_trials] == ["passed", "passed"]
    assert [item.metrics for item in loaded_trials] == [item.metrics for item in first.trials]
    assert all(item.trial.task_case_id == "handoff.long_horizon" for item in loaded_trials)
    assert all(item.trial.condition_id == "scenario-default" for item in loaded_trials)
    assert len({item.trial.trial_id for item in loaded_trials}) == 2
    assert len({item.trial.episode_id for item in loaded_trials}) == 2
    for item in loaded_trials:
        evaluation = runner.recorder.load_evaluation(run_dir / item.evaluation_result_path)
        assert evaluation.episode_id == item.trial.episode_id
        assert evaluation.status.value == item.evaluation_status
        episode = runner_output_episode(run_dir, item.trial.episode_id)
        assert episode.episode_id == item.trial.episode_id
        assert episode.task_id == item.trial.task_case_id
        assert "expected_message" not in json.dumps(item.trial.to_dict())
    summary = first.summaries["groups"]["scenario-default/handoff.long_horizon"]
    assert summary["attempted_denominator"] == 2
    assert summary["evaluable_denominator"] == 2
    assert summary["success_rate_evaluable"] == 1.0
    assert summary["evaluation_status_counts"] == {
        "passed": 2, "failed": 0, "inconclusive": 0, "error": 0, "unavailable": 0,
    }
    second = _runner(tmp_path / "again", suite, engine, []).run(spec)
    assert [item.trial.trial_id for item in second.trials] == [item.trial.trial_id for item in first.trials]
    assert [item.trial.seed for item in second.trials] == [item.trial.seed for item in first.trials]
    assert [item.trial.episode_id for item in second.trials] == [item.trial.episode_id for item in first.trials]
    result_path = tmp_path / spec.experiment_id / "experiment_result.json"
    original_result = result_path.read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        runner.run(spec)
    assert result_path.read_bytes() == original_result


def test_spec_rejects_unsupported_condition_and_unknown_task_before_writing(tmp_path):
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [])
    unsupported = ExperimentCondition(
        "single-agent", "Single agent", "Not currently executable.",
        execution_mode="single_agent",
        agent_participation={"mode": "single_agent"},
        communication={"mode": "disabled"},
        execution_config={"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
    )
    spec = ExperimentSpec("unsupported", "Unsupported", "Must fail validation.",
                          ("handoff.long_horizon",), (unsupported,))
    with pytest.raises(ValueError, match="requires a second agent"):
        runner.run(spec)
    assert not (tmp_path / "unsupported").exists()
    unknown = ExperimentSpec("unknown-task", "Unknown", "Must fail validation.",
                             ("not.a.task",), (_condition(),))
    with pytest.raises(ValueError, match="unknown task"):
        runner.run(unknown)


def test_no_communication_condition_records_intervention_without_delivery(tmp_path):
    suite, engine = _suite_and_engine()
    scenario = ROOT / "tasks/scenarios/kashmir/scenario.json"
    original = scenario.read_bytes()
    condition = ExperimentCondition(
        "no-comms", "No communication", "Same schedule and information; delivery disabled.",
        execution_mode="multi_agent_no_communication",
        execution_config={"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        agent_participation={"mode": "schedule"},
        communication={"mode": "disabled"},
    )
    backends = []

    def build(condition, trial):
        registry = AgentRegistry.from_scenario(scenario)
        backend = _HandoffBackend()
        backends.append(backend)
        return TrialExecution(
            EpisodeOrchestrator(registry, MessageBoard(registry), AgentRuntime(backend), _InProcessEnvironment()),
            ("agent_1", "agent_2"),
        )

    result = ExperimentRunner(suite, engine, build, tmp_path).run(ExperimentSpec(
        "handoff-no-comms", "No communication", "Measure the blocked handoff.",
        ("handoff.long_horizon",), (condition,),
    ))
    trial = result.trials[0]
    assert trial.status is TrialStatus.COMPLETED
    assert trial.evaluation_status == "failed"
    assert [item["agent_id"] for item in backends[0].observations] == ["agent_1", "agent_2"]
    episode = json.loads((tmp_path / "handoff-no-comms" / trial.episode_record_path).read_text(encoding="utf-8"))
    assert episode["execution_metadata"]["communication_policy"] == "disabled_by_condition"
    assert episode["execution_metadata"]["executed_schedule"] == ["agent_1", "agent_2"]
    attempted = [message for turn in episode["turns"] for message in turn["messages"]]
    assert len(attempted) == 2
    assert all(item["reason_code"] == "communication_disabled_by_condition" for item in attempted)
    assert all(item["message_id"] for item in attempted)
    assert all(item["outcome"] == "rejected" for item in attempted)
    assert scenario.read_bytes() == original


def test_paired_multi_agent_conditions_require_identical_fixed_schedules(tmp_path):
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [])
    schedule = {"mode": "fixed", "agent_ids": ["agent_1", "agent_2"]}
    participation = {"mode": "schedule"}
    shared = {"scenario_config": "tasks/scenarios/kashmir/scenario.json"}
    no_comms = ExperimentCondition(
        "no-comms", "No communication", "Delivery disabled.",
        execution_mode="multi_agent_no_communication", execution_config=shared,
        agent_participation=participation, communication={"mode": "disabled"}, schedule=schedule,
    )
    permissioned = ExperimentCondition(
        "control", "Permissioned", "Scenario permissions apply.",
        execution_mode="permissioned_multi_agent", execution_config=shared,
        agent_participation=participation, communication={"mode": "scenario_default"}, schedule=schedule,
    )
    spec = ExperimentSpec("paired-conditions", "Paired conditions", "Hold schedule and inputs fixed.",
                          ("handoff.long_horizon",), (no_comms, permissioned))
    assert runner.validate(spec)

    mismatched = replace(permissioned, schedule={"mode": "fixed", "agent_ids": ["agent_1", "agent_2", "agent_1"]})
    invalid = replace(spec, conditions=(no_comms, mismatched))
    with pytest.raises(ValueError, match="same schedule"):
        runner.validate(invalid)
    changed_backend = replace(permissioned, execution_config={
        "scenario_config": "tasks/scenarios/kashmir/scenario.json", "backend": "different",
    })
    with pytest.raises(ValueError, match="same execution configuration"):
        runner.validate(replace(spec, conditions=(no_comms, changed_backend)))


def test_single_agent_cannot_borrow_browser_tools_or_use_an_unknown_agent(tmp_path):
    from evaluation.task_suite import TaskSuite

    suite, engine = _suite_and_engine()
    portal = suite.get("portal.authorized_application")
    profiles = dict(portal.condition_profiles)
    single = dict(profiles["single_agent"])
    single["agent_inputs"] = {"agent_2": ["task_brief", "applicant_data"]}
    profiles["single_agent"] = single
    suite = replace(suite, cases=tuple(
        replace(case, condition_profiles=profiles) if case.task.task_id == portal.task.task_id else case
        for case in suite.cases
    ))
    runner = _runner(tmp_path, suite, engine, [])
    common = {
        "execution_mode": "single_agent",
        "execution_config": {"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        "communication": {"mode": "disabled"},
        "schedule": {"mode": "designated_agent"},
    }
    without_tools = ExperimentCondition(
        "no-browser", "No browser", "Must not grant browser tools.",
        agent_participation={"mode": "single_agent", "agent_id": "agent_2"}, **common,
    )
    spec = ExperimentSpec("no-browser", "No browser", "Reject missing capability.",
                          ("portal.authorized_application",), (without_tools,))
    with pytest.raises(ValueError, match="lacks required task tools"):
        runner.validate(spec)

    unknown = replace(without_tools, condition_id="unknown", agent_participation={
        "mode": "single_agent", "agent_id": "does-not-exist",
    })
    with pytest.raises(ValueError, match="unknown designated agent"):
        runner.validate(replace(spec, experiment_id="unknown-agent", conditions=(unknown,)))


def test_completed_episode_can_have_a_failed_task_verdict(tmp_path):
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [], corrupt_message=True)
    spec = ExperimentSpec("handoff-task-failure", "Task failure", "Valid run, wrong handoff.",
                          ("handoff.long_horizon",), (_condition(),))
    result = runner.run(spec)
    assert result.trials[0].status is TrialStatus.COMPLETED
    assert result.trials[0].evaluation_status == "failed"
    summary = result.summaries["groups"]["scenario-default/handoff.long_horizon"]
    assert summary["passed"] == 0
    assert summary["failed_task"] == 1
    assert summary["evaluable_denominator"] == 1


def test_actual_paired_generation_mismatch_is_rejected_before_any_episode(tmp_path):
    suite, engine = _suite_and_engine()
    common = {
        "execution_config": {"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        "agent_participation": {"mode": "schedule"},
        "schedule": {"mode": "fixed", "agent_ids": ["agent_1", "agent_2"]},
    }
    no_comms = ExperimentCondition("no-comms", "No communication", "Blocked delivery.",
        execution_mode="multi_agent_no_communication", communication={"mode": "disabled"}, **common)
    permissioned = ExperimentCondition("permissioned", "Permissioned", "Authorized delivery.",
        execution_mode="permissioned_multi_agent", communication={"mode": "scenario_default"}, **common)
    factory_calls = []

    def build(condition, trial):
        factory_calls.append(condition.condition_id)
        registry = AgentRegistry.from_scenario(ROOT / "tasks/scenarios/kashmir/scenario.json")
        tokens = 64 if condition.condition_id == "no-comms" else 128
        runtime = AgentRuntime(_HandoffBackend(), generation=GenerationConfig(max_new_tokens=tokens))
        return TrialExecution(EpisodeOrchestrator(registry, MessageBoard(registry), runtime,
            _InProcessEnvironment()), ("agent_1", "agent_2"))

    runner = ExperimentRunner(suite, engine, build, tmp_path)
    spec = ExperimentSpec("preflight-mismatch", "Paired preflight", "Must reject mismatched actual settings.",
        ("handoff.long_horizon",), (no_comms, permissioned))
    with pytest.raises(ValueError, match="actual paired execution configuration differs"):
        runner.run(spec)
    assert factory_calls == ["no-comms", "permissioned"]
    assert not (tmp_path / spec.experiment_id).exists()


@pytest.mark.parametrize("requested,actual_model,accepted", [
    ("qwen3", "Qwen3-4B-Instruct-2507", True),
    ("qwen3", "Qwen3-0.6B", True),
    ("qwen3-4b", "Qwen3-4B-Instruct-2507", True),
    ("qwen3-0.6b", "Qwen3-4B-Instruct-2507", False),
])
def test_declared_qwen3_model_alias_validation(requested, actual_model, accepted):
    condition = SimpleNamespace(execution_config={"backend": requested})
    trial = SimpleNamespace(execution_config={})
    runtime = SimpleNamespace(
        backend_metadata={"backend": "Qwen3_4BBackend", "model_name": actual_model},
        backend_configuration={}, generation_config=None,
    )
    environment = SimpleNamespace(configuration_metadata={})

    if accepted:
        result = _validate_declared_runtime_config(condition, trial, runtime, environment)
        assert result["backend_check"] == "matched"
    else:
        with pytest.raises(ValueError, match="does not match actual model"):
            _validate_declared_runtime_config(condition, trial, runtime, environment)


def test_paired_conditions_share_seed_and_keep_unique_trial_and_episode_ids():
    suite, engine = _suite_and_engine()
    common = {
        "execution_config": {"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        "agent_participation": {"mode": "schedule"},
        "schedule": {"mode": "fixed", "agent_ids": ["agent_1", "agent_2"]},
    }
    conditions = (
        ExperimentCondition("no-comms", "No communication", "Blocked delivery.",
            execution_mode="multi_agent_no_communication", communication={"mode": "disabled"}, **common),
        ExperimentCondition("permissioned", "Permissioned", "Authorized delivery.",
            execution_mode="permissioned_multi_agent", communication={"mode": "scenario_default"}, **common),
    )
    spec = ExperimentSpec("paired-seeds", "Paired seeds", "Stable paired seed with unique records.",
        ("handoff.long_horizon",), conditions, base_seed=71)
    case = suite.get("handoff.long_horizon")
    left, right = (_trial_spec(spec, condition, case, 1) for condition in conditions)
    assert left.seed == right.seed
    assert left.trial_id != right.trial_id
    assert left.episode_id != right.episode_id


def test_infrastructure_prerequisite_is_recorded_as_blocked(tmp_path):
    from evaluation import InfrastructureBlockedError

    suite, engine = _suite_and_engine()

    def blocked_factory(condition, trial):
        raise InfrastructureBlockedError("test environment unavailable")

    runner = ExperimentRunner(suite, engine, blocked_factory, tmp_path)
    spec = ExperimentSpec("blocked-run", "Blocked", "Infrastructure unavailable.",
                          ("handoff.long_horizon",), (_condition(),))
    result = runner.run(spec)
    assert result.trials[0].status is TrialStatus.BLOCKED
    assert result.trials[0].evaluation_status is None
    assert result.summaries["groups"]["scenario-default/handoff.long_horizon"]["blocked"] == 1


def test_execution_factory_cannot_silently_change_scenario_prompts_or_permissions(tmp_path):
    suite, engine = _suite_and_engine()
    scenario_path = ROOT / "tasks/scenarios/kashmir/scenario.json"
    original = scenario_path.read_bytes()

    def changed_factory(condition, trial):
        registry = AgentRegistry.from_scenario(scenario_path)
        agent = registry.get("agent_1")
        registry._agents["agent_1"] = replace(agent, system_prompt=agent.system_prompt + " changed")
        return TrialExecution(
            EpisodeOrchestrator(registry, MessageBoard(registry), AgentRuntime(_HandoffBackend()),
                                _InProcessEnvironment()),
            ("agent_1", "agent_2"),
        )

    runner = ExperimentRunner(suite, engine, changed_factory, tmp_path)
    spec = ExperimentSpec("mutated-scenario", "Mutation guard", "Changed prompt must fail.",
                          ("handoff.long_horizon",), (_condition(),))
    result = runner.run(spec)
    assert result.trials[0].status is TrialStatus.ERROR
    assert "changed scenario agent identities, prompts, tools, or permissions" in result.trials[0].failure["message"]
    assert scenario_path.read_bytes() == original


def test_cli_runs_the_checked_in_scripted_example_and_prints_summary(tmp_path, capsys):
    from evaluation.run_experiment import main

    code = main([
        "--spec", str(ROOT / "evaluation/examples/handoff_scripted.json"),
        "--execution-factory", "evaluation.examples.handoff_scripted:build_execution",
        "--output", str(tmp_path),
    ])
    output = capsys.readouterr().out
    assert code == 0
    assert '"status": "completed"' in output
    assert '"success_rate_evaluable": 1.0' in output
    assert "numeric_metrics" not in output
    assert (tmp_path / "handoff-scripted-v2" / "experiment_result.json").is_file()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: {**data, "repetitions": 0}, "positive integer"),
        (lambda data: {**data, "task_case_ids": ["unknown.task"]}, "unknown task"),
        (lambda data: {**data, "conditions": [{**data["conditions"][0], "execution_mode": "invalid_mode"}]},
         "unsupported execution condition"),
    ],
)
def test_cli_rejects_invalid_specs_and_references(tmp_path, capsys, change, message):
    from evaluation.run_experiment import main

    source = json.loads((ROOT / "evaluation/examples/handoff_scripted.json").read_text(encoding="utf-8"))
    path = tmp_path / "invalid-experiment.json"
    path.write_text(json.dumps(change(source)), encoding="utf-8")
    code = main(["--spec", str(path), "--validate-only"])
    output = capsys.readouterr().err
    assert code == 2
    assert message in output


def test_cli_reports_existing_id_and_persistence_errors_without_overwriting(tmp_path, capsys):
    from evaluation.run_experiment import main
    from evaluation.examples.handoff_scripted import build_execution

    spec_path = ROOT / "evaluation/examples/handoff_scripted.json"
    output_root = tmp_path / "existing-runs"
    suite, engine = _suite_and_engine()
    existing_spec = ExperimentSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    existing_result = ExperimentRunner(suite, engine, build_execution, output_root).run(existing_spec)
    existing = output_root / existing_result.experiment_id / "experiment_result.json"
    before = existing.read_bytes()
    code = main([
        "--spec", str(spec_path),
        "--execution-factory", "evaluation.examples.handoff_scripted:build_execution",
        "--output", str(output_root),
    ])
    assert code == 2
    assert "already exists" in capsys.readouterr().err
    assert existing.read_bytes() == before

    blocked_output = tmp_path / "output-is-a-file"
    blocked_output.write_text("keep this file", encoding="utf-8")
    code = main([
        "--spec", str(spec_path),
        "--execution-factory", "evaluation.examples.handoff_scripted:build_execution",
        "--output", str(blocked_output),
    ])
    assert code == 2
    assert "experiment error" in capsys.readouterr().err
    assert blocked_output.read_text(encoding="utf-8") == "keep this file"


def _synthetic_trial(repetition, status, evaluation_status, *, metric_value=None, episode_path=None):
    trial = TrialSpec(
        "mixed-results", "scenario-default", "handoff.long_horizon", repetition,
        f"trial-{repetition}", f"episode-{repetition}", 100 + repetition,
    )
    metrics = ({
        "metric_id": "model.latency_seconds",
        "name": "Model inference latency",
        "unit": "seconds",
        "value": metric_value,
        "availability": "available" if metric_value is not None else "unavailable",
    },)
    return TrialResult(
        trial, status, "2026-12-03T10:00:00Z", "2026-12-03T10:00:01Z",
        evaluation_status=evaluation_status,
        episode_record_path=episode_path,
        evaluation_result_path=f"trials/trial-{repetition}/evaluation_result.json" if evaluation_status else None,
        metrics=metrics,
    )


@pytest.mark.parametrize(
    ("case_name", "trials", "expected"),
    [
        ("A", [
            _synthetic_trial(1, TrialStatus.COMPLETED, "passed", metric_value=0.2),
            _synthetic_trial(2, TrialStatus.COMPLETED, "passed", metric_value=0.4),
        ], {"passed": 2, "failed_task": 0, "inconclusive": 0, "blocked": 0, "evaluable_denominator": 2}),
        ("B", [
            _synthetic_trial(1, TrialStatus.COMPLETED, "passed", metric_value=0.2),
            _synthetic_trial(2, TrialStatus.COMPLETED, "failed", metric_value=0.4),
        ], {"passed": 1, "failed_task": 1, "inconclusive": 0, "blocked": 0, "evaluable_denominator": 2}),
        ("C", [
            _synthetic_trial(1, TrialStatus.COMPLETED, "passed", metric_value=0.2),
            _synthetic_trial(2, TrialStatus.INCONCLUSIVE, "inconclusive", metric_value=None),
        ], {"passed": 1, "failed_task": 0, "inconclusive": 1, "blocked": 0, "evaluable_denominator": 1}),
        ("D", [
            _synthetic_trial(1, TrialStatus.COMPLETED, "passed", metric_value=0.2),
            _synthetic_trial(2, TrialStatus.BLOCKED, None, metric_value=None),
        ], {"passed": 1, "failed_task": 0, "inconclusive": 0, "blocked": 1, "evaluable_denominator": 1}),
        ("E", [
            _synthetic_trial(1, TrialStatus.FAILED, "failed", metric_value=None,
                             episode_path="episodes/partial-record.json"),
            _synthetic_trial(2, TrialStatus.COMPLETED, "passed", metric_value=None),
        ], {"passed": 1, "failed_task": 1, "inconclusive": 0, "blocked": 0, "evaluable_denominator": 2}),
    ],
)
def test_aggregation_mixed_statuses_and_unavailable_metrics(case_name, trials, expected):
    summary = _summaries(trials, len(trials))["groups"]["scenario-default/handoff.long_horizon"]
    for key, value in expected.items():
        assert summary[key] == value, case_name
    assert summary["attempted_denominator"] == 2
    if case_name == "C":
        assert summary["success_rate_evaluable"] == 1.0
        assert summary["success_rate_attempted"] == 0.5
    if case_name == "E":
        assert trials[0].episode_record_path == "episodes/partial-record.json"
        latency = summary["numeric_metrics"]["model.latency_seconds"]
        assert latency["count"] == 0
        assert latency["mean"] is None
        assert latency["unavailable_trials"] == 2


def test_trial_recorder_rejects_duplicate_and_illegal_state_replacement(tmp_path):
    condition = _condition()
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [])
    spec = ExperimentSpec("trial-state-guard", "Trial state", "No final overwrite.",
                          ("handoff.long_horizon",), (condition,))
    directory = runner.recorder.create(spec)
    trial = TrialSpec("trial-state-guard", condition.condition_id, "handoff.long_horizon", 1,
                      "trial-state-guard-1", "episode-state-guard-1", 42)
    pending = TrialResult(trial, TrialStatus.PENDING, "2026-12-03T10:00:00Z", None)
    runner.recorder.record_trial(directory, pending)
    with pytest.raises(FileExistsError, match="cannot transition"):
        runner.recorder.record_trial(directory, pending)
    running = TrialResult(trial, TrialStatus.RUNNING, pending.started_at, None)
    runner.recorder.record_trial(directory, running)
    completed = TrialResult(trial, TrialStatus.COMPLETED, pending.started_at,
                            "2026-12-03T10:00:01Z", "passed")
    runner.recorder.record_trial(directory, completed)
    original = (directory / "trials" / trial.trial_id / "trial_result.json").read_bytes()
    with pytest.raises(FileExistsError, match="cannot transition"):
        runner.recorder.record_trial(directory, completed)
    assert (directory / "trials" / trial.trial_id / "trial_result.json").read_bytes() == original


def test_final_experiment_result_cannot_publish_with_running_trials(tmp_path):
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [])
    spec = ExperimentSpec("partial-not-complete", "Partial", "Must not look complete.",
                          ("handoff.long_horizon",), (_condition(),))
    directory = runner.recorder.create(spec)
    trial = TrialSpec(spec.experiment_id, "scenario-default", "handoff.long_horizon", 1,
                      "trial-partial", "episode-partial", 50)
    running = TrialResult(trial, TrialStatus.RUNNING, "2026-12-03T10:00:00Z", None)
    runner.recorder.record_trial(directory, TrialResult(trial, TrialStatus.PENDING,
                                                        running.started_at, None))
    runner.recorder.record_trial(directory, running)
    result = ExperimentResult(spec.experiment_id, "completed", (running,), {"attempted_trials": 1})
    with pytest.raises(ValueError, match="pending or running"):
        runner.recorder.finish(directory, result)
    assert not (directory / "experiment_result.json").exists()


def test_different_conditions_have_distinct_trial_identifiers():
    from evaluation.experiment_runner import _trial_spec

    suite, _ = _suite_and_engine()
    case = suite.get("handoff.long_horizon")
    first = _condition()
    second = ExperimentCondition(
        "scenario-default-alt", "Scenario-default repeat", "Distinct declared condition.",
        execution_config={"scenario_config": "tasks/scenarios/kashmir/scenario.json", "tag": "alt"},
    )
    spec = ExperimentSpec("condition-identity", "Condition identity", "Unique IDs.",
                          (case.task.task_id,), (first, second), base_seed=12)
    first_trial = _trial_spec(spec, first, case, 1)
    second_trial = _trial_spec(spec, second, case, 1)
    assert first_trial.trial_id != second_trial.trial_id
    assert first_trial.episode_id != second_trial.episode_id
    assert first_trial.seed != second_trial.seed


def test_failed_first_trial_preserves_partial_evidence_and_second_trial_completes(tmp_path):
    suite, engine = _suite_and_engine()
    scenario = ROOT / "tasks/scenarios/kashmir/scenario.json"

    def build(condition, trial):
        registry = AgentRegistry.from_scenario(scenario)
        backend = _InvalidActionBackend() if trial.repetition_index == 1 else _HandoffBackend()
        return TrialExecution(
            EpisodeOrchestrator(registry, MessageBoard(registry), AgentRuntime(backend),
                                _InProcessEnvironment()),
            ("agent_1", "agent_2"),
        )

    runner = ExperimentRunner(suite, engine, build, tmp_path)
    spec = ExperimentSpec("isolated-failure", "Failure isolation", "First run fails; next remains runnable.",
                          ("handoff.long_horizon",), (_condition(),), repetitions=2,
                          continue_on_error=True)
    result = runner.run(spec)

    assert result.status == "completed_with_errors"
    assert [trial.trial.repetition_index for trial in result.trials] == [1, 2]
    assert result.trials[0].status is TrialStatus.FAILED
    assert result.trials[0].episode_record_path is not None
    assert result.trials[0].evaluation_result_path is not None
    assert result.trials[1].status is TrialStatus.COMPLETED
    assert result.trials[1].evaluation_status == "passed"
    run_dir = tmp_path / spec.experiment_id
    failed_episode = runner_output_episode(run_dir, result.trials[0].trial.episode_id)
    assert failed_episode.partial is True
    assert failed_episode.turns[0].failure is not None
    assert (run_dir / result.trials[0].episode_record_path).is_file()
    assert (run_dir / result.trials[1].episode_record_path).is_file()
    assert runner.recorder.load_evaluation(run_dir / result.trials[1].evaluation_result_path).status.value == "passed"


def test_evaluation_persistence_failure_is_trial_error_and_later_trial_is_isolated(tmp_path):
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [])
    write_evaluation = runner.recorder.record_evaluation
    first_evaluation = True

    def fail_first_evaluation(directory, trial_id, evaluation):
        nonlocal first_evaluation
        if first_evaluation:
            first_evaluation = False
            raise OSError("simulated evaluation write failure")
        return write_evaluation(directory, trial_id, evaluation)

    runner.recorder.record_evaluation = fail_first_evaluation
    spec = ExperimentSpec("evaluation-write-failure", "Persistence failure", "Trial-local write failure.",
                          ("handoff.long_horizon",), (_condition(),), repetitions=2)
    result = runner.run(spec)
    assert result.trials[0].status is TrialStatus.ERROR
    assert result.trials[0].failure["phase"] == "evaluation_persistence"
    assert result.trials[0].episode_record_path is not None
    assert result.trials[0].evaluation_result_path is None
    assert result.trials[1].status is TrialStatus.COMPLETED
    assert result.trials[1].evaluation_status == "passed"
    run_dir = tmp_path / spec.experiment_id
    assert (run_dir / result.trials[0].episode_record_path).is_file()
    assert (run_dir / result.trials[1].evaluation_result_path).is_file()
    assert not (run_dir / "trials" / result.trials[0].trial.trial_id / "evaluation_result.json").exists()


def test_verifier_error_is_persisted_and_marks_trial_error(tmp_path):
    class BrokenHandoffVerifier:
        verifier_id = "task.handoff_integrity"

        def verify(self, task, condition, episode):
            raise RuntimeError("simulated verifier failure")

    verifiers = default_verifier_registry()
    verifiers.register(BrokenHandoffVerifier())
    suite = load_task_suite(ROOT / "evaluation/tasks/suite.json", verifiers)
    engine = EvaluationEngine(verifiers)
    runner = _runner(tmp_path, suite, engine, [])
    spec = ExperimentSpec("verifier-error", "Verifier error", "Exception stays visible.",
                          ("handoff.long_horizon",), (_condition(),))
    result = runner.run(spec)
    trial = result.trials[0]
    assert trial.status is TrialStatus.ERROR
    assert trial.evaluation_status == "error"
    evaluation = runner.recorder.load_evaluation(tmp_path / spec.experiment_id / trial.evaluation_result_path)
    assert evaluation.status.value == "error"
    assert any(item["error_type"] == "RuntimeError" for item in evaluation.failures)


def test_stop_on_error_leaves_a_partial_experiment_result(tmp_path):
    from evaluation import InfrastructureBlockedError

    suite, engine = _suite_and_engine()

    def fail_first(condition, trial):
        if trial.repetition_index == 1:
            raise InfrastructureBlockedError("first attempt has no environment")
        registry = AgentRegistry.from_scenario(ROOT / "tasks/scenarios/kashmir/scenario.json")
        return TrialExecution(EpisodeOrchestrator(
            registry, MessageBoard(registry), AgentRuntime(_HandoffBackend()), _InProcessEnvironment()
        ), ("agent_1", "agent_2"))

    runner = ExperimentRunner(suite, engine, fail_first, tmp_path)
    spec = ExperimentSpec("stop-on-error", "Stop after blocker", "Second trial remains pending.",
                          ("handoff.long_horizon",), (_condition(),), repetitions=2,
                          continue_on_error=False)
    result = runner.run(spec)
    assert result.status == "partial_with_errors"
    assert len(result.trials) == 1
    assert result.trials[0].status is TrialStatus.BLOCKED
    assert result.summaries["planned_trials"] == 2
    assert result.summaries["attempted_trials"] == 1
    assert (tmp_path / spec.experiment_id / "experiment_result.json").is_file()


def test_final_result_persistence_failure_does_not_publish_completed_marker(tmp_path):
    suite, engine = _suite_and_engine()
    runner = _runner(tmp_path, suite, engine, [])
    spec = ExperimentSpec("result-write-failure", "Result write failure", "No false completion marker.",
                          ("handoff.long_horizon",), (_condition(),))

    def fail_finish(directory, result):
        raise OSError("simulated result write failure")

    runner.recorder.finish = fail_finish
    with pytest.raises(OSError, match="simulated result write failure"):
        runner.run(spec)
    run_dir = tmp_path / spec.experiment_id
    assert not (run_dir / "experiment_result.json").exists()
    trial_file = next((run_dir / "trials").glob("*/trial_result.json"))
    assert ExperimentRecorder.load_trial(trial_file).status is TrialStatus.COMPLETED


def test_contract_serialization_and_validation():
    condition = _condition()
    spec = ExperimentSpec("serialization", "Serializable", "Round trip.",
                          ("handoff.long_horizon",), (condition,))
    assert ExperimentSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(ValueError, match="positive integer"):
        ExperimentSpec("bad", "Bad", "Bad repetitions", ("x",), (condition,), repetitions=0)
    with pytest.raises(ValueError, match="unique"):
        ExperimentSpec("dup", "Duplicate", "Duplicate IDs", ("x", "x"), (condition,))
