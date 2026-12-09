"""Sequential experiment coordination over existing episode and evaluation APIs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import sys
from typing import Callable, Mapping, Sequence

from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from evaluation.contracts import EvaluationResult, EvaluationStatus
from evaluation.engine import EvaluationEngine
from evaluation.experiment_recorder import ExperimentRecorder
from evaluation.experiments import (
    LEGACY_PERMISSIONED_MODE,
    NO_COMMUNICATION_MODE,
    PERMISSIONED_MODE,
    SINGLE_AGENT_MODE,
    ExperimentCondition,
    ExperimentResult,
    ExperimentSpec,
    TrialResult,
    TrialSpec,
    TrialStatus,
)
from evaluation.metrics import Metric, compute_episode_metrics
from evaluation.recorder import TrajectoryRecorder
from evaluation.reproducibility import ExecutionManifest, compare_manifests
from evaluation.task_suite import TaskCase, TaskSuite
from evaluation.trajectory import EpisodeRecord, RecordingPolicy
from evaluation.trajectory import _thaw


@dataclass(frozen=True)
class TrialExecution:
    """Fresh orchestration components and an explicit finite schedule for one trial."""

    orchestrator: EpisodeOrchestrator
    schedule: Sequence[str]


ExecutionFactory = Callable[[ExperimentCondition, TrialSpec], TrialExecution]


class InfrastructureBlockedError(RuntimeError):
    """Execution prerequisites are unavailable before a trial can produce evidence."""


class ExperimentRunner:
    """Run a validated experiment sequentially and preserve each intermediate result."""

    def __init__(
        self,
        suite: TaskSuite,
        evaluation_engine: EvaluationEngine,
        execution_factory: ExecutionFactory,
        output_root: str | Path,
    ) -> None:
        if not isinstance(suite, TaskSuite):
            raise TypeError("suite must be a TaskSuite")
        if not isinstance(evaluation_engine, EvaluationEngine):
            raise TypeError("evaluation_engine must be an EvaluationEngine")
        if not callable(execution_factory):
            raise TypeError("execution_factory must be callable")
        self.suite = suite
        self.evaluation_engine = evaluation_engine
        self.execution_factory = execution_factory
        self.output_root = Path(output_root)
        self.recorder = ExperimentRecorder(self.output_root)

    def validate(self, spec: ExperimentSpec) -> tuple[TaskCase, ...]:
        if not isinstance(spec, ExperimentSpec):
            raise TypeError("spec must be an ExperimentSpec")
        for condition in spec.conditions:
            self._validate_condition_shape(condition)
            registry = self._scenario_registry(condition)
            if condition.schedule.get("mode") == "fixed":
                scheduled = condition.schedule["agent_ids"]
                for agent_id in scheduled:
                    try:
                        registry.get(agent_id)
                    except KeyError as exc:
                        raise ValueError(f"condition schedule references unknown agent {agent_id!r}") from exc
                if _canonical_mode(condition.execution_mode) == SINGLE_AGENT_MODE:
                    if any(agent_id != condition.agent_participation.get("agent_id") for agent_id in scheduled):
                        raise ValueError("single_agent fixed schedule may include only its designated agent")
                elif len(set(scheduled)) < 2:
                    raise ValueError("multi-agent fixed schedule must include at least two distinct agents")
        try:
            cases = tuple(self.suite.get(task_id) for task_id in spec.task_case_ids)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        for condition in spec.conditions:
            registry = self._scenario_registry(condition)
            for case in cases:
                profile = self._task_profile(case, condition)
                participation = condition.agent_participation
                if participation.get("mode") == "single_agent":
                    agent_id = participation.get("agent_id")
                    if not isinstance(agent_id, str) or not agent_id.strip():
                        raise ValueError("single_agent participation requires agent_id")
                    try:
                        agent = registry.get(agent_id)
                    except KeyError as exc:
                        raise ValueError(f"unknown designated agent {agent_id!r}") from exc
                else:
                    agent = None
                required_tools = profile.get("required_tools", ())
                if not isinstance(required_tools, (list, tuple)) or any(not isinstance(x, str) for x in required_tools):
                    raise ValueError("condition profile required_tools must be a list of tool names")
                routed = profile.get("agent_inputs", {})
                if not isinstance(routed, Mapping):
                    raise ValueError("condition profile agent_inputs must map agent IDs to public field lists")
                for route_agent_id, fields in routed.items():
                    try:
                        registry.get(route_agent_id)
                    except KeyError as exc:
                        raise ValueError(f"condition profile references unknown input agent {route_agent_id!r}") from exc
                    if (not isinstance(fields, (list, tuple)) or not fields or any(
                        not isinstance(name, str) or name not in case.agent_visible for name in fields
                    ) or len(fields) != len(set(fields))):
                        raise ValueError(f"condition profile has an invalid public input route for {route_agent_id!r}")
                if (condition.schedule.get("mode") == "fixed"
                        and not set(routed) <= set(condition.schedule["agent_ids"])):
                    raise ValueError("fixed schedule omits an agent with condition-routed task input")
                if agent is not None and set(routed) != {agent.agent_id}:
                    raise ValueError("single_agent task input must be routed only to the designated agent")
                selected = [item for item in case.task.success_conditions
                            if item.condition_id in set(profile["success_condition_ids"])]
                if not any(item.required for item in selected):
                    raise ValueError("condition profile must select at least one required success condition")
                declared_requirements = condition.task_requirements.get("required_tools", ())
                if not isinstance(declared_requirements, (list, tuple)) or any(not isinstance(x, str) for x in declared_requirements):
                    raise ValueError("condition task_requirements.required_tools must be a list of tool names")
                required_tools = tuple(dict.fromkeys((*required_tools, *declared_requirements)))
                requirements_by_agent = profile.get("required_tools_by_agent", {})
                if not isinstance(requirements_by_agent, Mapping):
                    raise ValueError("condition profile required_tools_by_agent must be an object")
                capability_agents = {agent.agent_id} if agent is not None else set(routed)
                for capability_agent_id in capability_agents:
                    try:
                        capability_agent = registry.get(capability_agent_id)
                    except KeyError as exc:
                        raise ValueError(f"condition profile references unknown input agent {capability_agent_id!r}") from exc
                    agent_tools = requirements_by_agent.get(capability_agent_id, ())
                    if not isinstance(agent_tools, (list, tuple)) or any(not isinstance(x, str) for x in agent_tools):
                        raise ValueError(f"required_tools_by_agent[{capability_agent_id!r}] must be a list")
                    needed_tools = set(required_tools) | set(agent_tools)
                    if not needed_tools <= set(capability_agent.tool_permissions):
                        missing = sorted(needed_tools - set(capability_agent.tool_permissions))
                        raise ValueError(f"agent {capability_agent_id!r} lacks required task tools: {missing}")
        modes = {_canonical_mode(item.execution_mode): item for item in spec.conditions}
        if NO_COMMUNICATION_MODE in modes and PERMISSIONED_MODE in modes:
            no_comms, permissioned = modes[NO_COMMUNICATION_MODE], modes[PERMISSIONED_MODE]
            if no_comms.execution_config != permissioned.execution_config:
                raise ValueError("no-communication and permissioned conditions must use the same execution configuration")
            if no_comms.task_requirements != permissioned.task_requirements:
                raise ValueError("no-communication and permissioned conditions must use the same task requirements")
            if no_comms.schedule != permissioned.schedule:
                raise ValueError("no-communication and permissioned conditions must declare the same schedule")
            if no_comms.agent_participation != permissioned.agent_participation:
                raise ValueError("no-communication and permissioned conditions must declare the same participation")
            if no_comms.schedule.get("mode") != "fixed":
                raise ValueError("paired multi-agent conditions must declare a fixed agent_ids schedule for validation")
            for case in cases:
                left = self._task_profile(case, no_comms)
                right = self._task_profile(case, permissioned)
                for key in ("agent_inputs", "required_tools", "required_tools_by_agent", "success_condition_ids"):
                    if left.get(key, ()) != right.get(key, ()):
                        raise ValueError(f"paired multi-agent task profiles differ in {key}")
        return cases

    @staticmethod
    def _validate_condition_shape(condition: ExperimentCondition) -> None:
        mode = _canonical_mode(condition.execution_mode)
        participation_mode = condition.agent_participation.get("mode")
        communication_mode = condition.communication.get("mode")
        if mode == SINGLE_AGENT_MODE:
            if participation_mode != "single_agent":
                raise ValueError("single_agent requires agent_participation.mode='single_agent'")
            if communication_mode != "disabled":
                raise ValueError("single_agent requires communication.mode='disabled'")
            if condition.schedule.get("mode") not in {"designated_agent", "factory", "fixed"}:
                raise ValueError("single_agent schedule.mode must be designated_agent, fixed, or factory")
        elif mode == NO_COMMUNICATION_MODE:
            if participation_mode not in {"schedule", "scenario_default"}:
                raise ValueError("multi_agent_no_communication must preserve scheduled scenario agents")
            if communication_mode != "disabled":
                raise ValueError("multi_agent_no_communication requires communication.mode='disabled'")
            if condition.schedule.get("mode") == "designated_agent":
                raise ValueError("multi_agent_no_communication cannot use a single-agent schedule")
        elif mode == PERMISSIONED_MODE:
            if participation_mode not in {"schedule", "scenario_default"}:
                raise ValueError("permissioned_multi_agent must use scenario participation")
            if communication_mode != "scenario_default":
                raise ValueError("permissioned_multi_agent requires communication.mode='scenario_default'")
            if condition.schedule.get("mode") == "designated_agent":
                raise ValueError("permissioned_multi_agent cannot use a single-agent schedule")
        if condition.schedule.get("mode") not in {"factory", "designated_agent", "fixed"}:
            raise ValueError("schedule.mode must be factory, designated_agent, or fixed")
        if condition.schedule.get("mode") == "fixed":
            agent_ids = condition.schedule.get("agent_ids")
            if not isinstance(agent_ids, (list, tuple)) or not agent_ids or any(not isinstance(x, str) or not x.strip() for x in agent_ids):
                raise ValueError("fixed schedule requires a non-empty agent_ids list")

    @staticmethod
    def _task_profile(case: TaskCase, condition: ExperimentCondition) -> Mapping:
        mode = _canonical_mode(condition.execution_mode)
        profile = case.condition_profiles.get(mode)
        if not isinstance(profile, Mapping):
            raise ValueError(f"task {case.task.task_id!r} has no explicit profile for {mode!r}")
        if profile.get("supported") is not True:
            raise ValueError(profile.get("reason") or f"task {case.task.task_id!r} does not support {mode!r}")
        verifier_ids = profile.get("success_condition_ids")
        available = {item.condition_id for item in case.task.success_conditions}
        if (not isinstance(verifier_ids, (list, tuple)) or not verifier_ids
                or any(not isinstance(item, str) or item not in available for item in verifier_ids)):
            raise ValueError(f"task {case.task.task_id!r} profile for {mode!r} must explicitly select known success conditions")
        if not available.intersection(verifier_ids):
            raise ValueError("condition profile must select at least one verifier")
        return profile

    def run(self, spec: ExperimentSpec) -> ExperimentResult:
        cases = self.validate(spec)
        executions = self._preflight_executions(spec, cases)
        directory = self.recorder.create(spec)
        episode_recorder = TrajectoryRecorder(directory / "episodes")
        results: list[TrialResult] = []
        total = len(cases) * len(spec.conditions) * spec.repetitions
        aborted = False

        for condition in spec.conditions:
            for case in cases:
                for repetition in range(1, spec.repetitions + 1):
                    trial = _trial_spec(spec, condition, case, repetition)
                    started = _now()
                    pending = TrialResult(trial, TrialStatus.PENDING, started, None)
                    self.recorder.record_trial(directory, pending)
                    running = TrialResult(trial, TrialStatus.RUNNING, started, None)
                    self.recorder.record_trial(directory, running)
                    prepared = executions[trial.trial_id]
                    if isinstance(prepared, Exception):
                        status = TrialStatus.BLOCKED if isinstance(prepared, InfrastructureBlockedError) else TrialStatus.ERROR
                        final = TrialResult(trial, status, started, _now(),
                            failure={"error_type": type(prepared).__name__, "message": str(prepared)})
                        evaluation = None
                    else:
                        final, evaluation = self._run_trial(
                            spec, condition, case, trial, started, episode_recorder,
                            prepared, directory,
                        )
                    if evaluation is not None:
                        try:
                            self.recorder.record_evaluation(directory, trial.trial_id, evaluation)
                        except Exception as exc:
                            final = TrialResult(
                                trial=trial,
                                status=TrialStatus.ERROR,
                                started_at=started,
                                completed_at=_now(),
                                episode_record_path=final.episode_record_path,
                                metrics=final.metrics,
                                failure={
                                    "phase": "evaluation_persistence",
                                    "error_type": type(exc).__name__,
                                    "message": str(exc),
                                },
                                manifest_path=final.manifest_path,
                            )
                    self.recorder.record_trial(directory, final)
                    results.append(final)
                    if final.status in {TrialStatus.FAILED, TrialStatus.BLOCKED, TrialStatus.ERROR} and not spec.continue_on_error:
                        aborted = True
                        break
                if aborted:
                    break
            if aborted:
                break

        # Summaries are calculated from persisted rows so they can be rebuilt independently.
        results = [
            self.recorder.load_trial(directory / "trials" / item.trial.trial_id / "trial_result.json")
            for item in results
        ]
        summaries = _summaries(results, total)
        reports = self._persist_comparisons(spec, cases, results, directory)
        summaries["paired_comparisons"] = reports
        result = ExperimentResult(
            experiment_id=spec.experiment_id,
            status=("partial_with_errors" if len(results) < total and any(
                        item.status in {TrialStatus.FAILED, TrialStatus.BLOCKED, TrialStatus.ERROR} for item in results
                    ) else "partial" if len(results) < total else "completed_with_errors" if any(
                        item.status in {TrialStatus.FAILED, TrialStatus.BLOCKED, TrialStatus.ERROR} for item in results
                    ) else "completed"),
            trials=tuple(results),
            summaries=summaries,
        )
        self.recorder.finish(directory, result)
        return result

    def _run_trial(
        self,
        spec: ExperimentSpec,
        condition: ExperimentCondition,
        case: TaskCase,
        trial: TrialSpec,
        started: str,
        episode_recorder: TrajectoryRecorder,
        execution: TrialExecution,
        experiment_directory: Path,
    ) -> tuple[TrialResult, EvaluationResult | None]:
        episode_path: Path | None = None
        evaluation: EvaluationResult | None = None
        metrics: tuple[Metric, ...] = ()
        try:
            profile = self._task_profile(case, condition)
            if not isinstance(execution.orchestrator, EpisodeOrchestrator):
                raise TypeError("TrialExecution.orchestrator must be an EpisodeOrchestrator")
            expected_registry = self._scenario_registry(condition)
            if execution.orchestrator.agent_registry.list_agents() != expected_registry.list_agents():
                raise ValueError(
                    "execution factory changed scenario agent identities, prompts, tools, or permissions"
                )
            schedule = tuple(execution.schedule)
            mode = _canonical_mode(condition.execution_mode)
            participation = condition.agent_participation
            designated = participation.get("agent_id") if mode == SINGLE_AGENT_MODE else None
            if mode == SINGLE_AGENT_MODE and (not isinstance(designated, str) or not schedule or any(x != designated for x in schedule)):
                raise ValueError("single_agent schedule must contain only its designated agent")
            if mode != SINGLE_AGENT_MODE and len(set(schedule)) < 2:
                raise ValueError(f"{mode} requires at least two scheduled agents")
            if condition.schedule.get("mode") == "designated_agent" and set(schedule) != {designated}:
                raise ValueError("designated_agent schedule must contain exactly the selected agent")
            if condition.schedule.get("mode") == "fixed" and schedule != tuple(condition.schedule["agent_ids"]):
                raise ValueError("execution factory schedule does not match the declared fixed schedule")
            task_inputs = _route_agent_inputs(case.agent_input().to_dict(), profile, set(schedule))
            if mode == SINGLE_AGENT_MODE and set(task_inputs) - {designated}:
                raise ValueError("single_agent task input may only be routed to the designated agent")
            for agent_id in task_inputs:
                expected_registry.get(agent_id)

            episode_result = execution.orchestrator.run_episode(
                trial.episode_id,
                schedule,
                agent_visible_inputs=task_inputs,
                communication_enabled=(mode not in {SINGLE_AGENT_MODE, NO_COMMUNICATION_MODE}),
            )
            policy = RecordingPolicy(**dict(case.recording_policy))
            episode = EpisodeRecord.from_episode_result(
                episode_result,
                policy=policy,
                task_id=case.task.task_id,
                task_version=case.task.version,
                scenario_id=case.task.scenario_id,
                execution_metadata={
                    "experiment_id": spec.experiment_id,
                    "condition_id": condition.condition_id,
                    "trial_id": trial.trial_id,
                    "seed": trial.seed,
                    "execution_mode": condition.execution_mode,
                    "condition_version": 1,
                    "participating_agent_ids": sorted(set(schedule)),
                    "executed_schedule": list(schedule),
                    "communication_policy": "disabled_by_condition" if mode in {SINGLE_AGENT_MODE, NO_COMMUNICATION_MODE} else "scenario_permissions",
                    "agent_input_fields": _route_field_names(profile),
                    "agent_input_sha256": {
                        agent_id: hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                        for agent_id, value in task_inputs.items()
                    },
                    "tool_permissions": {
                        agent_id: list(expected_registry.get(agent_id).tool_permissions)
                        for agent_id in sorted(set(schedule))
                    },
                    "actual_execution_config": {
                        "mode": condition.execution_mode,
                        "participating_agent_ids": sorted(set(schedule)),
                        "schedule": list(schedule),
                        "communication_policy": "disabled_by_condition" if mode in {SINGLE_AGENT_MODE, NO_COMMUNICATION_MODE} else "scenario_permissions",
                        "agent_input_fields": _route_field_names(profile),
                    },
                    "condition_overrides": {
                        "agent_participation": _thaw(condition.agent_participation),
                        "schedule": _thaw(condition.schedule),
                        "communication": _thaw(condition.communication),
                        "task_requirements": _thaw(condition.task_requirements),
                    },
                    "requested_execution_config": {
                        "experiment": _thaw(spec.execution_config),
                        "condition": _thaw(condition.execution_config),
                    },
                    "model_backend_reference": _thaw(condition.execution_config.get("model_config")),
                    "token_budget": condition.execution_config.get("token_budget", spec.execution_config.get("token_budget")),
                    "turn_budget": condition.execution_config.get("turn_budget", spec.execution_config.get("turn_budget")),
                    "seed_support": "recorded_only; current application path exposes no seed interface",
                    "scenario_config_path": str(self._scenario_path(condition)),
                    "scenario_id": json.loads(self._scenario_path(condition).read_text(encoding="utf-8")).get("scenario_id"),
                    "scenario_config_sha256": hashlib.sha256(self._scenario_path(condition).read_bytes()).hexdigest(),
                    "agent_prompt_sha256": {
                        agent.agent_id: hashlib.sha256(agent.system_prompt.encode("utf-8")).hexdigest()
                        for agent in expected_registry.list_agents()
                    },
                    "task_fixture_ref": case.fixture_ref,
                    "task_fixture_id": case.fixture.get("fixture_id"),
                    "task_variant_id": case.variant_id or case.task.metadata.get("variant_id"),
                    "base_task_id": case.base_task_id,
                    "task_fixture_sha256": hashlib.sha256(
                        json.dumps(_thaw(case.fixture), ensure_ascii=False, allow_nan=False,
                                   sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest(),
                },
            )
            episode_path = episode_recorder.record_episode(episode)
            evaluation = self.evaluation_engine.evaluate(
                replace(case.task, success_conditions=tuple(
                    item for item in case.task.success_conditions
                    if item.condition_id in set(profile["success_condition_ids"])
                )),
                episode,
                evaluated_at=_parse_time(episode.ended_at) or datetime.now(timezone.utc),
            )
            metrics = compute_episode_metrics(episode, evaluation)
            status = _trial_status(episode, evaluation)
            manifest = _execution_manifest(
                self, spec, condition, case, trial, execution, episode, evaluation, started,
            )
            manifest_path = self.recorder.record_manifest(experiment_directory, manifest)
            final = TrialResult(
                trial=trial,
                status=status,
                started_at=started,
                completed_at=_now(),
                evaluation_status=evaluation.status.value,
                episode_record_path=episode_path.relative_to(episode_recorder.output_dir.parent).as_posix(),
                evaluation_result_path=f"trials/{trial.trial_id}/evaluation_result.json",
                metrics=tuple(metric.to_dict() for metric in metrics),
                failure=episode.failure,
                manifest_path=manifest_path.relative_to(experiment_directory).as_posix(),
            )
            return final, evaluation
        except InfrastructureBlockedError as exc:
            return TrialResult(
                trial=trial, status=TrialStatus.BLOCKED, started_at=started,
                completed_at=_now(), failure={"error_type": type(exc).__name__, "message": str(exc)},
            ), None
        except Exception as exc:
            return TrialResult(
                trial=trial,
                status=TrialStatus.ERROR,
                started_at=started,
                completed_at=_now(),
                evaluation_status=evaluation.status.value if evaluation is not None else None,
                episode_record_path=(
                    episode_path.relative_to(episode_recorder.output_dir.parent).as_posix()
                    if episode_path is not None else None
                ),
                evaluation_result_path=(
                    f"trials/{trial.trial_id}/evaluation_result.json" if evaluation is not None else None
                ),
                metrics=tuple(metric.to_dict() for metric in metrics),
                failure={"error_type": type(exc).__name__, "message": str(exc)},
            ), evaluation

    def _preflight_executions(self, spec: ExperimentSpec, cases: Sequence[TaskCase]) -> dict[str, TrialExecution | Exception]:
        """Resolve real factory output for every trial and reject mismatched B/C before execution."""
        executions: dict[str, TrialExecution | Exception] = {}
        signatures: dict[tuple[str, int, str], dict] = {}
        for condition in spec.conditions:
            for case in cases:
                for repetition in range(1, spec.repetitions + 1):
                    trial = _trial_spec(spec, condition, case, repetition)
                    try:
                        execution = self.execution_factory(condition, trial)
                        if not isinstance(execution, TrialExecution):
                            raise TypeError("execution_factory must return TrialExecution")
                        if not isinstance(execution.orchestrator, EpisodeOrchestrator):
                            raise TypeError("TrialExecution.orchestrator must be an EpisodeOrchestrator")
                        signature = _preflight_signature(self, condition, case, trial, execution)
                    except Exception as exc:
                        executions[trial.trial_id] = exc
                        continue
                    executions[trial.trial_id] = execution
                    mode = _canonical_mode(condition.execution_mode)
                    if mode in {NO_COMMUNICATION_MODE, PERMISSIONED_MODE}:
                        signatures[(case.task.task_id, repetition, mode)] = signature
        modes = {_canonical_mode(item.execution_mode) for item in spec.conditions}
        if {NO_COMMUNICATION_MODE, PERMISSIONED_MODE} <= modes:
            for case in cases:
                for repetition in range(1, spec.repetitions + 1):
                    left_condition = next(item for item in spec.conditions
                        if _canonical_mode(item.execution_mode) == NO_COMMUNICATION_MODE)
                    right_condition = next(item for item in spec.conditions
                        if _canonical_mode(item.execution_mode) == PERMISSIONED_MODE)
                    left_trial = _trial_spec(spec, left_condition, case, repetition)
                    right_trial = _trial_spec(spec, right_condition, case, repetition)
                    left_prepared = executions[left_trial.trial_id]
                    right_prepared = executions[right_trial.trial_id]
                    if not isinstance(left_prepared, TrialExecution) or not isinstance(right_prepared, TrialExecution):
                        reason = InfrastructureBlockedError("paired configuration could not be fully preflighted; neither condition executed")
                        if isinstance(left_prepared, TrialExecution):
                            executions[left_trial.trial_id] = reason
                        if isinstance(right_prepared, TrialExecution):
                            executions[right_trial.trial_id] = reason
                        continue
                    left = signatures[(case.task.task_id, repetition, NO_COMMUNICATION_MODE)]
                    right = signatures[(case.task.task_id, repetition, PERMISSIONED_MODE)]
                    if left != right:
                        differing = sorted(key for key in left if left.get(key) != right.get(key))
                        raise ValueError(
                            "actual paired execution configuration differs before execution: "
                            + ", ".join(differing)
                        )
        return executions

    def _persist_comparisons(
        self, spec: ExperimentSpec, cases: Sequence[TaskCase], results: Sequence[TrialResult], directory: Path,
    ) -> dict[str, dict]:
        by_identity = {(item.trial.condition_id, item.trial.task_case_id, item.trial.repetition_index): item
                       for item in results}
        conditions = { _canonical_mode(item.execution_mode): item for item in spec.conditions }
        if not {NO_COMMUNICATION_MODE, PERMISSIONED_MODE} <= set(conditions):
            return {}
        reports = {}
        for case in cases:
            for repetition in range(1, spec.repetitions + 1):
                left_condition, right_condition = conditions[NO_COMMUNICATION_MODE], conditions[PERMISSIONED_MODE]
                left_result = by_identity.get((left_condition.condition_id, case.task.task_id, repetition))
                right_result = by_identity.get((right_condition.condition_id, case.task.task_id, repetition))
                left_trial = left_result.trial if left_result else _trial_spec(
                    spec, left_condition, case, repetition)
                right_trial = right_result.trial if right_result else _trial_spec(
                    spec, right_condition, case, repetition)
                left_manifest = self.recorder.load_manifest(directory / left_result.manifest_path) \
                    if left_result and left_result.manifest_path else ExecutionManifest(
                        f"manifest-{left_trial.trial_id}", spec.experiment_id, left_trial.trial_id,
                        left_trial.episode_id, _now(), {})
                right_manifest = self.recorder.load_manifest(directory / right_result.manifest_path) \
                    if right_result and right_result.manifest_path else ExecutionManifest(
                        f"manifest-{right_trial.trial_id}", spec.experiment_id, right_trial.trial_id,
                        right_trial.episode_id, _now(), {})
                refs = tuple(path for result in (left_result, right_result) if result
                             for path in (result.manifest_path, result.episode_record_path,
                                          result.evaluation_result_path) if path)
                evidence_complete = all(_persisted_trial_evidence(self.recorder, directory, result)
                                        for result in (left_result, right_result))
                report = compare_manifests(left_manifest, right_manifest, evidence_refs=refs,
                                           evidence_complete=evidence_complete)
                path = self.recorder.record_comparison(directory, report)
                reports[f"{case.task.task_id}/{repetition}"] = {
                    "status": report.status,
                    "comparison_path": path.relative_to(directory).as_posix(),
                    "unexpected_differences": list(report.unexpected_differences),
                }
        return reports

    @staticmethod
    def _scenario_registry(condition: ExperimentCondition) -> AgentRegistry:
        path = ExperimentRunner._scenario_path(condition)
        try:
            return AgentRegistry.from_scenario(path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot load condition scenario {path}: {exc}") from exc

    @staticmethod
    def _scenario_path(condition: ExperimentCondition) -> Path:
        scenario = condition.execution_config.get("scenario_config")
        if not isinstance(scenario, str) or not scenario.strip():
            raise ValueError("supported conditions require execution_config.scenario_config")
        path = Path(scenario)
        if not path.is_absolute():
            path = Path.cwd() / path
        return path.resolve()


def _trial_spec(spec: ExperimentSpec, condition: ExperimentCondition, case: TaskCase, repetition: int) -> TrialSpec:
    identity = f"{spec.experiment_id}\0{condition.condition_id}\0{case.task.task_id}\0{repetition}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    paired_modes = {_canonical_mode(item.execution_mode) for item in spec.conditions}
    mode = _canonical_mode(condition.execution_mode)
    paired_group = condition.seed_group or "communication_ablation"
    if mode in {NO_COMMUNICATION_MODE, PERMISSIONED_MODE} and {NO_COMMUNICATION_MODE, PERMISSIONED_MODE} <= paired_modes:
        seed_material = f"{spec.base_seed}\0{spec.experiment_id}\0{case.task.task_id}\0{repetition}\0{paired_group}"
    else:
        seed_material = f"{spec.base_seed}\0{identity}"
    seed = int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:4], "big")
    return TrialSpec(
        spec.experiment_id, condition.condition_id, case.task.task_id, repetition,
        f"trial-{digest[:24]}", f"episode-{digest[:32]}", seed,
        {"experiment": _thaw(spec.execution_config), "condition": _thaw(condition.execution_config)},
    )


def _preflight_signature(runner: ExperimentRunner, condition: ExperimentCondition, case: TaskCase,
                         trial: TrialSpec, execution: TrialExecution) -> dict:
    mode = _canonical_mode(condition.execution_mode)
    expected_registry = runner._scenario_registry(condition)
    actual_registry = execution.orchestrator.agent_registry
    if actual_registry.list_agents() != expected_registry.list_agents():
        raise ValueError("execution factory changed scenario agent identities, prompts, tools, or permissions")
    board_registry = getattr(execution.orchestrator.message_board, "_registry", None)
    if not isinstance(board_registry, AgentRegistry) or board_registry.list_agents() != expected_registry.list_agents():
        raise ValueError("execution factory message board does not use the declared scenario permissions")
    schedule = tuple(execution.schedule)
    if not schedule or any(not isinstance(item, str) for item in schedule):
        raise ValueError("execution factory must return a non-empty agent schedule")
    if condition.schedule.get("mode") == "fixed" and schedule != tuple(condition.schedule["agent_ids"]):
        raise ValueError("execution factory schedule does not match the declared fixed schedule")
    if mode == SINGLE_AGENT_MODE:
        selected = condition.agent_participation.get("agent_id")
        if not selected or any(agent_id != selected for agent_id in schedule):
            raise ValueError("single_agent schedule must contain only its designated agent")
    elif len(set(schedule)) < 2:
        raise ValueError(f"{mode} requires at least two scheduled agents")
    profile = runner._task_profile(case, condition)
    public_input = case.agent_input().to_dict()
    inputs = _route_agent_inputs(public_input, profile, set(schedule))
    route_hashes = {
        agent_id: hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        for agent_id, value in inputs.items()
    }
    agents = [
        {"id": agent.agent_id, "name": agent.name, "kind": agent.agent_kind.value,
         "prompt_sha256": hashlib.sha256(agent.system_prompt.encode("utf-8")).hexdigest(),
         "tool_permissions": list(agent.tool_permissions),
         "communication_permissions": agent.communication_permissions.to_dict()}
        for agent in actual_registry.list_agents() if agent.agent_id in set(schedule)
    ]
    runtime = execution.orchestrator.runtime
    environment = execution.orchestrator.environment
    integrity = _validate_declared_runtime_config(condition, trial, runtime, environment)
    generation = getattr(runtime, "generation_config", None)
    generation_config = ({"max_new_tokens": generation.max_new_tokens}
                         if generation is not None and hasattr(generation, "max_new_tokens") else None)
    env_config = getattr(environment, "configuration_metadata", None)
    if callable(env_config):
        env_config = env_config()
    backend_config = runtime.backend_configuration
    if backend_config is None:
        backend_name = str(runtime.backend_metadata.get("backend", "unknown"))
        backend_type = getattr(runtime, "_backend", None)
        backend_module = type(backend_type).__module__ if backend_type is not None else ""
        availability = "not_applicable" if backend_module.startswith("test") or "script" in backend_name.lower() else "unavailable"
        backend_config = {"availability": availability, "backend_type": backend_name}
    return {
        "task": _task_manifest_section(runner, case, condition),
        "scenario": {"config_ref": str(runner._scenario_path(condition)),
                     "config_sha256": hashlib.sha256(runner._scenario_path(condition).read_bytes()).hexdigest()},
        "agents": agents,
        "information": {"field_names": _route_field_names(profile), "value_sha256": route_hashes},
        "schedule": {"agent_ids": list(schedule), "max_schedule_length": execution.orchestrator.max_schedule_length},
        "model": {"backend": runtime.backend_metadata, "backend_configuration": backend_config,
                  "device_backend_requested": runtime.device_backend, "generation": generation_config,
                  "requested_model_config": {
                      "experiment": _config_reference(trial.execution_config.get("experiment", {}).get("model_config")),
                      "condition": _config_reference(condition.execution_config.get("model_config")),
                  }},
        "environment": {"configuration": env_config if isinstance(env_config, Mapping) else
                        {"availability": "unavailable", "environment_type": type(environment).__name__}},
        "budgets": _budget_section(condition, trial, execution),
        "recording_policy": _thaw(case.recording_policy),
        "integrity": integrity,
        "seed": {"value": trial.seed, "paired_seed": condition.seed_group or "communication_ablation",
                 "application": "not_applied; execution interfaces expose no seed parameter"},
    }


def _task_manifest_section(runner: ExperimentRunner, case: TaskCase, condition: ExperimentCondition) -> dict:
    profile = runner._task_profile(case, condition)
    fixture_hash = hashlib.sha256(json.dumps(_thaw(case.fixture), ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    objective = {"description": case.task.description, "metadata": _thaw(case.task.metadata)}
    objective_hash = hashlib.sha256(json.dumps(objective, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    selected = set(profile["success_condition_ids"])
    primary_conditions = [{"condition_id": item.condition_id, "verifier_id": item.verifier_id,
                           "required": item.required, "settings": _thaw(item.settings)}
                          for item in case.task.success_conditions if item.condition_id in selected]
    return {"id": case.task.task_id, "version": case.task.version, "case_id": case.task.task_id,
            "variant_id": case.variant_id or case.task.metadata.get("variant_id"),
            "fixture_ref": case.fixture_ref,
            "fixture_sha256": fixture_hash, "suite_schema_version": runner.suite.schema_version,
            "objective_sha256": objective_hash, "primary_verifier_ids": list(profile["success_condition_ids"]),
            "primary_conditions": primary_conditions}


def _budget_section(condition: ExperimentCondition, trial: TrialSpec,
                    execution: TrialExecution) -> dict:
    experiment_config = trial.execution_config.get("experiment", {})
    condition_config = trial.execution_config.get("condition", {})
    token_budget = condition_config.get("token_budget", experiment_config.get("token_budget"))
    generation = getattr(execution.orchestrator.runtime, "generation_config", None)
    per_request = getattr(generation, "max_new_tokens", None)
    max_turns = condition_config.get("turn_budget")
    if max_turns is None:
        max_turns = experiment_config.get("turn_budget")
    return {"configured": {"turn_limit": max_turns, "total_token_limit": token_budget,
                           "max_new_tokens_per_request": per_request},
            "enforced": {"scheduled_action_count": len(execution.schedule),
                         "orchestrator_schedule_length_ceiling": execution.orchestrator.max_schedule_length,
                         "declared_turn_limit_enforced": False,
                         "max_new_tokens_per_request": per_request,
                         "total_token_limit": False, "total_model_call_limit": False},
            "usage": {"status": "captured_after_execution"},
            "unsupported": ["total_token_limit", "total_model_call_limit", "tool_execution_latency"]}


def _validate_declared_runtime_config(condition: ExperimentCondition, trial: TrialSpec, runtime, environment) -> dict:
    requested_backend = condition.execution_config.get("backend")
    if requested_backend is None:
        requested_backend = trial.execution_config.get("experiment", {}).get("backend")
    actual = runtime.backend_metadata
    actual_backend = str(actual.get("backend", "")).lower()
    actual_model = str(actual.get("model_name", "")).lower()
    if isinstance(requested_backend, str):
        requested = requested_backend.lower()
        if requested in {"scripted", "fake", "test"} and "backend" not in actual_backend:
            raise ValueError(f"declared {requested_backend} backend does not match actual backend {actual_backend!r}")
        qwen3_model_markers = {
            "qwen3": "qwen3",
            "qwen3-0.6b": "qwen3-0.6b",
            "qwen3-4b": "qwen3-4b",
        }
        expected_model_marker = qwen3_model_markers.get(requested)
        if expected_model_marker is not None and expected_model_marker not in actual_model:
            raise ValueError(f"declared {requested_backend} backend does not match actual model "
                             f"{actual.get('model_name')!r}")
    requested_generation = condition.execution_config.get("generation_config")
    if requested_generation is None:
        requested_generation = trial.execution_config.get("experiment", {}).get("generation_config")
    generation = getattr(runtime, "generation_config", None)
    if isinstance(requested_generation, Mapping) and generation is not None:
        for key, expected in requested_generation.items():
            if key == "max_new_tokens" and expected != generation.max_new_tokens:
                raise ValueError("actual generation configuration does not match the declared max_new_tokens")
    requested_model_config = condition.execution_config.get("model_config")
    if requested_model_config is None:
        requested_model_config = trial.execution_config.get("experiment", {}).get("model_config")
    actual_config = runtime.backend_configuration
    actual_config = actual_config if isinstance(actual_config, Mapping) else {}
    model_config_check = "not_declared"
    if isinstance(requested_model_config, str):
        expected_path = Path(requested_model_config)
        if not expected_path.is_absolute():
            expected_path = Path.cwd() / expected_path
        if not expected_path.is_file():
            raise ValueError(f"declared model configuration does not exist: {requested_model_config}")
        actual_ref = actual_config.get("configuration_ref")
        if not isinstance(actual_ref, str) or Path(actual_ref).resolve() != expected_path.resolve():
            raise ValueError("actual backend did not load the declared model configuration")
        model_config_check = "matched"
    elif isinstance(requested_model_config, Mapping):
        actual_values = actual_config.get("configuration")
        if not isinstance(actual_values, Mapping):
            if requested_model_config:
                raise ValueError("declared model configuration cannot be verified against the actual backend")
            model_config_check = "matched"
        else:
            changed = [key for key, value in requested_model_config.items() if actual_values.get(key) != value]
            if changed:
                raise ValueError("actual model configuration differs in: " + ", ".join(sorted(changed)))
            model_config_check = "matched"
    requested_environment_config = condition.execution_config.get("environment_config")
    if requested_environment_config is None:
        requested_environment_config = trial.execution_config.get("experiment", {}).get("environment_config")
    actual_environment = getattr(environment, "configuration_metadata", None)
    if callable(actual_environment):
        actual_environment = actual_environment()
    actual_environment = actual_environment if isinstance(actual_environment, Mapping) else {}
    environment_config_check = "not_declared"
    if isinstance(requested_environment_config, str):
        expected_path = Path(requested_environment_config)
        if not expected_path.is_absolute():
            expected_path = Path.cwd() / expected_path
        actual_ref = actual_environment.get("portal_config_ref")
        if not expected_path.is_file() or not isinstance(actual_ref, str) or Path(actual_ref).resolve() != expected_path.resolve():
            raise ValueError("actual environment did not load the declared environment configuration")
        environment_config_check = "matched"
    elif isinstance(requested_environment_config, Mapping):
        expected_hash = _hash_json(requested_environment_config)
        if actual_environment.get("portal_config_sha256") != expected_hash:
            raise ValueError("actual environment configuration does not match the declared configuration")
        environment_config_check = "matched"
    return {"declared_backend": requested_backend or "unavailable",
            "observed_backend": actual.get("backend"),
            "observed_model": actual.get("model_name"),
            "backend_check": "matched" if requested_backend is not None else "not_declared",
            "generation_check": "matched" if isinstance(requested_generation, Mapping) else "not_declared",
            "model_config_check": model_config_check,
            "environment_config_check": environment_config_check}


def _execution_manifest(runner: ExperimentRunner, spec: ExperimentSpec, condition: ExperimentCondition, case: TaskCase,
                        trial: TrialSpec, execution: TrialExecution, episode: EpisodeRecord,
                        evaluation: EvaluationResult, started: str) -> ExecutionManifest:
    base = _preflight_signature(runner, condition, case, trial, execution)
    calls = [turn.model_call for turn in episode.turns if turn.model_call is not None]
    input_values = [call.get("input_tokens") for call in calls]
    output_values = [call.get("output_tokens") for call in calls]
    latencies = [call.get("latency_seconds") for call in calls]
    usage = {
        "model_request_count": len(calls),
        "input_tokens": _sum_known(input_values), "output_tokens": _sum_known(output_values),
        "generation_latency_seconds": _sum_known(latencies),
        "episode_wall_seconds": _elapsed_seconds(episode.started_at, episode.ended_at),
        "tool_execution_latency": {"availability": "unavailable"},
    }
    base["budgets"]["usage"] = usage
    base["model"]["observed_calls"] = {
        "backends": sorted({str(call.get("backend")) for call in calls if call.get("backend")}),
        "models": sorted({str(call.get("model_name")) for call in calls if call.get("model_name")}),
        "devices": sorted({str(call.get("device")) for call in calls if call.get("device")}),
    }
    base["seed"]["application"] = "not_applied; recorded for the trial only"
    environment_metadata = episode.environment_metadata or {}
    base["environment"]["initial_state"] = {
        "sha256": environment_metadata.get("initial_state_sha256"),
        "capture": environment_metadata.get("initial_state_capture", "unavailable"),
    }
    provenance = _provenance()
    base.update({
        "experiment": {"id": spec.experiment_id, "name": spec.name, "schema_version": spec.schema_version,
                       "spec_sha256": hashlib.sha256(json.dumps(spec.to_dict(), ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")).hexdigest(), "created_at": spec.created_at},
        "trial": {"id": trial.trial_id, "episode_id": trial.episode_id,
                  "repetition_index": trial.repetition_index, "started_at": started,
                  "completed_at": _now(), "seed": trial.seed},
        "condition": {"id": condition.condition_id, "type": condition.execution_mode,
                      "configuration_sha256": _hash_json(condition.to_dict()),
                      "communication": _thaw(condition.communication),
                      "overrides": {"experiment_spec_ref": "experiment_spec.json",
                                    "execution_config_sha256": _hash_json(_thaw(condition.execution_config)),
                                    "participation": _thaw(condition.agent_participation),
                                    "schedule": _thaw(condition.schedule)}},
        "communication": {"policy": episode.execution_metadata.get("communication_policy"),
                          "delivered_messages": sum(message.outcome == "received"
                              for turn in episode.turns for message in turn.messages),
                          "blocked_messages": sum(message.outcome == "rejected"
                              for turn in episode.turns for message in turn.messages)},
        "actual": {"status": episode.status, "evaluation_status": evaluation.status.value,
                   "participating_agent_ids": episode.execution_metadata.get("participating_agent_ids"),
                   "schedule": episode.execution_metadata.get("executed_schedule"),
                   "input_field_names": episode.execution_metadata.get("agent_input_fields"),
                   "input_sha256": episode.execution_metadata.get("agent_input_sha256"),
                   "tool_permissions": episode.execution_metadata.get("tool_permissions"),
                   "device_ids": episode.execution_metadata.get("devices"),
                   "initial_state_capture": base["environment"]["initial_state"]["capture"]},
        "provenance": provenance,
    })
    # Seed value is repeated at the trial root for direct inspection; prompt text and fixture values are absent.
    manifest_id = f"manifest-{trial.trial_id}"
    return ExecutionManifest(manifest_id, spec.experiment_id, trial.trial_id, trial.episode_id,
                             _now(), base)


def _hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()


def _config_reference(value: Any) -> dict | None:
    if value is None:
        return None
    if isinstance(value, str):
        return {"ref": value}
    return {"sha256": _hash_json(_thaw(value))}


def _persisted_trial_evidence(recorder: ExperimentRecorder, directory: Path,
                              result: TrialResult | None) -> bool:
    if result is None or not result.manifest_path or not result.episode_record_path or not result.evaluation_result_path:
        return False
    try:
        manifest = recorder.load_manifest(directory / result.manifest_path)
        episode = TrajectoryRecorder(directory / "episodes").load_episode(result.trial.episode_id)
        evaluation = recorder.load_evaluation(directory / result.evaluation_result_path)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    metadata = episode.execution_metadata
    sections = _thaw(manifest.sections)
    actual = sections.get("actual", {})
    expected_inputs = sections.get("information", {})
    expected_tool_permissions = {item["id"]: item["tool_permissions"]
                                 for item in sections.get("agents", ())}
    observed_calls = [turn.model_call for turn in episode.turns if turn.model_call is not None]
    call_values = {
        "backends": sorted({str(call.get("backend")) for call in observed_calls if call.get("backend")}),
        "models": sorted({str(call.get("model_name")) for call in observed_calls if call.get("model_name")}),
        "devices": sorted({str(call.get("device")) for call in observed_calls if call.get("device")}),
    }
    return (manifest.trial_id == result.trial.trial_id
            and episode.episode_id == result.trial.episode_id
            and episode.task_id == result.trial.task_case_id
            and sections.get("task", {}).get("version") == episode.task_version
            and actual.get("participating_agent_ids") == _thaw(metadata.get("participating_agent_ids", ()))
            and actual.get("schedule") == _thaw(metadata.get("executed_schedule", ()))
            and expected_inputs.get("field_names") == _thaw(metadata.get("agent_input_fields", {}))
            and expected_inputs.get("value_sha256") == _thaw(metadata.get("agent_input_sha256", {}))
            and expected_tool_permissions == _thaw(metadata.get("tool_permissions", {}))
            and sections.get("communication", {}).get("policy") == metadata.get("communication_policy")
            and sections.get("model", {}).get("observed_calls") == call_values
            and sections.get("environment", {}).get("initial_state", {}).get("sha256") ==
                (episode.environment_metadata or {}).get("initial_state_sha256")
            and evaluation.episode_id == result.trial.episode_id
            and evaluation.status.value == result.evaluation_status)


def _sum_known(values: Sequence[Any]) -> dict:
    known = [float(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return {"value": sum(known) if known else None, "known_count": len(known),
            "missing_count": len(values) - len(known),
            "availability": "available" if known and len(known) == len(values) else
                            "partial" if known else "unavailable"}


def _elapsed_seconds(started: str | None, ended: str | None) -> dict:
    left, right = _parse_time(started), _parse_time(ended)
    return {"value": (right - left).total_seconds() if left and right else None,
            "availability": "available" if left and right else "unavailable"}


def _provenance() -> dict:
    root = Path(__file__).resolve().parents[1]
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(root), *args], check=True,
                capture_output=True, text=True, timeout=2).stdout.strip()
        except Exception:
            return None
    package_versions = {}
    for package in ("jax", "flax", "numpy", "pytest"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    dirty = git("status", "--porcelain")
    return {"python_version": sys.version.split()[0], "platform": platform.platform(),
            "packages": package_versions, "git_commit": git("rev-parse", "HEAD"),
            "git_worktree": "unavailable" if dirty is None else "dirty" if dirty else "clean"}


def _canonical_mode(mode: str) -> str:
    return PERMISSIONED_MODE if mode == LEGACY_PERMISSIONED_MODE else mode


def _route_field_names(profile: Mapping) -> dict[str, list[str]]:
    routes = profile.get("agent_inputs", {})
    if not isinstance(routes, Mapping):
        raise ValueError("condition profile agent_inputs must map agent IDs to public field lists")
    return {str(agent_id): list(fields) for agent_id, fields in routes.items()}


def _route_agent_inputs(public_input: Mapping, profile: Mapping, scheduled_agents: set[str]) -> dict[str, dict]:
    routes = profile.get("agent_inputs", {})
    if not isinstance(routes, Mapping):
        raise ValueError("condition profile agent_inputs must map agent IDs to public field lists")
    result: dict[str, dict] = {}
    for agent_id, fields in routes.items():
        if agent_id not in scheduled_agents:
            raise ValueError(f"condition input route targets unscheduled agent {agent_id!r}")
        if not isinstance(fields, (list, tuple)) or not fields or any(not isinstance(key, str) or not key for key in fields):
            raise ValueError(f"condition input route for {agent_id!r} must list explicit public field names")
        if len(fields) != len(set(fields)):
            raise ValueError(f"condition input route for {agent_id!r} contains duplicate fields")
        missing = set(fields) - set(public_input)
        if missing:
            raise ValueError(f"condition input route for {agent_id!r} references unknown public fields: {sorted(missing)}")
        result[agent_id] = {key: public_input[key] for key in fields}
    return result


def _trial_status(episode: EpisodeRecord, evaluation: EvaluationResult) -> TrialStatus:
    from evaluation.failures import FailureCategory, classify_failures
    classified = classify_failures(episode)
    if any(item.infrastructure_error for item in classified):
        return TrialStatus.BLOCKED
    if evaluation.status is EvaluationStatus.ERROR:
        return TrialStatus.ERROR
    if evaluation.status is EvaluationStatus.INCONCLUSIVE:
        return TrialStatus.INCONCLUSIVE
    if episode.status == "completed":
        # A completed run can still have a failed task verdict; this remains a completed trial.
        return TrialStatus.COMPLETED
    if any(item.infrastructure_error or item.category is FailureCategory.UNKNOWN for item in classified):
        return TrialStatus.BLOCKED
    return TrialStatus.FAILED


def _summaries(results: Sequence[TrialResult], planned_trials: int) -> dict[str, object]:
    groups: dict[tuple[str, str], list[TrialResult]] = defaultdict(list)
    for result in results:
        groups[(result.trial.condition_id, result.trial.task_case_id)].append(result)
    summaries: dict[str, object] = {
        "planned_trials": planned_trials,
        "attempted_trials": len(results),
        "status_counts": {status.value: sum(item.status is status for item in results) for status in TrialStatus},
        "groups": {},
    }
    grouped = summaries["groups"]
    assert isinstance(grouped, dict)
    for (condition_id, task_id), trials in sorted(groups.items()):
        evaluated = [item for item in trials if item.evaluation_status in {"passed", "failed"}]
        passed = sum(item.evaluation_status == "passed" for item in evaluated)
        summary: dict[str, object] = {
            "condition_id": condition_id,
            "task_case_id": task_id,
            "attempted": len(trials),
            "completed": sum(item.status is TrialStatus.COMPLETED for item in trials),
            "failed_execution": sum(item.status is TrialStatus.FAILED for item in trials),
            "passed": passed,
            "failed_task": sum(item.evaluation_status == "failed" for item in trials),
            "inconclusive": sum(item.status is TrialStatus.INCONCLUSIVE for item in trials),
            "blocked": sum(item.status is TrialStatus.BLOCKED for item in trials),
            "errors": sum(item.status is TrialStatus.ERROR for item in trials),
            "evaluable_denominator": len(evaluated),
            "attempted_denominator": len(trials),
            "success_rate_evaluable": passed / len(evaluated) if evaluated else None,
            "success_rate_attempted": passed / len(trials) if trials else None,
            "evaluation_status_counts": {
                status: sum(item.evaluation_status == status for item in trials)
                for status in ("passed", "failed", "inconclusive", "error")
            } | {"unavailable": sum(item.evaluation_status is None for item in trials)},
        }
        metric_values: dict[str, list[float]] = defaultdict(list)
        metric_definitions: dict[str, dict[str, str]] = {}
        metric_seen: dict[str, int] = defaultdict(int)
        for trial in trials:
            for raw in trial.metrics:
                metric_id = str(raw["metric_id"])
                metric_seen[metric_id] += 1
                metric_definitions[metric_id] = {"name": str(raw["name"]), "unit": str(raw["unit"])}
                if raw.get("value") is None:
                    continue
                metric_values[metric_id].append(float(raw["value"]))
        summary["numeric_metrics"] = {
            metric_id: {
                **metric_definitions[metric_id],
                "count": len(values),
                "trial_denominator": len(trials),
                "unavailable_trials": metric_seen[metric_id] - len(values),
                "trials_without_metric": len(trials) - metric_seen[metric_id],
                "mean": mean(values) if values else None,
                "median": median(values) if values else None,
                "minimum": min(values) if values else None,
                "maximum": max(values) if values else None,
            }
            for metric_id in sorted(metric_seen)
            for values in (metric_values.get(metric_id, []),)
        }
        grouped[f"{condition_id}/{task_id}"] = summary
    return summaries


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_time(value: str | None) -> datetime | None:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None
