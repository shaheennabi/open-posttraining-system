"""Sequential experiment coordination over existing episode and evaluation APIs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from typing import Callable, Mapping, Sequence

from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from evaluation.contracts import EvaluationResult, EvaluationStatus
from evaluation.engine import EvaluationEngine
from evaluation.experiment_recorder import ExperimentRecorder
from evaluation.experiments import (
    SUPPORTED_CONDITION_MODE,
    ExperimentCondition,
    ExperimentResult,
    ExperimentSpec,
    TrialResult,
    TrialSpec,
    TrialStatus,
)
from evaluation.metrics import Metric, compute_episode_metrics
from evaluation.recorder import TrajectoryRecorder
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
            if condition.execution_mode != SUPPORTED_CONDITION_MODE:
                raise ValueError(
                    f"unsupported execution condition {condition.execution_mode!r}; "
                    f"available: {SUPPORTED_CONDITION_MODE}"
                )
            if condition.agent_participation.get("mode") != "scenario_default":
                raise ValueError("agent participation overrides are unsupported; use scenario_default")
            if condition.communication.get("mode") != "scenario_default":
                raise ValueError("communication overrides are unsupported; use scenario_default")
            self._scenario_registry(condition)
        try:
            return tuple(self.suite.get(task_id) for task_id in spec.task_case_ids)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc

    def run(self, spec: ExperimentSpec) -> ExperimentResult:
        cases = self.validate(spec)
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
                    final, evaluation = self._run_trial(spec, condition, case, trial, started, episode_recorder)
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
        result = ExperimentResult(
            experiment_id=spec.experiment_id,
            status=("partial_with_errors" if len(results) < total and any(
                        item.status in {TrialStatus.FAILED, TrialStatus.BLOCKED, TrialStatus.ERROR} for item in results
                    ) else "partial" if len(results) < total else "completed_with_errors" if any(
                        item.status in {TrialStatus.FAILED, TrialStatus.BLOCKED, TrialStatus.ERROR} for item in results
                    ) else "completed"),
            trials=tuple(results),
            summaries=_summaries(results, total),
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
    ) -> tuple[TrialResult, EvaluationResult | None]:
        episode_path: Path | None = None
        evaluation: EvaluationResult | None = None
        metrics: tuple[Metric, ...] = ()
        try:
            projected = case.agent_input()
            agent_id = projected.data.get("source_agent_id") or condition.execution_config.get("task_input_agent_id")
            if not isinstance(agent_id, str) or not agent_id.strip():
                raise ValueError(
                    f"task {case.task.task_id!r} must define agent_visible.source_agent_id "
                    "or condition.execution_config.task_input_agent_id"
                )
            execution = self.execution_factory(condition, trial)
            if not isinstance(execution, TrialExecution):
                raise TypeError("execution_factory must return TrialExecution")
            if not isinstance(execution.orchestrator, EpisodeOrchestrator):
                raise TypeError("TrialExecution.orchestrator must be an EpisodeOrchestrator")
            expected_registry = self._scenario_registry(condition)
            if execution.orchestrator.agent_registry.list_agents() != expected_registry.list_agents():
                raise ValueError(
                    "execution factory changed scenario agent identities, prompts, tools, or permissions"
                )
            if agent_id not in execution.schedule:
                raise ValueError(f"task input agent {agent_id!r} is missing from the episode schedule")

            episode_result = execution.orchestrator.run_episode(
                trial.episode_id,
                execution.schedule,
                agent_visible_inputs={agent_id: projected.to_dict()},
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
                    "seed_support": "recorded_only; current application path exposes no seed interface",
                    "scenario_config_path": str(self._scenario_path(condition)),
                    "scenario_config_sha256": hashlib.sha256(self._scenario_path(condition).read_bytes()).hexdigest(),
                    "agent_prompt_sha256": {
                        agent.agent_id: hashlib.sha256(agent.system_prompt.encode("utf-8")).hexdigest()
                        for agent in expected_registry.list_agents()
                    },
                    "task_fixture_ref": case.fixture_ref,
                    "task_fixture_id": case.fixture.get("fixture_id"),
                    "task_fixture_sha256": hashlib.sha256(
                        json.dumps(_thaw(case.fixture), ensure_ascii=False, allow_nan=False,
                                   sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest(),
                },
            )
            episode_path = episode_recorder.record_episode(episode)
            evaluation = self.evaluation_engine.evaluate(
                case.task,
                episode,
                evaluated_at=_parse_time(episode.ended_at) or datetime.now(timezone.utc),
            )
            metrics = compute_episode_metrics(episode, evaluation)
            status = _trial_status(episode, evaluation)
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
    seed_material = f"{spec.base_seed}\0{identity}"
    seed = int.from_bytes(hashlib.sha256(seed_material.encode("utf-8")).digest()[:4], "big")
    return TrialSpec(
        spec.experiment_id, condition.condition_id, case.task.task_id, repetition,
        f"trial-{digest[:24]}", f"episode-{digest[:32]}", seed,
        {"experiment": _thaw(spec.execution_config), "condition": _thaw(condition.execution_config)},
    )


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
