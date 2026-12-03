"""Atomic JSON persistence for experiment specifications and results."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from evaluation.contracts import EvaluationResult
from evaluation.experiments import ExperimentResult, ExperimentSpec, TrialResult, TrialStatus
from evaluation.reproducibility import ComparisonReport, ExecutionManifest
from evaluation.trajectory import EpisodeRecord


class ExperimentRecorder:
    """Write a new experiment directory and atomically publish its JSON records."""

    def __init__(self, output_root: str | Path) -> None:
        self.output_root = Path(output_root)

    def create(self, spec: ExperimentSpec) -> Path:
        directory = self.output_root / spec.experiment_id
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(f"experiment output already exists: {directory}") from exc
        (directory / "trials").mkdir()
        (directory / "episodes").mkdir()
        (directory / "manifests").mkdir()
        (directory / "comparisons").mkdir()
        self._write(directory / "experiment_spec.json", spec.to_dict(), replace=False)
        return directory

    def record_trial(self, directory: Path, result: TrialResult) -> Path:
        path = directory / "trials" / result.trial.trial_id / "trial_result.json"
        if not path.exists():
            if result.status is not TrialStatus.PENDING:
                raise ValueError("a new trial record must start in pending state")
            self._write(path, result.to_dict(), replace=False)
            return path

        previous = self.load_trial(path)
        if previous.trial != result.trial:
            raise FileExistsError(f"trial ID {result.trial.trial_id!r} already belongs to another trial")
        transitions = {
            TrialStatus.PENDING: {TrialStatus.RUNNING},
            TrialStatus.RUNNING: {
                TrialStatus.COMPLETED, TrialStatus.FAILED, TrialStatus.INCONCLUSIVE,
                TrialStatus.BLOCKED, TrialStatus.ERROR,
            },
        }
        if result.status not in transitions.get(previous.status, set()):
            raise FileExistsError(
                f"trial {result.trial.trial_id!r} cannot transition from "
                f"{previous.status.value} to {result.status.value}"
            )
        self._write(path, result.to_dict(), replace=True)
        return path

    def record_evaluation(self, directory: Path, trial_id: str, result: EvaluationResult) -> Path:
        trial_path = directory / "trials" / trial_id / "trial_result.json"
        trial = self.load_trial(trial_path)
        if trial.status is not TrialStatus.RUNNING:
            raise ValueError("evaluation results can be recorded only while the trial is running")
        if result.episode_id != trial.trial.episode_id:
            raise ValueError("evaluation episode_id does not match its trial")
        path = directory / "trials" / trial_id / "evaluation_result.json"
        self._write(path, {"schema_version": 1, "evaluation_result": result.to_dict()}, replace=False)
        return path

    def record_manifest(self, directory: Path, manifest: ExecutionManifest) -> Path:
        path = directory / "manifests" / f"{manifest.trial_id}.json"
        self._write(path, manifest.to_dict(), replace=False)
        return path

    def record_comparison(self, directory: Path, report: ComparisonReport) -> Path:
        path = directory / "comparisons" / f"{report.comparison_id}.json"
        self._write(path, report.to_dict(), replace=False)
        return path

    @staticmethod
    def load_manifest(path: str | Path) -> ExecutionManifest:
        with Path(path).open("r", encoding="utf-8") as source:
            data = json.load(source)
        if not isinstance(data, dict) or isinstance(data.get("schema_version"), bool) or data.get("schema_version") != 1:
            raise ValueError("unsupported execution manifest schema_version")
        return ExecutionManifest.from_dict(data)

    @staticmethod
    def load_comparison(path: str | Path) -> ComparisonReport:
        with Path(path).open("r", encoding="utf-8") as source:
            data = json.load(source)
        if not isinstance(data, dict) or isinstance(data.get("schema_version"), bool) or data.get("schema_version") != 1:
            raise ValueError("unsupported comparison manifest schema_version")
        return ComparisonReport.from_dict(data)

    def finish(self, directory: Path, result: ExperimentResult) -> Path:
        spec = self.load_spec(directory / "experiment_spec.json")
        if result.experiment_id != spec.experiment_id or directory.name != spec.experiment_id:
            raise ValueError("experiment result ID does not match its directory and specification")
        planned = len(spec.task_case_ids) * len(spec.conditions) * spec.repetitions
        if result.status in {"completed", "completed_with_errors"} and len(result.trials) != planned:
            raise ValueError("a complete experiment result must include every planned trial")
        if any(item.status in {TrialStatus.PENDING, TrialStatus.RUNNING} for item in result.trials):
            raise ValueError("experiment results cannot finalize pending or running trial rows")
        if result.summaries.get("attempted_trials") != len(result.trials):
            raise ValueError("experiment attempted_trials summary does not match persisted trial rows")
        condition_ids = {item.condition_id for item in spec.conditions}
        task_ids = set(spec.task_case_ids)
        for item in result.trials:
            trial = item.trial
            if (trial.experiment_id != spec.experiment_id or trial.condition_id not in condition_ids
                    or trial.task_case_id not in task_ids or trial.repetition_index > spec.repetitions):
                raise ValueError(f"trial {trial.trial_id!r} does not match its experiment specification")
            trial_path = directory / "trials" / item.trial.trial_id / "trial_result.json"
            if self.load_trial(trial_path) != item:
                raise ValueError(f"trial {item.trial.trial_id!r} differs from its persisted result")
            if item.episode_record_path is not None:
                episode_path = _referenced_path(directory, item.episode_record_path)
                with episode_path.open("r", encoding="utf-8") as source:
                    episode = EpisodeRecord.from_dict(json.load(source))
                if episode.episode_id != trial.episode_id:
                    raise ValueError(f"episode reference for trial {trial.trial_id!r} has a different ID")
            if item.manifest_path is not None:
                manifest = self.load_manifest(_referenced_path(directory, item.manifest_path))
                if manifest.trial_id != trial.trial_id or manifest.episode_id != trial.episode_id:
                    raise ValueError(f"manifest reference for trial {trial.trial_id!r} has different IDs")
            if item.evaluation_result_path is not None:
                evaluation_path = _referenced_path(directory, item.evaluation_result_path)
                evaluation = self.load_evaluation(evaluation_path)
                if evaluation.episode_id != trial.episode_id or evaluation.status.value != item.evaluation_status:
                    raise ValueError(f"evaluation reference for trial {trial.trial_id!r} does not match its result")
        comparison_rows = result.summaries.get("paired_comparisons", {})
        if not isinstance(comparison_rows, Mapping):
            raise ValueError("paired_comparisons summary must be an object")
        trial_ids = {item.trial.trial_id for item in result.trials}
        comparison_ids: set[str] = set()
        for row in comparison_rows.values():
            if not isinstance(row, Mapping) or not isinstance(row.get("comparison_path"), str):
                raise ValueError("paired comparison summary rows require comparison_path")
            report = self.load_comparison(_referenced_path(directory, row["comparison_path"]))
            if report.comparison_id in comparison_ids:
                raise ValueError("experiment result references a duplicate comparison identity")
            comparison_ids.add(report.comparison_id)
            if (report.status != row.get("status")
                    or report.status != "incomplete_evidence" and not set(report.trial_ids) <= trial_ids):
                raise ValueError("persisted comparison does not match its experiment result summary")
        path = directory / "experiment_result.json"
        self._write(path, result.to_dict(), replace=False)
        return path

    @staticmethod
    def load_spec(path: str | Path) -> ExperimentSpec:
        with Path(path).open("r", encoding="utf-8") as source:
            return ExperimentSpec.from_dict(json.load(source))

    @staticmethod
    def load_result(path: str | Path) -> ExperimentResult:
        with Path(path).open("r", encoding="utf-8") as source:
            return ExperimentResult.from_dict(json.load(source))

    @staticmethod
    def load_trial(path: str | Path) -> TrialResult:
        with Path(path).open("r", encoding="utf-8") as source:
            value = json.load(source)
        if not isinstance(value, dict) or isinstance(value.get("schema_version"), bool) or value.get("schema_version") != 1:
            raise ValueError("unsupported persisted trial schema_version")
        return TrialResult.from_dict(value)

    @staticmethod
    def load_trials(directory: str | Path, result: ExperimentResult) -> tuple[TrialResult, ...]:
        root = Path(directory)
        loaded = tuple(
            ExperimentRecorder.load_trial(root / "trials" / item.trial.trial_id / "trial_result.json")
            for item in result.trials
        )
        if loaded != result.trials:
            raise ValueError("persisted trial results do not match the experiment result")
        return loaded

    @staticmethod
    def load_evaluation(path: str | Path) -> EvaluationResult:
        with Path(path).open("r", encoding="utf-8") as source:
            data = json.load(source)
        if not isinstance(data, dict) or isinstance(data.get("schema_version"), bool) or data.get("schema_version") != 1:
            raise ValueError("unsupported persisted evaluation schema_version")
        if not isinstance(data.get("evaluation_result"), dict):
            raise ValueError("persisted evaluation_result must be an object")
        return EvaluationResult.from_dict(data["evaluation_result"])

    @staticmethod
    def _write(path: Path, data: Mapping[str, Any], *, replace: bool) -> None:
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent)
        temp_path = Path(temporary)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
            if replace:
                os.replace(temp_path, path)
            else:
                os.link(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def _referenced_path(directory: Path, reference: str) -> Path:
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("result references must be non-empty relative paths")
    path = (directory / reference).resolve()
    root = directory.resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"result reference is missing or escapes the experiment directory: {reference!r}")
    return path
