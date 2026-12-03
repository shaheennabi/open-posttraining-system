"""Serializable experiment, condition, trial, and aggregate result contracts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from evaluation.trajectory import _freeze, _thaw


EXPERIMENT_SCHEMA_VERSION = 1
SINGLE_AGENT_MODE = "single_agent"
NO_COMMUNICATION_MODE = "multi_agent_no_communication"
PERMISSIONED_MODE = "permissioned_multi_agent"
LEGACY_PERMISSIONED_MODE = "scenario_default_permissioned_multi_agent"
SUPPORTED_CONDITION_MODES = frozenset({SINGLE_AGENT_MODE, NO_COMMUNICATION_MODE, PERMISSIONED_MODE, LEGACY_PERMISSIONED_MODE})
SUPPORTED_CONDITION_MODE = LEGACY_PERMISSIONED_MODE


def _object(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    try:
        copied = json.loads(json.dumps(dict(value), ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain JSON-compatible values") from exc
    return _freeze(copied)


@dataclass(frozen=True)
class ExperimentCondition:
    condition_id: str
    name: str
    description: str
    execution_mode: str = SUPPORTED_CONDITION_MODE
    execution_config: Mapping[str, Any] = field(default_factory=dict)
    agent_participation: Mapping[str, Any] = field(default_factory=lambda: {"mode": "scenario_default"})
    communication: Mapping[str, Any] = field(default_factory=lambda: {"mode": "scenario_default"})
    schedule: Mapping[str, Any] = field(default_factory=lambda: {"mode": "factory"})
    task_requirements: Mapping[str, Any] = field(default_factory=dict)
    seed_group: str | None = None

    def __post_init__(self) -> None:
        for name in ("condition_id", "name", "description", "execution_mode"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.execution_mode not in SUPPORTED_CONDITION_MODES:
            raise ValueError(f"unsupported execution condition {self.execution_mode!r}")
        for name in ("execution_config", "agent_participation", "communication", "schedule", "task_requirements"):
            object.__setattr__(self, name, _object(getattr(self, name), name))
        if self.seed_group is not None and (not isinstance(self.seed_group, str) or not self.seed_group.strip()):
            raise ValueError("seed_group must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return {"condition_id": self.condition_id, "name": self.name,
                "description": self.description, "execution_mode": self.execution_mode,
                "execution_config": _thaw(self.execution_config),
                "agent_participation": _thaw(self.agent_participation),
                "communication": _thaw(self.communication),
                "schedule": _thaw(self.schedule),
                "task_requirements": _thaw(self.task_requirements), "seed_group": self.seed_group}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExperimentCondition:
        try:
            return cls(**dict(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid experiment condition: {exc}") from exc


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    name: str
    description: str
    task_case_ids: tuple[str, ...]
    conditions: tuple[ExperimentCondition, ...]
    repetitions: int = 1
    base_seed: int = 0
    continue_on_error: bool = True
    schema_version: int = EXPERIMENT_SCHEMA_VERSION
    execution_config: Mapping[str, Any] = field(default_factory=dict)
    recording_policy: Mapping[str, bool] = field(default_factory=dict)
    created_at: str | None = None

    def __post_init__(self) -> None:
        for name in ("experiment_id", "name", "description"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.experiment_id):
            raise ValueError("experiment_id must use only letters, digits, dot, underscore, or hyphen")
        if isinstance(self.schema_version, bool) or self.schema_version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError(f"unsupported experiment schema_version: {self.schema_version}")
        ids = tuple(self.task_case_ids)
        if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("task_case_ids must contain non-empty IDs")
        if len(ids) != len(set(ids)):
            raise ValueError("task_case_ids must be unique")
        conditions = tuple(self.conditions)
        if not conditions or any(not isinstance(item, ExperimentCondition) for item in conditions):
            raise ValueError("conditions must contain at least one ExperimentCondition")
        condition_ids = [item.condition_id for item in conditions]
        if len(condition_ids) != len(set(condition_ids)):
            raise ValueError("condition IDs must be unique")
        if isinstance(self.repetitions, bool) or not isinstance(self.repetitions, int) or self.repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        if isinstance(self.base_seed, bool) or not isinstance(self.base_seed, int):
            raise ValueError("base_seed must be an integer")
        if not isinstance(self.continue_on_error, bool):
            raise ValueError("continue_on_error must be a boolean")
        if self.created_at is not None and (not isinstance(self.created_at, str) or not self.created_at.strip()):
            raise ValueError("created_at must be a non-empty string or None")
        object.__setattr__(self, "task_case_ids", ids)
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "execution_config", _object(self.execution_config, "execution_config"))
        policy = dict(self.recording_policy)
        allowed = {"include_raw_model_output", "include_message_content", "include_action_payload", "include_tool_outputs"}
        if set(policy) - allowed or any(not isinstance(value, bool) for value in policy.values()):
            raise ValueError("recording_policy must contain only known boolean flags")
        object.__setattr__(self, "recording_policy", _freeze(policy))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "experiment_id": self.experiment_id,
                "name": self.name, "description": self.description,
                "task_case_ids": list(self.task_case_ids),
                "conditions": [item.to_dict() for item in self.conditions],
                "repetitions": self.repetitions, "base_seed": self.base_seed,
                "continue_on_error": self.continue_on_error,
                "execution_config": _thaw(self.execution_config),
                "recording_policy": _thaw(self.recording_policy), "created_at": self.created_at}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExperimentSpec:
        if not isinstance(value, Mapping):
            raise ValueError("experiment specification must be an object")
        data = dict(value)
        try:
            data["conditions"] = tuple(ExperimentCondition.from_dict(item) for item in data.get("conditions", ()))
            data["task_case_ids"] = tuple(data.get("task_case_ids", ()))
            return cls(**data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid experiment specification: {exc}") from exc


class TrialStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    BLOCKED = "blocked"
    ERROR = "error"


@dataclass(frozen=True)
class TrialSpec:
    experiment_id: str
    condition_id: str
    task_case_id: str
    repetition_index: int
    trial_id: str
    episode_id: str
    seed: int
    execution_config: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = EXPERIMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("experiment_id", "condition_id", "task_case_id", "trial_id", "episode_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.trial_id):
            raise ValueError("trial_id must use only letters, digits, dot, underscore, or hyphen")
        if isinstance(self.repetition_index, bool) or not isinstance(self.repetition_index, int) or self.repetition_index < 1:
            raise ValueError("repetition_index must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if isinstance(self.schema_version, bool) or self.schema_version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError("unsupported trial spec schema_version")
        object.__setattr__(self, "execution_config", _object(self.execution_config, "execution_config"))

    def to_dict(self) -> dict[str, Any]:
        return {"experiment_id": self.experiment_id, "condition_id": self.condition_id,
                "task_case_id": self.task_case_id, "repetition_index": self.repetition_index,
                "trial_id": self.trial_id, "episode_id": self.episode_id, "seed": self.seed,
                "execution_config": _thaw(self.execution_config), "schema_version": self.schema_version}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrialSpec:
        return cls(**dict(value))


@dataclass(frozen=True)
class TrialResult:
    trial: TrialSpec
    status: TrialStatus
    started_at: str
    completed_at: str | None
    evaluation_status: str | None = None
    episode_record_path: str | None = None
    evaluation_result_path: str | None = None
    metrics: tuple[Mapping[str, Any], ...] = ()
    failure: Mapping[str, Any] | None = None
    schema_version: int = EXPERIMENT_SCHEMA_VERSION
    manifest_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.trial, TrialSpec):
            raise ValueError("trial must be a TrialSpec")
        if isinstance(self.schema_version, bool) or self.schema_version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError("unsupported trial result schema_version")
        if not isinstance(self.status, TrialStatus):
            object.__setattr__(self, "status", TrialStatus(self.status))
        if not isinstance(self.started_at, str) or not self.started_at.strip():
            raise ValueError("started_at must be a non-empty string")
        if self.completed_at is not None and not isinstance(self.completed_at, str):
            raise ValueError("completed_at must be a string or None")
        if self.evaluation_status not in {None, "passed", "failed", "inconclusive", "error"}:
            raise ValueError("evaluation_status must be a known evaluation status or None")
        if self.status in {TrialStatus.PENDING, TrialStatus.RUNNING} and self.completed_at is not None:
            raise ValueError("pending and running trials cannot have completed_at")
        if self.status not in {TrialStatus.PENDING, TrialStatus.RUNNING} and self.completed_at is None:
            raise ValueError("terminal trial results require completed_at")
        if self.evaluation_result_path is not None and self.evaluation_status is None:
            raise ValueError("evaluation_result_path requires evaluation_status")
        if self.manifest_path is not None and (not isinstance(self.manifest_path, str) or not self.manifest_path.strip()):
            raise ValueError("manifest_path must be a non-empty relative path or None")
        object.__setattr__(self, "metrics", tuple(_object(item, "metric") for item in self.metrics))
        if self.failure is not None:
            object.__setattr__(self, "failure", _object(self.failure, "failure"))

    def to_dict(self) -> dict[str, Any]:
        return {"trial": self.trial.to_dict(), "status": self.status.value,
                "started_at": self.started_at, "completed_at": self.completed_at,
                "evaluation_status": self.evaluation_status,
                "episode_record_path": self.episode_record_path,
                "evaluation_result_path": self.evaluation_result_path,
                "metrics": [_thaw(item) for item in self.metrics],
                "failure": _thaw(self.failure) if self.failure is not None else None,
                "schema_version": self.schema_version, "manifest_path": self.manifest_path}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrialResult:
        data = dict(value)
        data["trial"] = TrialSpec.from_dict(data["trial"])
        return cls(**data)


@dataclass(frozen=True)
class ExperimentResult:
    experiment_id: str
    status: str
    trials: tuple[TrialResult, ...]
    summaries: Mapping[str, Any]
    schema_version: int = EXPERIMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.experiment_id or not isinstance(self.experiment_id, str):
            raise ValueError("experiment_id must be a non-empty string")
        if isinstance(self.schema_version, bool) or self.schema_version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError("unsupported experiment result schema_version")
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("status must be a non-empty string")
        object.__setattr__(self, "trials", tuple(self.trials))
        if any(not isinstance(item, TrialResult) for item in self.trials):
            raise ValueError("trials must contain TrialResult values")
        if any(item.trial.experiment_id != self.experiment_id for item in self.trials):
            raise ValueError("all trial results must belong to the experiment")
        trial_ids = [item.trial.trial_id for item in self.trials]
        identities = [
            (item.trial.condition_id, item.trial.task_case_id, item.trial.repetition_index)
            for item in self.trials
        ]
        if len(trial_ids) != len(set(trial_ids)) or len(identities) != len(set(identities)):
            raise ValueError("experiment result contains duplicate trial identities")
        object.__setattr__(self, "summaries", _object(self.summaries, "summaries"))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "experiment_id": self.experiment_id,
                "status": self.status, "trials": [item.to_dict() for item in self.trials],
                "summaries": _thaw(self.summaries)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExperimentResult:
        data = dict(value)
        data["trials"] = tuple(TrialResult.from_dict(item) for item in data.get("trials", ()))
        return cls(**data)
