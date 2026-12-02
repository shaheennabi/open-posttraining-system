"""Model-independent task and evaluation result contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from evaluation.trajectory import _freeze, _thaw


@dataclass(frozen=True)
class SuccessCondition:
    condition_id: str
    verifier_id: str
    description: str
    required: bool = True
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("condition_id", "verifier_id", "description"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.required, bool):
            raise ValueError("required must be a boolean")
        try:
            data = json.loads(json.dumps(dict(self.settings), ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("settings must be a JSON-compatible object") from exc
        object.__setattr__(self, "settings", _freeze(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "verifier_id": self.verifier_id,
            "description": self.description,
            "required": self.required,
            "settings": _thaw(self.settings),
        }


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    version: str
    description: str
    success_conditions: tuple[SuccessCondition, ...]
    scenario_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "version", "description"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.scenario_id is not None and (
            not isinstance(self.scenario_id, str) or not self.scenario_id.strip()
        ):
            raise ValueError("scenario_id must be a non-empty string or None")
        conditions = tuple(self.success_conditions)
        if not conditions or any(not isinstance(item, SuccessCondition) for item in conditions):
            raise ValueError("success_conditions must contain at least one SuccessCondition")
        ids = [item.condition_id for item in conditions]
        if len(ids) != len(set(ids)):
            raise ValueError("success condition IDs must be unique")
        if not any(item.required for item in conditions):
            raise ValueError("at least one success condition must be required")
        object.__setattr__(self, "success_conditions", conditions)
        try:
            data = json.loads(json.dumps(dict(self.metadata), ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must be a JSON-compatible object") from exc
        object.__setattr__(self, "metadata", _freeze(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "version": self.version,
            "description": self.description,
            "scenario_id": self.scenario_id,
            "success_conditions": [item.to_dict() for item in self.success_conditions],
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TaskSpec:
        if not isinstance(value, Mapping):
            raise ValueError("task specification must be an object")
        data = dict(value)
        try:
            data["success_conditions"] = tuple(
                SuccessCondition(**item) for item in data.get("success_conditions", ())
            )
            return cls(**data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid task specification: {exc}") from exc


class VerifierStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"


class EvaluationStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"


@dataclass(frozen=True)
class EvidenceReference:
    source: str
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("evidence source must be a non-empty reference")
        if not isinstance(self.description, str):
            raise ValueError("evidence description must be a string")

    def to_dict(self) -> dict[str, str]:
        return {"source": self.source, "description": self.description}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EvidenceReference:
        if not isinstance(value, Mapping):
            raise ValueError("evidence reference must be an object")
        return cls(**dict(value))


@dataclass(frozen=True)
class VerifierResult:
    verifier_id: str
    condition_id: str
    status: VerifierStatus
    explanation: str
    required: bool
    evidence: tuple[EvidenceReference, ...] = ()
    infrastructure_error: bool = False
    error_type: str | None = None

    def __post_init__(self) -> None:
        for name in ("verifier_id", "condition_id", "explanation"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.status, VerifierStatus):
            object.__setattr__(self, "status", VerifierStatus(self.status))
        if not isinstance(self.required, bool) or not isinstance(self.infrastructure_error, bool):
            raise ValueError("required and infrastructure_error must be booleans")
        if self.infrastructure_error and self.status is not VerifierStatus.ERROR:
            raise ValueError("infrastructure_error is only valid for an error result")
        if self.error_type is not None and not isinstance(self.error_type, str):
            raise ValueError("error_type must be a string or None")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        if any(not isinstance(item, EvidenceReference) for item in self.evidence):
            raise ValueError("evidence must contain EvidenceReference values")

    def to_dict(self) -> dict[str, Any]:
        return {
            "verifier_id": self.verifier_id,
            "condition_id": self.condition_id,
            "status": self.status.value,
            "explanation": self.explanation,
            "required": self.required,
            "evidence": [item.to_dict() for item in self.evidence],
            "infrastructure_error": self.infrastructure_error,
            "error_type": self.error_type,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> VerifierResult:
        if not isinstance(value, Mapping):
            raise ValueError("verifier result must be an object")
        data = dict(value)
        data["evidence"] = tuple(
            EvidenceReference.from_dict(item) for item in data.get("evidence", ())
        )
        return cls(**data)


@dataclass(frozen=True)
class EvaluationResult:
    evaluation_id: str
    task_id: str
    task_version: str
    episode_id: str
    status: EvaluationStatus
    verifier_results: tuple[VerifierResult, ...]
    evaluated_at: str
    failures: tuple[Mapping[str, Any], ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("evaluation_id", "task_id", "task_version", "episode_id", "evaluated_at"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.status, EvaluationStatus):
            object.__setattr__(self, "status", EvaluationStatus(self.status))
        results = tuple(self.verifier_results)
        if any(not isinstance(item, VerifierResult) for item in results):
            raise ValueError("verifier_results must contain VerifierResult values")
        object.__setattr__(self, "verifier_results", results)
        failures = tuple(self.failures)
        if any(not isinstance(item, Mapping) for item in failures):
            raise ValueError("failures must contain objects")
        object.__setattr__(self, "failures", tuple(_freeze(item) for item in failures))
        try:
            data = json.loads(json.dumps(dict(self.metadata), ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must be a JSON-compatible object") from exc
        object.__setattr__(self, "metadata", _freeze(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_id": self.evaluation_id,
            "task_id": self.task_id,
            "task_version": self.task_version,
            "episode_id": self.episode_id,
            "status": self.status.value,
            "verifier_results": [item.to_dict() for item in self.verifier_results],
            "evaluated_at": self.evaluated_at,
            "failures": [_thaw(item) for item in self.failures],
            "metadata": _thaw(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EvaluationResult:
        if not isinstance(value, Mapping):
            raise ValueError("evaluation result must be an object")
        data = dict(value)
        data["verifier_results"] = tuple(
            VerifierResult.from_dict(item) for item in data.get("verifier_results", ())
        )
        return cls(**data)
