"""Versioned execution evidence and explicit paired-condition comparisons."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from evaluation.trajectory import _freeze, _thaw


MANIFEST_SCHEMA_VERSION = 1
COMPARISON_SCHEMA_VERSION = 1


def _json_object(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    try:
        copied = json.loads(json.dumps(_thaw(value), ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be JSON serializable") from exc
    return _freeze(copied)


@dataclass(frozen=True)
class ExecutionManifest:
    """Safe, versioned record of the declared and observed configuration of a trial."""

    manifest_id: str
    experiment_id: str
    trial_id: str
    episode_id: str
    created_at: str
    sections: Mapping[str, Any]
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("manifest_id", "experiment_id", "trial_id", "episode_id", "created_at"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.schema_version, bool) or self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported execution manifest schema_version: {self.schema_version}")
        object.__setattr__(self, "sections", _json_object(self.sections, "sections"))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "manifest_id": self.manifest_id,
                "experiment_id": self.experiment_id, "trial_id": self.trial_id,
                "episode_id": self.episode_id, "created_at": self.created_at,
                "sections": _thaw(self.sections)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionManifest":
        return cls(**dict(value))


@dataclass(frozen=True)
class ComparisonReport:
    """Audit trail for fixed-variable checks and the intended communication intervention."""

    comparison_id: str
    experiment_id: str
    task_case_id: str
    repetition_index: int
    condition_ids: tuple[str, str]
    trial_ids: tuple[str, str]
    episode_ids: tuple[str, str]
    status: str
    checks: tuple[Mapping[str, Any], ...]
    expected_differences: tuple[str, ...]
    unexpected_differences: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    created_at: str
    schema_version: int = COMPARISON_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.status not in {"comparable", "not_comparable", "incomplete_evidence"}:
            raise ValueError("unknown comparison status")
        if isinstance(self.schema_version, bool) or self.schema_version != COMPARISON_SCHEMA_VERSION:
            raise ValueError("unsupported comparison schema_version")
        if len(self.condition_ids) != 2 or len(self.trial_ids) != 2 or len(self.episode_ids) != 2:
            raise ValueError("comparison requires exactly two paired records")
        object.__setattr__(self, "checks", tuple(_json_object(item, "check") for item in self.checks))

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "comparison_id": self.comparison_id,
                "experiment_id": self.experiment_id, "task_case_id": self.task_case_id,
                "repetition_index": self.repetition_index, "condition_ids": list(self.condition_ids),
                "trial_ids": list(self.trial_ids), "episode_ids": list(self.episode_ids),
                "status": self.status, "checks": [_thaw(item) for item in self.checks],
                "expected_differences": list(self.expected_differences),
                "unexpected_differences": list(self.unexpected_differences),
                "evidence_refs": list(self.evidence_refs), "created_at": self.created_at}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ComparisonReport":
        data = dict(value)
        for name in ("condition_ids", "trial_ids", "episode_ids", "checks", "expected_differences",
                     "unexpected_differences", "evidence_refs"):
            data[name] = tuple(data[name])
        return cls(**data)


_FIXED_PATHS = (
    "task", "scenario", "agents", "information", "schedule", "model", "environment",
    "environment.initial_state.sha256",
    "budgets.configured", "budgets.enforced", "recording_policy", "seed.paired_seed", "seed.value",
)


def compare_manifests(left: ExecutionManifest | None, right: ExecutionManifest | None,
                      *, evidence_refs: tuple[str, ...] = (), evidence_complete: bool = True) -> ComparisonReport:
    """Compare actual manifest sections, explicitly excluding the communication intervention."""
    if left is None or right is None:
        return ComparisonReport("comparison-incomplete", "unknown", "unknown", 1,
            ("unknown", "unknown"), ("unknown", "unknown"), ("unknown", "unknown"),
            "incomplete_evidence", (), ("communication.policy",), (), evidence_refs, "unavailable")
    a, b = _thaw(left.sections), _thaw(right.sections)
    checks: list[dict[str, Any]] = []
    unexpected: list[str] = []
    missing = False
    for path in _FIXED_PATHS:
        av = _at(a, path)
        bv = _at(b, path)
        available = (av is not _MISSING and bv is not _MISSING and av is not None and bv is not None
                     and not _contains_unavailable(av) and not _contains_unavailable(bv))
        equal = available and av == bv
        checks.append({"field": path, "status": "match" if equal else "mismatch" if available else "unavailable"})
        if not available:
            missing = True
        elif not equal:
            unexpected.append(path)
    comm_a = _at(a, "communication.policy")
    comm_b = _at(b, "communication.policy")
    intervention = (comm_a, comm_b) == ("disabled_by_condition", "scenario_permissions") or \
                   (comm_b, comm_a) == ("disabled_by_condition", "scenario_permissions")
    checks.append({"field": "communication.policy", "status": "expected_difference" if intervention else
                   "unavailable" if comm_a is _MISSING or comm_b is _MISSING else "unexpected_difference"})
    if comm_a is _MISSING or comm_b is _MISSING:
        missing = True
    elif not intervention:
        unexpected.append("communication.policy")
    checks.append({"field": "persisted_episode_and_evaluation", "status": "match" if evidence_complete else "unavailable"})
    if not evidence_complete:
        missing = True
    status = "not_comparable" if unexpected else "incomplete_evidence" if missing else "comparable"
    first = left.sections
    repetition = _at(_thaw(first), "trial.repetition_index")
    return ComparisonReport(
        comparison_id=f"{left.experiment_id}-{left.trial_id}-{right.trial_id}",
        experiment_id=left.experiment_id, task_case_id=str(_at(_thaw(first), "task.case_id") or "unknown"),
        repetition_index=int(repetition) if repetition is not _MISSING else 1,
        condition_ids=(str(_at(a, "condition.id") or "unknown"), str(_at(b, "condition.id") or "unknown")),
        trial_ids=(left.trial_id, right.trial_id), episode_ids=(left.episode_id, right.episode_id),
        status=status, checks=tuple(checks), expected_differences=("communication.policy",),
        unexpected_differences=tuple(unexpected), evidence_refs=evidence_refs,
        created_at=left.created_at,
    )


_MISSING = object()


def _at(value: Mapping[str, Any], path: str) -> Any:
    current: Any = value
    for component in path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            return _MISSING
        current = current[component]
    return current


def _contains_unavailable(value: Any) -> bool:
    if isinstance(value, Mapping):
        return value.get("availability") == "unavailable" or any(_contains_unavailable(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_unavailable(item) for item in value)
    return False
