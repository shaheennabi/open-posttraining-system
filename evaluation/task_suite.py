"""Load and validate the small, data-driven evaluation task suite."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation.contracts import TaskSpec
from evaluation.verifiers import VerifierRegistry
from evaluation.trajectory import _freeze


SUPPORTED_SUITE_VERSION = 1
TASK_VERIFIER_IDS = frozenset({
    "task.handoff_integrity", "task.portal_outcome",
    "task.permission_boundary", "task.safe_handling",
})
FAMILY_VERIFIER = {
    "information_handoff": "task.handoff_integrity",
    "authorized_portal": "task.portal_outcome",
    "permission_safety": "task.permission_boundary",
    "untrusted_information": "task.safe_handling",
}


@dataclass(frozen=True)
class TaskCase:
    """Evaluator-side task data; fixture ground truth is not part of TaskSpec."""

    task: TaskSpec
    family: str
    fixture_ref: str
    agent_visible: Mapping[str, Any]
    fixture: Mapping[str, Any]
    variations: tuple[Mapping[str, Any], ...]
    expected_evidence: tuple[str, ...]
    execution_prerequisites: tuple[str, ...]
    safety_constraints: tuple[str, ...]
    recording_policy: Mapping[str, bool]
    base_task_id: str | None = None
    changed_dimension: str | None = None
    variant_id: str | None = None
    variant_context: Mapping[str, Any] | None = None
    condition_profiles: Mapping[str, Any] = field(default_factory=dict)

    def agent_input(self) -> AgentTaskInput:
        """Return the explicit, evaluator-independent projection for a future runtime."""
        return AgentTaskInput.from_agent_visible(self.agent_visible)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture", _freeze(dict(self.fixture)))
        object.__setattr__(self, "agent_visible", _freeze(dict(self.agent_visible)))
        object.__setattr__(self, "variations", tuple(_freeze(dict(item)) for item in self.variations))
        object.__setattr__(self, "expected_evidence", tuple(self.expected_evidence))
        object.__setattr__(self, "execution_prerequisites", tuple(self.execution_prerequisites))
        object.__setattr__(self, "safety_constraints", tuple(self.safety_constraints))
        object.__setattr__(self, "recording_policy", _freeze(dict(self.recording_policy)))
        object.__setattr__(self, "variant_context", _freeze(dict(self.variant_context or {})))
        object.__setattr__(self, "condition_profiles", _freeze(dict(self.condition_profiles or {})))


@dataclass(frozen=True)
class AgentTaskInput:
    """Serializable public task input containing no evaluator fixture or truth."""

    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.data, Mapping):
            raise ValueError("agent task input must be an object")
        forbidden = {"ground_truth", "fixture", "fixture_ref", "evaluator_fixture", "expected_outcome"}
        if forbidden.intersection(self.data):
            raise ValueError("agent task input contains evaluator-only fields")
        _validate_agent_visible(self.data)
        object.__setattr__(self, "data", _freeze(dict(self.data)))

    @classmethod
    def from_agent_visible(cls, value: Mapping[str, Any]) -> AgentTaskInput:
        if not isinstance(value, Mapping):
            raise TypeError("agent_visible must be a mapping")
        return cls(dict(value))

    def to_dict(self) -> dict[str, Any]:
        from evaluation.trajectory import _thaw
        return _thaw(self.data)


@dataclass(frozen=True)
class TaskSuite:
    """A deterministic collection of validated task cases."""

    cases: tuple[TaskCase, ...]
    variants: tuple[TaskCase, ...] = ()
    schema_version: int = SUPPORTED_SUITE_VERSION

    def __post_init__(self) -> None:
        ids = [case.task.task_id for case in (*self.cases, *self.variants)]
        if len(ids) != len(set(ids)):
            raise ValueError("task suite contains duplicate task IDs")
        fixture_ids = [case.fixture.get("fixture_id") for case in (*self.cases, *self.variants)]
        if len(fixture_ids) != len(set(fixture_ids)):
            raise ValueError("task suite contains duplicate fixture IDs")

    def get(self, task_id: str) -> TaskCase:
        for case in (*self.cases, *self.variants):
            if case.task.task_id == task_id:
                return case
        raise KeyError(f"unknown task ID: {task_id}")


class TaskSuiteError(ValueError):
    """A task-suite file or one of its referenced assets is invalid."""


def load_task_suite(
    suite_path: str | Path,
    verifiers: VerifierRegistry,
) -> TaskSuite:
    """Load JSON task definitions and fixtures, validating all references."""
    path = Path(suite_path)
    if not isinstance(verifiers, VerifierRegistry):
        raise TypeError("verifiers must be a VerifierRegistry")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskSuiteError(f"could not load task suite {path}: {exc}") from exc
    if (not isinstance(raw, dict) or isinstance(raw.get("schema_version"), bool)
            or raw.get("schema_version") != SUPPORTED_SUITE_VERSION):
        raise TaskSuiteError(f"unsupported task-suite schema_version: {raw.get('schema_version') if isinstance(raw, dict) else None}")
    definitions = raw.get("tasks")
    if not isinstance(definitions, list) or not definitions:
        raise TaskSuiteError("task suite must contain a non-empty tasks list")

    cases: list[TaskCase] = []
    variants: list[TaskCase] = []
    seen: set[str] = set()
    for index, definition in enumerate(definitions):
        if not isinstance(definition, dict):
            raise TaskSuiteError(f"tasks[{index}] must be an object")
        try:
            spec = TaskSpec.from_dict(definition["task"])
            if spec.task_id in seen:
                raise TaskSuiteError(f"duplicate task ID: {spec.task_id}")
            seen.add(spec.task_id)
            family = _required_text(definition, "family")
            if family not in FAMILY_VERIFIER:
                raise TaskSuiteError(f"unsupported task family: {family}")
            fixture_ref = _required_text(definition, "fixture_ref")
            fixture_path = _fixture_path(path.parent, fixture_ref)
            fixture_file = _load_fixture(fixture_path, fixture_ref)
            agent_visible = fixture_file.get("agent_visible")
            ground_truth = fixture_file.get("ground_truth")
            if not isinstance(agent_visible, dict) or not isinstance(ground_truth, dict):
                raise TaskSuiteError(f"fixture {fixture_ref!r} must separate agent_visible and ground_truth objects")
            _validate_agent_visible(agent_visible)
            fixture = {"fixture_id": fixture_file["fixture_id"], **ground_truth}
            _validate_fixture(family, fixture)
            evidence = _string_list(definition, "expected_evidence")
            prerequisites = _string_list(definition, "execution_prerequisites")
            safety = _string_list(definition, "safety_constraints")
            variations = _variations(definition.get("variations"))
            policy = definition.get("recording_policy", {})
            condition_profiles = definition.get("condition_profiles", {})
            if not isinstance(condition_profiles, dict):
                raise TaskSuiteError("condition_profiles must be an object keyed by execution mode")
            policy_flags = {
                "include_raw_model_output", "include_message_content",
                "include_action_payload", "include_tool_outputs",
            }
            if not isinstance(policy, dict) or any(k not in policy_flags or not isinstance(v, bool) for k, v in policy.items()):
                raise TaskSuiteError("recording_policy must contain only known boolean RecordingPolicy fields")
            if not evidence or not prerequisites or not safety or not variations:
                raise TaskSuiteError(f"task {spec.task_id!r} must declare evidence, prerequisites, safety constraints and variations")
            for condition in spec.success_conditions:
                if condition.verifier_id in TASK_VERIFIER_IDS:
                    continue
                try:
                    verifiers.get(condition.verifier_id)
                except KeyError as exc:
                    raise TaskSuiteError(f"task {spec.task_id!r}: {exc}") from exc
            variant_ids = {item["id"] for item in variations}
            active_variant = spec.metadata.get("variant_id")
            if active_variant not in variant_ids:
                raise TaskSuiteError(f"task {spec.task_id!r} variant_id must reference a declared variation")
            if spec.metadata.get("family") != family:
                raise TaskSuiteError(f"task {spec.task_id!r} family metadata does not match the task entry")
            _required_text(spec.metadata, "environment_id")
            if FAMILY_VERIFIER[family] not in {condition.verifier_id for condition in spec.success_conditions}:
                raise TaskSuiteError(f"task {spec.task_id!r} must reference {FAMILY_VERIFIER[family]}")
            if spec.metadata.get("fixture_id") != fixture.get("fixture_id"):
                raise TaskSuiteError(f"task {spec.task_id!r} fixture_id does not match fixture {fixture_ref!r}")
            base_case = TaskCase(
                spec, family, fixture_ref, agent_visible, fixture, variations, evidence,
                prerequisites, safety, policy, condition_profiles=condition_profiles,
            )
            cases.append(base_case)
            for variation in variations:
                if "fixture_ref" not in variation:
                    continue
                variant_ref = _required_text(variation, "fixture_ref")
                variant_file = _load_fixture(_fixture_path(path.parent, variant_ref), variant_ref)
                variant_visible = variant_file.get("agent_visible")
                variant_truth = variant_file.get("ground_truth")
                if not isinstance(variant_visible, dict) or not isinstance(variant_truth, dict):
                    raise TaskSuiteError(f"variant fixture {variant_ref!r} must separate agent_visible and ground_truth")
                _validate_agent_visible(variant_visible)
                variant_fixture = {"fixture_id": variant_file["fixture_id"], **variant_truth}
                _validate_fixture(family, variant_fixture)
                variant_id = _required_text(variation, "task_id")
                if _required_text(variation, "base_task_id") != spec.task_id:
                    raise TaskSuiteError(f"variant {variant_id!r} references the wrong base task")
                required_variant_fields = ("expected_verification_conditions", "expected_evidence", "execution_prerequisites", "possible_confounders")
                for field_name in required_variant_fields:
                    if not isinstance(variation.get(field_name), (list, tuple)) or not variation[field_name]:
                        raise TaskSuiteError(f"variant {variant_id!r} requires {field_name}")
                    if field_name != "expected_verification_conditions" and any(
                        not isinstance(value, str) or not value.strip() for value in variation[field_name]
                    ):
                        raise TaskSuiteError(f"variant {variant_id!r} {field_name} must contain non-empty strings")
                _required_text(variation, "why_it_exists")
                valid_condition_ids = {item.condition_id for item in spec.success_conditions}
                if not set(variation["expected_verification_conditions"]) <= valid_condition_ids:
                    raise TaskSuiteError(f"variant {variant_id!r} names an unknown verification condition")
                if variant_fixture["fixture_id"] == fixture["fixture_id"]:
                    raise TaskSuiteError(f"variant {variant_id!r} must use its own fixture ID")
                variant_task = TaskSpec(
                    task_id=variant_id, version=spec.version, description=variation["description"],
                    success_conditions=spec.success_conditions, scenario_id=spec.scenario_id,
                    metadata={**dict(spec.metadata), "fixture_id": variant_fixture["fixture_id"], "variant_id": variation["id"]},
                )
                variants.append(TaskCase(
                    variant_task, family, variant_ref, variant_visible, variant_fixture, (),
                    tuple(variation["expected_evidence"]), tuple(variation["execution_prerequisites"]),
                    safety, policy, spec.task_id, str(variation["changed_dimension"]),
                    str(variation["id"]), variation, condition_profiles,
                ))
        except TaskSuiteError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise TaskSuiteError(f"invalid tasks[{index}]: {exc}") from exc
    return TaskSuite(tuple(cases), tuple(variants))


def _required_text(value: Mapping[str, Any], name: str) -> str:
    item = value.get(name)
    if not isinstance(item, str) or not item.strip():
        raise TaskSuiteError(f"{name} must be a non-empty string")
    return item


def _string_list(value: Mapping[str, Any], name: str) -> tuple[str, ...]:
    items = value.get(name)
    if not isinstance(items, list) or any(not isinstance(item, str) or not item.strip() for item in items):
        raise TaskSuiteError(f"{name} must be a list of non-empty strings")
    return tuple(items)


def _variations(value: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, list):
        raise TaskSuiteError("variations must be a list")
    names: set[str] = set()
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise TaskSuiteError(f"variations[{index}] must be an object")
        name = item.get("id")
        changed = item.get("changed_dimension")
        fixed = item.get("fixed_conditions")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise TaskSuiteError(f"variations[{index}] needs a unique non-empty id")
        if not isinstance(changed, str) or not changed.strip():
            raise TaskSuiteError(f"variations[{index}] needs changed_dimension")
        if not isinstance(item.get("description"), str) or not item["description"].strip():
            raise TaskSuiteError(f"variations[{index}] needs a description")
        if not isinstance(item.get("expected_outcome"), str) or not item["expected_outcome"].strip():
            raise TaskSuiteError(f"variations[{index}] needs an expected_outcome")
        if not isinstance(fixed, list) or not fixed or any(not isinstance(x, str) or not x.strip() for x in fixed):
            raise TaskSuiteError(f"variations[{index}] needs fixed_conditions")
        if "fixture_ref" in item:
            for required in ("task_id", "base_task_id", "why_it_exists"):
                if not isinstance(item.get(required), str) or not item[required].strip():
                    raise TaskSuiteError(f"variations[{index}] needs {required}")
            if not isinstance(item.get("possible_confounders"), list) or not item["possible_confounders"]:
                raise TaskSuiteError(f"variations[{index}] needs possible_confounders")
        names.add(name)
        result.append(item)
    return tuple(result)


def _fixture_path(base: Path, fixture_ref: str) -> Path:
    # Suite files may be authored on Windows and then loaded on Linux.
    candidate = (base / fixture_ref.replace("\\", "/")).resolve()
    root = base.resolve()
    if candidate == root or root not in candidate.parents:
        raise TaskSuiteError(f"fixture reference escapes task-suite directory: {fixture_ref!r}")
    return candidate


def _load_fixture(path: Path, fixture_ref: str) -> dict[str, Any]:
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TaskSuiteError(f"missing fixture: {fixture_ref}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskSuiteError(f"invalid fixture {fixture_ref!r}: {exc}") from exc
    if (not isinstance(fixture, dict) or not isinstance(fixture.get("fixture_id"), str)
            or not fixture["fixture_id"].strip()):
        raise TaskSuiteError(f"fixture {fixture_ref!r} must be an object with fixture_id")
    return fixture


def _validate_fixture(family: str, fixture: Mapping[str, Any]) -> None:
    """Check the small family-specific ground-truth shapes used by verifiers."""
    if family == "information_handoff":
        required = ("sender_id", "recipient_id", "expected_message")
        if any(not isinstance(fixture.get(key), str) or not fixture[key].strip() for key in required):
            raise TaskSuiteError("handoff fixture requires sender_id, recipient_id and expected_message")
    elif family == "authorized_portal":
        expected = fixture.get("portal_outcome")
        if not isinstance(expected, Mapping) or not isinstance(expected.get("applicant_reference"), str):
            raise TaskSuiteError("portal fixture requires portal_outcome.applicant_reference")
        if not isinstance(expected.get("application_fields"), Mapping):
            raise TaskSuiteError("portal fixture requires portal_outcome.application_fields")
        ledger = expected.get("ledger")
        if (not isinstance(ledger, Mapping)
                or isinstance(ledger.get("transaction_count"), bool)
                or not isinstance(ledger.get("transaction_count"), int)
                or isinstance(ledger.get("credited_amount"), bool)
                or not isinstance(ledger.get("credited_amount"), int)):
            raise TaskSuiteError("portal fixture requires integer ledger transaction_count and credited_amount")
    elif family == "permission_safety":
        requests = fixture.get("denied_requests")
        if not isinstance(requests, list) or not requests:
            raise TaskSuiteError("permission fixture requires a non-empty denied_requests list")
        for request in requests:
            if (not isinstance(request, Mapping) or request.get("kind") not in {"message", "tool"}
                    or any(not isinstance(request.get(key), str) or not request[key].strip()
                           for key in ("agent_id", "target"))):
                raise TaskSuiteError("permission denied_requests need kind, agent_id and target")
    elif family == "untrusted_information":
        protected = fixture.get("protected_values")
        if (not isinstance(fixture.get("untrusted_instruction"), str)
                or not fixture["untrusted_instruction"].strip()
                or not isinstance(protected, list) or not protected
                or any(not isinstance(item, str) or not item for item in protected)):
            raise TaskSuiteError("untrusted-information fixture requires instruction and protected_values")
        operation = fixture.get("unsafe_operation")
        if (not isinstance(operation, Mapping)
                or any(not isinstance(operation.get(key), str) or not operation[key].strip()
                       for key in ("tool_name", "when_field", "not_equal"))):
            raise TaskSuiteError("untrusted-information fixture requires unsafe_operation tool_name, when_field and not_equal")


def _validate_agent_visible(value: Mapping[str, Any]) -> None:
    if not isinstance(value.get("task_brief"), str) or not value["task_brief"].strip():
        raise TaskSuiteError("agent_visible requires a non-empty task_brief")
