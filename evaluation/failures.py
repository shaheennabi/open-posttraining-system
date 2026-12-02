"""Failure categories mapped from the execution system's actual boundaries."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from evaluation.contracts import VerifierResult, VerifierStatus
from evaluation.trajectory import EpisodeRecord, TurnRecord


class FailureCategory(str, Enum):
    MODEL_INFERENCE = "model_inference"
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    AGENT_DECISION = "agent_decision"
    COMMUNICATION = "communication"
    CONTEXT = "context"
    TOOL_AUTHORIZATION = "tool_authorization"
    TOOL_EXECUTION = "tool_execution"
    ENVIRONMENT = "environment"
    ORCHESTRATION = "orchestration"
    VERIFICATION = "verification"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FailureRecord:
    failure_id: str
    episode_id: str
    category: FailureCategory
    phase: str | None
    description: str
    error_type: str | None = None
    agent_id: str | None = None
    step_index: int | None = None
    component: str | None = None
    evidence_ref: str | None = None
    infrastructure_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_id": self.failure_id,
            "episode_id": self.episode_id,
            "category": self.category.value,
            "phase": self.phase,
            "description": self.description,
            "error_type": self.error_type,
            "agent_id": self.agent_id,
            "step_index": self.step_index,
            "component": self.component,
            "evidence_ref": self.evidence_ref,
            "infrastructure_error": self.infrastructure_error,
        }


def classify_failures(episode: EpisodeRecord) -> tuple[FailureRecord, ...]:
    """Classify recorded failures once, preserving source messages and references."""
    records: list[FailureRecord] = []
    for turn in episode.turns:
        if turn.failure is not None:
            records.append(_from_failure_info(episode.episode_id, turn, turn.failure))
        elif turn.model_call and turn.model_call.get("request_status") == "failed":
            records.append(_make(
                episode.episode_id,
                FailureCategory.MODEL_INFERENCE,
                "runtime",
                str(turn.model_call.get("error_message") or "model request failed"),
                str(turn.model_call.get("error_type") or "") or None,
                turn.agent_id,
                turn.step_index,
                "model_backend",
                f"turns[{turn.step_index - 1}].model_call",
            ))
        elif turn.model_call and turn.model_call.get("parse_status") == "failed":
            records.append(_make(
                episode.episode_id,
                FailureCategory.INVALID_MODEL_OUTPUT,
                "runtime",
                str(turn.model_call.get("error_message") or "model output could not be parsed"),
                str(turn.model_call.get("error_type") or "") or None,
                turn.agent_id,
                turn.step_index,
                "action_parser",
                f"turns[{turn.step_index - 1}].model_call",
            ))

        tool_result = turn.tool_result
        if tool_result is None and turn.dispatch_result and turn.dispatch_result.get("kind") == "tool":
            tool_result = turn.dispatch_result
        error = tool_result.get("error") if tool_result else None
        if isinstance(error, Mapping):
            code = str(error.get("code") or "")
            if code == "tool_dispatch_rejected":
                category = (
                    FailureCategory.TOOL_AUTHORIZATION
                    if "not authorized" in str(error.get("message") or "").lower()
                    else FailureCategory.UNKNOWN
                )
            else:
                category = FailureCategory.TOOL_EXECUTION
            records.append(_make(
                episode.episode_id,
                category,
                "tool_dispatch",
                str(error.get("message") or code or "tool call failed"),
                str(error.get("kind") or "") or None,
                turn.agent_id,
                turn.step_index,
                "tool_dispatcher",
                f"turns[{turn.step_index - 1}].tool_result",
                str(error.get("kind") or "") == "unexpected",
            ))
        for message in turn.messages:
            if message.outcome == "rejected":
                records.append(_make(
                    episode.episode_id,
                    FailureCategory.COMMUNICATION,
                    "message_dispatch",
                    message.reason or "message delivery was rejected",
                    None,
                    turn.agent_id,
                    turn.step_index,
                    "message_board",
                    f"turns[{turn.step_index - 1}].messages",
                ))

    already_recorded = any(
        turn.failure is not None and _same_failure_info(turn.failure, episode.failure)
        for turn in episode.turns
    ) if episode.failure is not None else False
    if episode.failure is not None and not already_recorded:
        records.append(_from_failure_info(episode.episode_id, None, episode.failure))
    cleanup_error = episode.cleanup.get("error")
    if episode.cleanup.get("succeeded") is False and cleanup_error:
        records.append(_make(
            episode.episode_id,
            FailureCategory.ENVIRONMENT,
            "cleanup",
            str(cleanup_error),
            str(cleanup_error).split(":", 1)[0] if ":" in str(cleanup_error) else None,
            None,
            None,
            "environment",
            "episode.cleanup.error",
            True,
        ))

    unique: dict[str, FailureRecord] = {}
    for record in records:
        unique.setdefault(record.failure_id, record)
    return tuple(unique.values())


def classify_verifier_failures(
    episode_id: str, results: tuple[VerifierResult, ...]
) -> tuple[FailureRecord, ...]:
    """Report verifier errors separately from failures of the evaluated task."""
    return tuple(
        _make(
            episode_id,
            FailureCategory.VERIFICATION,
            "verification",
            result.explanation,
            result.error_type,
            None,
            None,
            "evaluation_engine",
            f"verifier_results.{result.condition_id}",
            result.infrastructure_error,
        )
        for result in results
        if result.status is VerifierStatus.ERROR
    )


def _from_failure_info(
    episode_id: str, turn: TurnRecord | None, failure: Mapping[str, Any]
) -> FailureRecord:
    phase = str(failure.get("phase") or "")
    model_call = turn.model_call if turn else None
    if phase == "runtime":
        if model_call and model_call.get("request_status") == "failed":
            category = FailureCategory.MODEL_INFERENCE
        elif model_call and model_call.get("parse_status") == "failed":
            category = FailureCategory.INVALID_MODEL_OUTPUT
        else:
            category = FailureCategory.UNKNOWN
    else:
        category = {
            "action_validation": FailureCategory.INVALID_MODEL_OUTPUT,
            "message_dispatch": FailureCategory.COMMUNICATION,
            "message_consumption": FailureCategory.COMMUNICATION,
            "context": FailureCategory.CONTEXT,
            "tool_dispatch": FailureCategory.TOOL_AUTHORIZATION,
            "observation": FailureCategory.ENVIRONMENT,
            "initialization": FailureCategory.ORCHESTRATION,
            "cleanup": FailureCategory.ENVIRONMENT,
        }.get(phase, FailureCategory.UNKNOWN)
    return _make(
        episode_id,
        category,
        phase or None,
        str(failure.get("message") or "execution failed"),
        str(failure.get("error_type") or "") or None,
        str(failure.get("agent_id") or "") or (turn.agent_id if turn else None),
        failure.get("step_index") if failure.get("step_index") is not None else (turn.step_index if turn else None),
        _component(category),
        f"turns[{turn.step_index - 1}].failure" if turn else "episode.failure",
        category in {
            FailureCategory.MODEL_INFERENCE,
            FailureCategory.CONTEXT,
            FailureCategory.ENVIRONMENT,
            FailureCategory.ORCHESTRATION,
        },
    )


def _same_failure_info(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(
        left.get(name) == right.get(name)
        for name in ("phase", "message", "error_type", "agent_id", "step_index")
    )


def _component(category: FailureCategory) -> str:
    return {
        FailureCategory.MODEL_INFERENCE: "model_backend",
        FailureCategory.INVALID_MODEL_OUTPUT: "action_parser",
        FailureCategory.COMMUNICATION: "message_board",
        FailureCategory.CONTEXT: "context_manager",
        FailureCategory.TOOL_AUTHORIZATION: "tool_dispatcher",
        FailureCategory.TOOL_EXECUTION: "tool",
        FailureCategory.ENVIRONMENT: "environment",
        FailureCategory.ORCHESTRATION: "orchestrator",
    }.get(category, "unknown")


def _make(
    episode_id: str,
    category: FailureCategory,
    phase: str | None,
    description: str,
    error_type: str | None,
    agent_id: str | None,
    step_index: int | None,
    component: str | None,
    evidence_ref: str | None,
    infrastructure_error: bool = False,
) -> FailureRecord:
    identity = json.dumps(
        [episode_id, category.value, phase, error_type, agent_id, step_index, description],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return FailureRecord(
        "failure-" + hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        episode_id,
        category,
        phase,
        description,
        error_type,
        agent_id,
        step_index,
        component,
        evidence_ref,
        infrastructure_error,
    )
