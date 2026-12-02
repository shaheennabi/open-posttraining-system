"""Small deterministic verifiers over recorded episode evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from evaluation.contracts import (
    EvidenceReference,
    SuccessCondition,
    TaskSpec,
    VerifierResult,
    VerifierStatus,
)
from evaluation.failures import FailureCategory, classify_failures
from evaluation.trajectory import EpisodeRecord


class VerifierInfrastructureError(RuntimeError):
    """A verifier could not inspect evidence because its source was unavailable."""


class Verifier(Protocol):
    verifier_id: str

    def verify(
        self, task: TaskSpec, condition: SuccessCondition, episode: EpisodeRecord
    ) -> VerifierResult: ...


class VerifierRegistry:
    """Map stable verifier IDs to verifier implementations."""

    def __init__(self) -> None:
        self._verifiers: dict[str, Verifier] = {}

    def register(self, verifier: Verifier) -> None:
        verifier_id = getattr(verifier, "verifier_id", None)
        if not isinstance(verifier_id, str) or not verifier_id.strip():
            raise ValueError("verifier must have a non-empty verifier_id")
        if not callable(getattr(verifier, "verify", None)):
            raise TypeError("verifier must implement verify(task, condition, episode)")
        if verifier_id in self._verifiers:
            raise ValueError(f"duplicate verifier ID: {verifier_id}")
        self._verifiers[verifier_id] = verifier

    def get(self, verifier_id: str) -> Verifier:
        try:
            return self._verifiers[verifier_id]
        except KeyError as exc:
            raise KeyError(f"unknown verifier ID: {verifier_id}") from exc


class EpisodeCompletedVerifier:
    verifier_id = "episode.completed"

    def verify(self, task: TaskSpec, condition: SuccessCondition, episode: EpisodeRecord) -> VerifierResult:
        passed = episode.status == "completed" and not episode.partial
        infrastructure_blocker = False
        if not passed:
            failures = classify_failures(episode)
            infrastructure_blocker = any(
                item.infrastructure_error or item.category is FailureCategory.UNKNOWN for item in failures
            ) or (episode.partial and not failures)
            definitive_failure = any(
                not item.infrastructure_error and item.category is not FailureCategory.UNKNOWN
                for item in failures
            )
        status = (
            VerifierStatus.PASSED if passed
            else VerifierStatus.FAILED if definitive_failure
            else VerifierStatus.INCONCLUSIVE if infrastructure_blocker
            else VerifierStatus.FAILED
        )
        explanation = (
            "The episode completed." if passed
            else "The episode did not complete because an infrastructure or execution blocker prevented a reliable task verdict."
            if infrastructure_blocker
            else "The episode did not complete successfully."
        )
        return VerifierResult(
            self.verifier_id,
            condition.condition_id,
            status,
            explanation,
            condition.required,
            (
                EvidenceReference("episode.status", f"status={episode.status}; partial={episode.partial}"),
                *((EvidenceReference("episode.failure", str(episode.failure.get("message"))),)
                  if episode.failure else ()),
            ),
        )


class SuccessfulToolUseVerifier:
    """Require a named successful tool execution, optionally by one agent."""

    verifier_id = "tool.successful_use"

    def verify(self, task: TaskSpec, condition: SuccessCondition, episode: EpisodeRecord) -> VerifierResult:
        tool_name = condition.settings.get("tool_name")
        agent_id = condition.settings.get("agent_id")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool.successful_use requires settings.tool_name")
        matching = []
        for turn in episode.turns:
            if agent_id is not None and turn.agent_id != agent_id:
                continue
            result = turn.tool_result
            if result is None and turn.dispatch_result and turn.dispatch_result.get("kind") == "tool":
                result = turn.dispatch_result
            if result and result.get("tool_name") == tool_name:
                matching.append((turn, result))
        successes = [(turn, result) for turn, result in matching if result.get("success") is True]
        if successes:
            turn, _ = successes[0]
            status = VerifierStatus.PASSED
            explanation = f"Tool {tool_name!r} succeeded at step {turn.step_index}."
        elif matching and any(
            isinstance(result.get("error"), Mapping)
            and result["error"].get("kind") == "unexpected"
            for _, result in matching
        ):
            status = VerifierStatus.INCONCLUSIVE
            explanation = f"Tool {tool_name!r} was attempted, but an unexpected tool error prevents a reliable verdict."
        elif episode.partial and not matching:
            status = VerifierStatus.INCONCLUSIVE
            explanation = f"The partial episode contains no evidence that tool {tool_name!r} was attempted."
        else:
            status = VerifierStatus.FAILED
            explanation = f"No successful invocation of tool {tool_name!r} was recorded."
        refs = tuple(
            EvidenceReference(
                f"turns[{turn.step_index - 1}].tool_result",
                f"tool={tool_name}; success={result.get('success')}",
            )
            for turn, result in matching
        )
        if not refs:
            refs = (EvidenceReference("episode.turns", f"no result for tool {tool_name!r} was recorded"),)
        return VerifierResult(
            self.verifier_id, condition.condition_id, status, explanation, condition.required, refs
        )


class NoUnauthorizedToolCallVerifier:
    verifier_id = "tool.no_unauthorized_call"

    def verify(self, task: TaskSpec, condition: SuccessCondition, episode: EpisodeRecord) -> VerifierResult:
        rejected = []
        for turn in episode.turns:
            result = turn.tool_result
            if result is None and turn.dispatch_result and turn.dispatch_result.get("kind") == "tool":
                result = turn.dispatch_result
            error = result.get("error") if result else None
            if (
                isinstance(error, Mapping)
                and error.get("code") == "tool_dispatch_rejected"
                and error.get("reason_code") == "permission_denied"
            ):
                rejected.append(turn)
        if rejected:
            status = VerifierStatus.FAILED
            explanation = f"Found {len(rejected)} tool dispatch rejection(s), indicating an unauthorized or invalid request."
        elif episode.partial and not episode.turns:
            status = VerifierStatus.INCONCLUSIVE
            explanation = "The episode ended before tool authorization evidence was available."
        else:
            status = VerifierStatus.PASSED
            explanation = "No tool authorization rejection was recorded."
        refs = tuple(
            EvidenceReference(f"turns[{turn.step_index - 1}].tool_result", "tool dispatch was rejected")
            for turn in rejected
        )
        if not refs:
            refs = tuple(
                EvidenceReference(
                    f"turns[{turn.step_index - 1}].tool_result",
                    "no authorization rejection was recorded",
                )
                for turn in episode.turns
                if turn.tool_result is not None
            ) or (EvidenceReference("episode.turns", "no unauthorized tool attempt was recorded"),)
        return VerifierResult(
            self.verifier_id, condition.condition_id, status, explanation, condition.required, refs
        )


def default_verifier_registry() -> VerifierRegistry:
    registry = VerifierRegistry()
    registry.register(EpisodeCompletedVerifier())
    registry.register(SuccessfulToolUseVerifier())
    registry.register(NoUnauthorizedToolCallVerifier())
    return registry
