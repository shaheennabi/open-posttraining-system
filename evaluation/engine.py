"""Deterministic evaluation of recorded episode evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone

from evaluation.contracts import (
    EvaluationResult,
    EvaluationStatus,
    SuccessCondition,
    TaskSpec,
    VerifierResult,
    VerifierStatus,
)
from evaluation.failures import classify_failures, classify_verifier_failures
from evaluation.trajectory import EpisodeRecord
from evaluation.verifiers import VerifierInfrastructureError, VerifierRegistry


class EvaluationEngine:
    """Run only the verifiers named by a task and aggregate their explicit results."""

    def __init__(self, verifiers: VerifierRegistry) -> None:
        if not isinstance(verifiers, VerifierRegistry):
            raise TypeError("verifiers must be a VerifierRegistry")
        self.verifiers = verifiers

    def evaluate(
        self,
        task: TaskSpec,
        episode: EpisodeRecord,
        *,
        evaluated_at: datetime | None = None,
    ) -> EvaluationResult:
        if not isinstance(task, TaskSpec) or not isinstance(episode, EpisodeRecord):
            raise TypeError("evaluate requires a TaskSpec and EpisodeRecord")
        if episode.task_id is not None and episode.task_id != task.task_id:
            raise ValueError("episode record task_id does not match the TaskSpec")
        if episode.task_version is not None and episode.task_version != task.version:
            raise ValueError("episode record task_version does not match the TaskSpec")
        if task.scenario_id and episode.scenario_id and task.scenario_id != episode.scenario_id:
            raise ValueError("episode record scenario_id does not match the TaskSpec")

        results = tuple(self._verify(task, item, episode) for item in task.success_conditions)
        status = aggregate_status(results)
        timestamp = evaluated_at or datetime.now(timezone.utc)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("evaluated_at must be timezone-aware")
        evaluated = timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        identity = json.dumps(
            [task.task_id, task.version, episode.episode_id],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        evaluation_id = "evaluation-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
        failures = tuple(
            item.to_dict()
            for item in (
                *classify_failures(episode),
                *classify_verifier_failures(episode.episode_id, results),
            )
        )
        return EvaluationResult(
            evaluation_id=evaluation_id,
            task_id=task.task_id,
            task_version=task.version,
            episode_id=episode.episode_id,
            status=status,
            verifier_results=results,
            evaluated_at=evaluated,
            failures=failures,
            metadata={"aggregation": "required-definitive-failure-then-required-error-then-inconclusive"},
        )

    def _verify(
        self, task: TaskSpec, condition: SuccessCondition, episode: EpisodeRecord
    ) -> VerifierResult:
        try:
            verifier = self.verifiers.get(condition.verifier_id)
        except KeyError as exc:
            return VerifierResult(
                condition.verifier_id,
                condition.condition_id,
                VerifierStatus.ERROR,
                str(exc),
                condition.required,
                error_type="UnknownVerifierError",
            )
        try:
            result = verifier.verify(task, condition, episode)
            if not isinstance(result, VerifierResult):
                raise TypeError("verifier must return a VerifierResult")
            if result.verifier_id != condition.verifier_id or result.condition_id != condition.condition_id:
                raise ValueError("verifier result IDs do not match the configured condition")
            return replace(result, required=condition.required)
        except VerifierInfrastructureError as exc:
            return VerifierResult(
                condition.verifier_id,
                condition.condition_id,
                VerifierStatus.ERROR,
                str(exc),
                condition.required,
                infrastructure_error=True,
                error_type=type(exc).__name__,
            )
        except Exception as exc:
            return VerifierResult(
                condition.verifier_id,
                condition.condition_id,
                VerifierStatus.ERROR,
                str(exc),
                condition.required,
                error_type=type(exc).__name__,
            )


def aggregate_status(results: tuple[VerifierResult, ...]) -> EvaluationStatus:
    """Required failures are definitive; errors and missing evidence are not success."""
    required = [item for item in results if item.required]
    if not required:
        return EvaluationStatus.ERROR
    if any(item.status is VerifierStatus.FAILED for item in required):
        return EvaluationStatus.FAILED
    if any(item.status is VerifierStatus.ERROR and not item.infrastructure_error for item in required):
        return EvaluationStatus.ERROR
    if any(
        item.status is VerifierStatus.INCONCLUSIVE
        or (item.status is VerifierStatus.ERROR and item.infrastructure_error)
        for item in required
    ):
        return EvaluationStatus.INCONCLUSIVE
    return EvaluationStatus.PASSED
