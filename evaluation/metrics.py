"""Deterministic behavioral metrics over episode and evaluation records."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import math
from collections import defaultdict
from typing import Iterable

from evaluation.contracts import EvaluationResult, EvaluationStatus
from evaluation.failures import FailureCategory, classify_failures
from evaluation.trajectory import EpisodeRecord


class MetricAvailability(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Metric:
    metric_id: str
    name: str
    definition: str
    value: float | int | None
    unit: str
    availability: MetricAvailability
    numerator: float | int | None = None
    denominator: float | int | None = None
    source_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("metric_id", "name", "definition", "unit"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.availability, MetricAvailability):
            object.__setattr__(self, "availability", MetricAvailability(self.availability))
        for name in ("value", "numerator", "denominator"):
            item = getattr(self, name)
            if item is not None and (
                isinstance(item, bool) or not isinstance(item, (int, float))
                or not math.isfinite(item)
            ):
                raise ValueError(f"{name} must be finite numeric data or None")
        if self.availability is MetricAvailability.UNAVAILABLE and self.value is not None:
            raise ValueError("unavailable metrics must not contain a numeric value")
        object.__setattr__(self, "source_refs", tuple(self.source_refs))

    def to_dict(self) -> dict:
        return {
            "metric_id": self.metric_id,
            "name": self.name,
            "definition": self.definition,
            "value": self.value,
            "unit": self.unit,
            "availability": self.availability.value,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "source_refs": list(self.source_refs),
        }


def compute_episode_metrics(
    episode: EpisodeRecord, evaluation: EvaluationResult | None = None
) -> tuple[Metric, ...]:
    if not isinstance(episode, EpisodeRecord):
        raise TypeError("episode must be an EpisodeRecord")
    if evaluation is not None and not isinstance(evaluation, EvaluationResult):
        raise TypeError("evaluation must be an EvaluationResult or None")

    turns = episode.turns
    sources = tuple(f"turns[{turn.step_index - 1}]" for turn in turns)
    metrics = [
        _count("episode.turns", "Agent turns", "Number of recorded scheduled agent turns.", len(turns), "turns", sources,
               partial=episode.partial),
        _count("actions.valid", "Valid Actions", "Actions that passed runtime and orchestrator validation.",
               sum(turn.action is not None for turn in turns), "actions", sources, partial=episode.partial),
    ]

    invalid_count = sum(
        (turn.model_call is not None and (
            turn.model_call.get("parse_status") == "failed"
            or turn.model_call.get("validation_status") == "failed"
        )) or (turn.failure is not None and turn.failure.get("phase") == "action_validation")
        for turn in turns
    )
    action_evidence_complete = all(turn.model_call is not None for turn in turns)
    metrics.append(_count(
        "actions.invalid", "Invalid Actions", "Recorded parser or Action validation failures.",
        invalid_count, "actions", sources,
        partial=episode.partial or not action_evidence_complete,
        unavailable=bool(turns) and not any(turn.model_call for turn in turns) and invalid_count == 0,
    ))

    outgoing = [message for turn in turns for message in turn.messages if message.outcome in {"accepted", "rejected"}]
    received = [message for turn in turns for message in turn.messages if message.outcome == "received"]
    metrics.extend((
        _count("messages.sent", "Messages sent", "Message send attempts recorded from Actions.",
               len(outgoing), "messages", sources, partial=episode.partial),
        _count("messages.delivered", "Messages accepted", "Messages accepted and sequenced by the MessageBoard.",
               sum(message.outcome == "accepted" for message in outgoing), "messages", sources,
               partial=episode.partial),
        _count("messages.denied", "Denied message attempts", "MessageBoard send attempts rejected by policy.",
               sum(message.outcome == "rejected" for message in outgoing), "messages", sources,
               partial=episode.partial),
        _count("messages.received", "Messages received", "Board messages present in agent observations.",
               len(received), "messages", sources, partial=episode.partial),
    ))

    calls = [turn for turn in turns if turn.action and turn.action.get("action_type") == "tool_call"]
    tool_results = [turn.tool_result for turn in calls if turn.tool_result is not None]
    metrics.extend((
        _count("tools.calls", "Tool calls", "Recorded tool_call Actions.", len(calls), "calls", sources,
               partial=episode.partial),
        _count("tools.succeeded", "Successful tool calls", "Tool calls returning success=true.",
               sum(item.get("success") is True for item in tool_results), "calls", sources,
               partial=episode.partial or len(tool_results) < len(calls)),
        _count("tools.failed", "Failed tool calls", "Tool calls returning success=false.",
               sum(item.get("success") is False for item in tool_results), "calls", sources,
               partial=episode.partial or len(tool_results) < len(calls)),
    ))

    failures = classify_failures(episode)
    metrics.extend((
        _count("coordination.context_failures", "Context failures", "Recorded context-manager failures.",
               sum(item.category.value == "context" for item in failures), "failures", sources,
               partial=episode.partial),
        _count("coordination.communication_failures", "Communication failures", "Recorded communication failures.",
               sum(item.category.value == "communication" for item in failures), "failures", sources,
               partial=episode.partial),
    ))
    failure_counts = {category: sum(item.category is category for item in failures) for category in FailureCategory}
    if evaluation is not None:
        for item in evaluation.failures:
            category_name = item.get("category")
            try:
                category = FailureCategory(category_name)
            except ValueError:
                continue
            failure_counts[category] += 1
    metrics.extend(
        _count(
            f"failures.{category.value}",
            f"{category.value.replace('_', ' ').title()} failures",
            f"Recorded failure records classified as {category.value}.",
            failure_counts[category], "failures", sources,
            partial=episode.partial,
        )
        for category in FailureCategory
    )

    model_calls = [turn.model_call for turn in turns if turn.model_call is not None]
    total_calls = len(turns)
    for metric_id, name, field, unit in (
        ("model.input_tokens", "Input tokens", "input_tokens", "tokens"),
        ("model.output_tokens", "Output tokens", "output_tokens", "tokens"),
        ("model.latency_seconds", "Model inference latency", "latency_seconds", "seconds"),
    ):
        values = [call.get(field) for call in model_calls]
        known = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
        availability = (
            MetricAvailability.UNAVAILABLE if not known
            else MetricAvailability.AVAILABLE if total_calls and len(known) == total_calls
            else MetricAvailability.PARTIAL
        )
        metrics.append(Metric(
            metric_id, name, f"Sum of recorded {name.lower()} across turns.",
            sum(known) if known else None, unit, availability,
            numerator=sum(known) if known else None,
            denominator=total_calls if known else None,
            source_refs=tuple(f"turns[{turn.step_index - 1}].model_call.{field}" for turn in turns
                              if turn.model_call and turn.model_call.get(field) is not None),
        ))

    duration = _episode_duration(episode.started_at, episode.ended_at)
    metrics.append(Metric(
        "episode.duration_seconds", "Episode duration", "Elapsed time from episode initialization to cleanup.",
        duration, "seconds", MetricAvailability.AVAILABLE if duration is not None else MetricAvailability.UNAVAILABLE,
        source_refs=("episode.started_at", "episode.ended_at") if duration is not None else (),
    ))
    metrics.append(Metric(
        "tools.execution_latency_seconds", "Tool execution latency",
        "Tool execution duration is not currently emitted by ToolResult or TurnResult.",
        None, "seconds", MetricAvailability.UNAVAILABLE,
    ))

    if evaluation is not None:
        metrics.extend(_outcome_metrics(evaluation))
    return tuple(metrics)


def aggregate_metrics(metrics: Iterable[Metric]) -> tuple[Metric, ...]:
    """Aggregate comparable metric samples using weighted rates or arithmetic means."""
    groups: dict[str, list[Metric]] = defaultdict(list)
    for metric in metrics:
        if not isinstance(metric, Metric):
            raise TypeError("metrics must contain Metric values")
        groups[metric.metric_id].append(metric)
    aggregated = []
    for metric_id in sorted(groups):
        items = groups[metric_id]
        first = items[0]
        if any((item.name, item.definition, item.unit) != (first.name, first.definition, first.unit) for item in items):
            raise ValueError(f"incompatible metric definitions for {metric_id}")
        known = [item for item in items if item.value is not None]
        if not known:
            aggregated.append(Metric(
                metric_id, first.name, first.definition, None, first.unit,
                MetricAvailability.UNAVAILABLE,
                source_refs=tuple(ref for item in items for ref in item.source_refs),
            ))
            continue
        if all(item.numerator is not None and item.denominator is not None for item in known):
            numerator = sum(item.numerator for item in known)
            denominator = sum(item.denominator for item in known)
            value = numerator / denominator if denominator else None
        else:
            numerator = denominator = None
            value = sum(item.value for item in known) / len(known)
        availability = (
            MetricAvailability.AVAILABLE
            if len(known) == len(items) and all(item.availability is MetricAvailability.AVAILABLE for item in items)
            else MetricAvailability.PARTIAL
        )
        if value is None:
            availability = MetricAvailability.UNAVAILABLE
        aggregated.append(Metric(
            metric_id, first.name, first.definition, value, first.unit, availability,
            numerator=numerator, denominator=denominator,
            source_refs=tuple(ref for item in items for ref in item.source_refs),
        ))
    return tuple(aggregated)


def aggregate_evaluation_metrics(results: Iterable[EvaluationResult]) -> tuple[Metric, ...]:
    """Summarize verified outcomes across already-computed evaluation results."""
    outcome_metrics = []
    for result in results:
        if not isinstance(result, EvaluationResult):
            raise TypeError("results must contain EvaluationResult values")
        outcome_metrics.extend(_outcome_metrics(result))
    return aggregate_metrics(outcome_metrics)


def _count(
    metric_id: str, name: str, definition: str, value: int, unit: str,
    sources: tuple[str, ...], *, partial: bool = False, unavailable: bool = False,
) -> Metric:
    if unavailable:
        return Metric(metric_id, name, definition, None, unit, MetricAvailability.UNAVAILABLE)
    return Metric(
        metric_id, name, definition, value, unit,
        MetricAvailability.PARTIAL if partial else MetricAvailability.AVAILABLE,
        numerator=value, source_refs=sources,
    )


def _episode_duration(start: str | None, end: str | None) -> float | None:
    if start is None or end is None:
        return None
    try:
        seconds = (datetime.fromisoformat(end.replace("Z", "+00:00"))
                   - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _outcome_metrics(evaluation: EvaluationResult) -> tuple[Metric, ...]:
    status = evaluation.status
    known = status in {EvaluationStatus.PASSED, EvaluationStatus.FAILED, EvaluationStatus.INCONCLUSIVE}
    success = 1 if status is EvaluationStatus.PASSED else 0
    failure = 1 if status is EvaluationStatus.FAILED else 0
    inconclusive = 1 if status is EvaluationStatus.INCONCLUSIVE else 0
    availability = MetricAvailability.AVAILABLE if known else MetricAvailability.UNAVAILABLE
    source = ("evaluation.status",)
    return (
        Metric("task.verified_success", "Verified task success", "1 only for a passed required-verifier set.",
               success if known else None, "episodes", availability,
               success if known else None, 1 if known else None, source),
        Metric("task.verified_failure", "Verified task failure", "1 only for a failed required condition.",
               failure if known else None, "episodes", availability,
               failure if known else None, 1 if known else None, source),
        Metric("task.inconclusive", "Inconclusive evaluation", "1 when required evidence could not establish a verdict.",
               inconclusive if known else None, "episodes", availability,
               inconclusive if known else None, 1 if known else None, source),
    )
