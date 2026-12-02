"""Evaluation contracts and evidence processing; task suites and runners are separate."""

from evaluation.contracts import (
    EvaluationResult,
    EvaluationStatus,
    EvidenceReference,
    SuccessCondition,
    TaskSpec,
    VerifierResult,
    VerifierStatus,
)
from evaluation.engine import EvaluationEngine
from evaluation.failures import (
    FailureCategory,
    FailureRecord,
    classify_failures,
    classify_verifier_failures,
)
from evaluation.metrics import (
    Metric,
    MetricAvailability,
    aggregate_evaluation_metrics,
    aggregate_metrics,
    compute_episode_metrics,
)
from evaluation.recorder import TrajectoryRecorder
from evaluation.trajectory import EpisodeRecord, RecordingPolicy, TurnRecord
from evaluation.verifiers import (
    EpisodeCompletedVerifier,
    NoUnauthorizedToolCallVerifier,
    SuccessfulToolUseVerifier,
    VerifierInfrastructureError,
    VerifierRegistry,
    default_verifier_registry,
)

__all__ = [
    "EpisodeCompletedVerifier",
    "EpisodeRecord",
    "EvaluationEngine",
    "EvaluationResult",
    "EvaluationStatus",
    "EvidenceReference",
    "FailureCategory",
    "FailureRecord",
    "Metric",
    "MetricAvailability",
    "NoUnauthorizedToolCallVerifier",
    "RecordingPolicy",
    "SuccessCondition",
    "SuccessfulToolUseVerifier",
    "TaskSpec",
    "TrajectoryRecorder",
    "TurnRecord",
    "VerifierInfrastructureError",
    "VerifierRegistry",
    "VerifierResult",
    "VerifierStatus",
    "aggregate_metrics",
    "aggregate_evaluation_metrics",
    "classify_failures",
    "classify_verifier_failures",
    "compute_episode_metrics",
    "default_verifier_registry",
]
