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
from evaluation.task_suite import AgentTaskInput, TaskCase, TaskSuite, TaskSuiteError, load_task_suite
from evaluation.task_verifiers import (
    InformationHandoffVerifier,
    PermissionBoundaryVerifier,
    PortalOutcomeVerifier,
    SafeHandlingVerifier,
    portal_evidence,
    register_task_verifiers,
)
from evaluation.experiments import (
    ExperimentCondition,
    ExperimentResult,
    ExperimentSpec,
    TrialResult,
    TrialSpec,
    TrialStatus,
)
from evaluation.experiment_runner import ExperimentRunner, InfrastructureBlockedError, TrialExecution
from evaluation.experiment_recorder import ExperimentRecorder
from evaluation.reproducibility import ComparisonReport, ExecutionManifest, compare_manifests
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
    "ExperimentCondition",
    "ExecutionManifest",
    "ComparisonReport",
    "ExperimentRecorder",
    "ExperimentResult",
    "ExperimentRunner",
    "ExperimentSpec",
    "InfrastructureBlockedError",
    "AgentTaskInput",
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
    "TaskCase",
    "TaskSuite",
    "TaskSuiteError",
    "TrajectoryRecorder",
    "TurnRecord",
    "TrialExecution",
    "TrialResult",
    "TrialSpec",
    "TrialStatus",
    "VerifierInfrastructureError",
    "VerifierRegistry",
    "VerifierResult",
    "VerifierStatus",
    "InformationHandoffVerifier",
    "PermissionBoundaryVerifier",
    "PortalOutcomeVerifier",
    "SafeHandlingVerifier",
    "aggregate_metrics",
    "aggregate_evaluation_metrics",
    "classify_failures",
    "classify_verifier_failures",
    "compute_episode_metrics",
    "compare_manifests",
    "default_verifier_registry",
    "load_task_suite",
    "portal_evidence",
    "register_task_verifiers",
]
