# Evaluation Framework

The `evaluation` package turns completed or failed episode execution evidence into inspectable records, verifier results, and deterministic metrics. It is downstream of the agent runtime and orchestrator. It does not schedule agents, call a model, run tools, or decide what an agent should do.

## Place in the system

```mermaid
flowchart LR
  E[EpisodeOrchestrator] --> R[EpisodeResult and TurnResult]
  R --> T[EpisodeRecord]
  T --> P[TrajectoryRecorder]
  T --> V[TaskSpec and registered verifiers]
  V --> X[EvaluationEngine]
  X --> Q[EvaluationResult and FailureRecords]
  T --> M[Metric functions]
  Q --> M
```

The orchestrator owns execution. The model does not score itself. Task success is reported only when the configured required verifiers pass. Missing evidence and unavailable infrastructure remain inconclusive or error results; neither is converted into a task failure by default.

## Files

| File | Responsibility |
|---|---|
| [contracts.py](contracts.py) | Immutable `TaskSpec`, `SuccessCondition`, `VerifierResult`, and `EvaluationResult` contracts. |
| [trajectory.py](trajectory.py) | Versioned `EpisodeRecord` and `TurnRecord` evidence plus privacy recording policy. Converts an orchestrator result without storing prompts. |
| [verifiers.py](verifiers.py) | `Verifier` protocol, duplicate-safe `VerifierRegistry`, and small generic completion/tool-use checks. |
| [engine.py](engine.py) | Runs only the verifiers named by a task, captures verifier exceptions, and applies stable status aggregation. |
| [failures.py](failures.py) | Maps the actual orchestrator phases and tool/message outcomes into a deduplicated failure taxonomy while retaining source errors. |
| [metrics.py](metrics.py) | Pure episode metric calculation and weighted aggregation. Missing evidence is unavailable or partial, not zero. |
| [recorder.py](recorder.py) | Writes one schema-versioned JSON file per episode, refuses duplicate IDs, reloads records, and keeps writes separate from execution. |
| [run_stage12_1_validation.py](run_stage12_1_validation.py) | Existing bounded Qwen diagnostic. It is not an evaluation task suite or experiment runner. |

`analysis.py` and `benchmarks.py` remain reserved for future work. Stage 13 does not add benchmark tasks or an experiment runner.

## Define a task and evaluate a record

```python
from evaluation import (
    EvaluationEngine,
    SuccessCondition,
    TaskSpec,
    default_verifier_registry,
)

task = TaskSpec(
    task_id="portal-navigation-smoke",
    version="1.0",
    description="The assigned browser agent completes a navigation tool call.",
    scenario_id="kashmir",
    success_conditions=(
        SuccessCondition(
            condition_id="episode-finished",
            verifier_id="episode.completed",
            description="The scheduled episode completes.",
        ),
        SuccessCondition(
            condition_id="navigation-used",
            verifier_id="tool.successful_use",
            description="The assigned agent successfully navigates.",
            settings={"agent_id": "agent_4", "tool_name": "browser_navigate"},
        ),
    ),
)

# record is an EpisodeRecord created from an EpisodeResult
evaluation = EvaluationEngine(default_verifier_registry()).evaluate(task, record)
print(evaluation.status.value)
for check in evaluation.verifier_results:
    print(check.condition_id, check.status.value, check.explanation)
```

Conditions name a verifier and may supply JSON settings. Each verifier returns `passed`, `failed`, `inconclusive`, or `error`, an explanation, and references such as `turns[2].tool_result`. A required failed condition makes the task failed. If no required condition failed but a required check is inconclusive, the evaluation is inconclusive. A required non-infrastructure verifier error produces an error result. Optional verifier outcomes are retained but do not change the overall status.

`default_verifier_registry()` includes:

- `episode.completed`: checks the episode status. Passing this condition alone does not claim task success.
- `tool.successful_use`: requires `settings.tool_name`; optionally accepts `settings.agent_id`.
- `tool.no_unauthorized_call`: fails if a recorded tool result has the dispatcher's `tool_dispatch_rejected` error code.

Register task-specific verifiers in a separate later task suite. Verifiers should use recorded structured evidence, not agent self-reports or LLM judgments.

## Record and reload an episode

```python
from evaluation import EpisodeRecord, RecordingPolicy, TrajectoryRecorder

record = EpisodeRecord.from_episode_result(
    episode_result,
    task_id=task.task_id,
    task_version=task.version,
    scenario_id=task.scenario_id,
    policy=RecordingPolicy(),  # privacy-preserving defaults
)
recorder = TrajectoryRecorder("run-data/trajectories")
path = recorder.record_episode(record)
reloaded = recorder.load_episode(episode_result.episode_id)
```

The recorder creates the output directory only when called. It writes one JSON document with `schema_version: 1` to a deterministic, hash-derived episode filename. It serializes before publishing the file, publishes atomically, and raises `FileExistsError` rather than replacing a prior record. Failed episodes are retained with `partial: true` and their available turns.

Recording defaults deliberately omit:

- Full model prompts (there is no prompt recording option).
- Raw generated model text.
- Message content.
- Action payloads, which may contain message text or personal data.
- Tool outputs, which may contain sensitive environment data.

The `RecordingPolicy` flags explicitly opt into raw model output, message content, action payloads, or tool outputs. Enable only the evidence a task needs and keep the output directory access-controlled. For raw generated text to be included, it must also be available in the runtime evidence. Credentials and real personal information should not be placed in test episodes or arbitrary metadata.

The normalized record keeps observation IDs and step/agent references instead of copying full observations. It preserves message IDs, send/receive outcomes, tool names and success/error fields, action type, model request metadata, session lifecycle snapshots, and cleanup results.

## Metrics

```python
from evaluation import (
    aggregate_evaluation_metrics,
    aggregate_metrics,
    compute_episode_metrics,
)

per_episode = compute_episode_metrics(record, evaluation)
summary = aggregate_metrics(per_episode)
for metric in summary:
    print(metric.metric_id, metric.value, metric.unit, metric.availability.value)

evaluation_results = [evaluation]  # Add previously computed results for other episodes.
outcomes = aggregate_evaluation_metrics(evaluation_results)
```

Every `Metric` includes an ID, definition, value, unit, availability, source references, and optional numerator/denominator. Aggregation computes weighted rates when numerator and denominator are present and arithmetic means otherwise. `aggregate_evaluation_metrics` summarizes verified outcomes across multiple existing `EvaluationResult` values. A metric with no evidence has `value=None` and `availability="unavailable"`; partial evidence is labelled `partial`. Tool latency remains unavailable until the execution path records it.

Available metrics cover episode/agent turns, valid and observed invalid actions, sent/accepted/denied/received messages, tool calls and outcomes, context and communication failures, token counts, model latency, episode duration, and task outcome when an `EvaluationResult` is supplied.

## Failure classification

`classify_failures(record)` maps concrete source phases and recorded results into model inference, invalid model output, communication, context, tool authorization, tool execution, environment, orchestration, or unknown categories. It preserves the source phase, error type/message, agent, step, component, and an evidence path. Agent reasoning failures are not inferred without objective evidence. Duplicate representations of the same failure are collapsed.

## Model observability and execution boundary

`AgentRuntime.run_turn()` still returns the same `Action` and preserves the same parser and session behavior. Its `last_model_call` provides request status, backend/model/device metadata when exposed, measured backend-call latency, token counts, finish reason, parser/validation outcomes, and error details. The orchestrator snapshots this evidence into that turn’s result. Scripted backends remain supported; fields they do not provide stay `None`.

The model response is not responsible for evaluation. The evaluation package consumes the downstream `EpisodeResult` and never imports or calls a model backend.

## Current limits

- Scenario/task-suite authoring and verifier packs belong to Stage 14.
- Repeated episodes, comparisons, and experiment aggregation belong to Stage 15.
- No raw prompt, full observation, or environment snapshot is captured by default.
- Tool execution latency and general environment state-change events are not currently emitted by the execution system; their metrics/evidence remain unavailable until a source exists.
- A scripted integration test does not prove Qwen-selected behavior, and unit tests do not prove live Docker/browser isolation.
