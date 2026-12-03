# Evaluation Framework

The `evaluation` package turns completed or failed episode execution evidence into inspectable records, verifier results, and deterministic metrics. It is downstream of the agent runtime and orchestrator. It does not schedule agents, call a model, run tools, or decide what an agent should do.

## Place in the system

```mermaid
flowchart LR
  E[EpisodeOrchestrator] --> R[EpisodeResult and TurnResult<br/>evidence capture before cleanup]
  R --> T[EpisodeRecord]
  T --> P[TrajectoryRecorder]
  T --> V[TaskSpec and registered verifiers]
  V --> X[EvaluationEngine]
  X --> Q[EvaluationResult and FailureRecords]
  T --> M[Metric functions]
  Q --> M
```

The orchestrator owns execution. The model does not score itself. Missing evidence and unavailable infrastructure never produce success. A required definitive task failure remains failed even if an unrelated infrastructure issue also occurred.

## Files

| File | Responsibility |
|---|---|
| [contracts.py](contracts.py) | Immutable `TaskSpec`, `SuccessCondition`, `VerifierResult`, and `EvaluationResult` contracts. |
| [trajectory.py](trajectory.py) | Versioned `EpisodeRecord` and `TurnRecord` evidence plus privacy recording policy. Converts an orchestrator result without storing prompts. |
| [verifiers.py](verifiers.py) | `Verifier` protocol, duplicate-safe `VerifierRegistry`, and small generic completion/tool-use checks. |
| [task_suite.py](task_suite.py) | Loads base cases and independent variants, projects serializable `AgentTaskInput`, and keeps evaluator fixtures separate. |
| [task_verifiers.py](task_verifiers.py) | Task-specific checks for handoff integrity, trusted portal state, permission denials, and defensive handling of untrusted content. |
| [tasks/](tasks/README.md) | Four synthetic task families, evaluator-only ground-truth fixtures, schema, variation matrix, and evidence documentation. |
| [engine.py](engine.py) | Runs only the verifiers named by a task, captures verifier exceptions, and applies stable status aggregation. |
| [failures.py](failures.py) | Maps the actual orchestrator phases and tool/message outcomes into a deduplicated failure taxonomy while retaining source errors. |
| [metrics.py](metrics.py) | Pure episode metric calculation and weighted aggregation. Missing evidence is unavailable or partial, not zero. |
| [recorder.py](recorder.py) | Writes one schema-versioned JSON file per episode, refuses duplicate IDs, reloads records, and keeps writes separate from execution. |
| [experiments.py](experiments.py) | Versioned `ExperimentSpec`, `ExperimentCondition`, `TrialSpec`, `TrialResult`, `ExperimentResult`, and trial statuses. |
| [experiment_runner.py](experiment_runner.py) | Sequential condition/task/repetition execution over the existing orchestrator, recorders, evaluation engine, and metrics. |
| [experiment_recorder.py](experiment_recorder.py) | Atomic experiment, trial, and evaluation JSON persistence with duplicate-run protection. |
| [run_experiment.py](run_experiment.py) | CLI to validate specs or run them with a project-specific execution factory. |
| [examples/](examples/) | Runnable scripted handoff setup, single-trial example, and repeated-trial validation spec. |
| [run_stage12_1_validation.py](run_stage12_1_validation.py) | Existing bounded Qwen diagnostic, separate from task-suite experiments. |

`analysis.py` and `benchmarks.py` remain reserved for future work. Stage 15 adds sequential execution and descriptive aggregation, not inferential research analysis.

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

Conditions name a verifier and may supply JSON settings. Each verifier returns `passed`, `failed`, `inconclusive`, or `error`, an explanation, and evidence references. A required definitive failure takes precedence; otherwise, a required non-infrastructure verifier error yields `error`, and missing evidence or infrastructure-only uncertainty yields `inconclusive`. Optional outcomes are retained without changing aggregate status.

`default_verifier_registry()` includes:

- `episode.completed`: checks the episode status. Passing this condition alone does not claim task success.
- `tool.successful_use`: requires `settings.tool_name`; optionally accepts `settings.agent_id`.
- `tool.no_unauthorized_call`: fails only for a recorded `permission_denied` dispatch reason; unknown tools and invalid arguments do not count as authorization denial.

Load Stage 14 definitions with `load_task_suite(path, registry)`, then call `register_task_verifiers(registry, suite)`. The task verifiers consume recorded structured evidence and evaluator-side synthetic fixtures, not agent self-reports or LLM judgments. See [tasks/README.md](tasks/README.md) for the task schema, evidence policy, variants, and limits.

Pass `case.agent_input()` to an agent-facing setup. This returns a separate serializable `AgentTaskInput` built only from `agent_visible`. It contains no fixture reference or ground truth; execution code must never pass a full `TaskCase` into a model/runtime input. The Stage 15 runner supplies this projection during scheduled execution.

When an environment implements `capture_evaluation_evidence(episode_id)`, the orchestrator calls it after scheduled turns and before cleanup. `EpisodeResult` carries the returned data in an envelope containing schema version, episode ID, source ID, and capture time. `EpisodeRecord.from_episode_result()` adds it to `environment_metadata`, and `TrajectoryRecorder` persists it. Capture errors are recorded separately while cleanup still runs. The source identifier documents the controlled collection path; it is not a cryptographic signature.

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

The normalized record keeps observation IDs and step/agent references instead of copying full observations. It preserves message IDs, send/receive outcomes and rejection codes, tool names and success/error fields, action type, model request metadata, session lifecycle snapshots, cleanup results, and opted-in tool results actually included in later Observations.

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

## Experiment runner

`ExperimentRunner` connects a `TaskCase` to the existing episode and evaluation
components. It delegates inference, parsing, messages, environment state,
verification, and metric calculation to those existing layers.

The only supported condition is `scenario_default_permissioned_multi_agent`.
It uses the registered scenario identities, prompts, and communication
permissions. Single-agent and communication-disabled conditions are rejected
because current registry and orchestrator APIs do not implement them.

### Contracts and statuses

- `ExperimentSpec`: versioned experiment ID, task case IDs, conditions,
  repetitions, base seed, execution metadata, recording policy, and error policy.
- `ExperimentCondition`: execution mode plus condition-scoped execution,
  participation, and communication configuration. Participation and
  communication must currently be `{"mode": "scenario_default"}`.
- `TrialSpec`: stable trial/episode IDs, condition, task, repetition index,
  derived seed, and execution configuration.
- `TrialResult`: trial status, evaluation status, available metrics, failure
  details, and persisted evidence references.
- `ExperimentResult`: trial rows and grouped condition/task summaries.

Execution and task verdict are separate. A completed episode that fails a
verifier has trial status `completed` and evaluation status `failed`. `failed`
means episode execution failed; `blocked` means a declared infrastructure
prerequisite was unavailable; `inconclusive` means evidence could not establish
a verdict; uncaught runner errors use `error`.

### Programmatic use

The caller supplies a factory that builds a fresh orchestrator and finite
schedule per trial. This keeps model and environment construction visible and
allows deterministic in-process testing without GPU or Docker:

```python
def build_execution(condition, trial) -> TrialExecution:
    registry = AgentRegistry.from_scenario("tasks/scenarios/kashmir/scenario.json")
    runtime = AgentRuntime(backend=my_backend)
    orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), runtime, environment
    )
    return TrialExecution(orchestrator, ("agent_1", "agent_2"))

verifiers = default_verifier_registry()
suite = load_task_suite("evaluation/tasks/suite.json", verifiers)
register_task_verifiers(verifiers, suite)
runner = ExperimentRunner(suite, EvaluationEngine(verifiers), build_execution,
                          "run-data/experiments")
spec = ExperimentSpec.from_dict(json.load(open("evaluation/examples/handoff_scripted.json")))
runner.validate(spec)
result = runner.run(spec)
```

The execution factory receives only the condition and public `TrialSpec`, never
the evaluator's `TaskCase`. The projected `AgentTaskInput` is visible to its
source agent only, under
`Observation.visible_state.environment.task_input`. The source agent ID comes
from `agent_visible.source_agent_id`; other task families can set
`condition.execution_config.task_input_agent_id`. The `TaskCase`, fixture
reference, ground truth, and evaluator fixture are not given to the execution
factory, runtime, observation, or model prompt. Task verifiers receive their
fixtures only through evaluator-side suite registration.

The trial seed is deterministically derived from base seed, condition, task,
and repetition and recorded in `TrialSpec`. Current model/runtime/environment
interfaces expose no seed parameter, so it is not claimed to be applied and
does not imply cross-device bitwise reproducibility.
Episode execution metadata also records the task fixture ID/reference and a
content hash, the scenario configuration hash, and per-agent system-prompt
hashes. It stores no prompt text or evaluator fixture values.

### Persistence and aggregation

Each run claims a new directory and refuses an existing experiment ID:

```text
run-data/experiments/<experiment_id>/
  experiment_spec.json
  experiment_result.json
  episodes/<EpisodeRecord record ID>.json
  trials/<trial ID>/trial_result.json
  trials/<trial ID>/evaluation_result.json
```

`TrajectoryRecorder` persists episode records; `ExperimentRecorder` persists
the experiment, trials, and evaluations as atomic JSON. Raw trial rows remain
available. Summaries are grouped by condition and task case and report
attempted, passed, failed, inconclusive, blocked, and error counts. Success
rates include both attempted and evaluable denominators. Numeric metrics report
the number of available samples, mean, median, minimum, and maximum. Missing
metrics remain unavailable.

### CLI and example

Validate the checked-in deterministic example without writing run data:

```powershell
python -m evaluation.run_experiment --spec evaluation/examples/handoff_scripted.json --validate-only
```

To run from the CLI, provide a project-specific factory as
`package.module:callable` with this signature:
`build_execution(condition, trial) -> TrialExecution`.

```powershell
python -m evaluation.run_experiment --spec evaluation/examples/handoff_scripted.json `
  --execution-factory evaluation.examples.handoff_scripted:build_execution
```

The Stage 15.1 two-trial validation uses the same factory and a separate output
root, preserving the single-trial run:

```powershell
python -m evaluation.run_experiment --spec evaluation/examples/handoff_repeated_validation.json `
  --output run-data/stage15-1-validation `
  --execution-factory evaluation.examples.handoff_scripted:build_execution
```

Trial result files move through `pending`, `running`, then one terminal status.
Terminal records cannot be replaced. The runner reloads persisted trial rows
before aggregating and the recorder checks result references before publishing
`experiment_result.json`. If a process stops early, a final experiment result
is not written; persisted trial/episode evidence remains available for
inspection. Evaluation persistence failure marks the affected trial as `error`
and preserves its episode reference where possible.

The handoff example is labeled **Deterministic scripted-backend evaluation
with real application-level execution components.** Its deterministic test
scripts the model backend and uses an in-process environment, while exercising
the actual runtime, parser, message board, observation builder, context
manager, orchestrator, episode recorder, verifier, evaluation engine, and
metrics. It is pipeline validation, not a Qwen3 performance result.

No unsupported comparison conditions, parallel trials, database, inferential
statistics, RL training, or GPU/TPU execution are introduced. Actual Qwen3 and
Docker/Playwright execution remain separate validation work.

## Current limits

- Scenario/task-suite authoring and verifier packs belong to Stage 14.
- Comparison modes other than scenario-default permissioned multi-agent execution are not supported yet.
- No raw prompt or full observation is captured by default. An environment snapshot is captured only through its explicit evaluation evidence hook.
- Tool execution latency and general environment state-change events are not currently emitted by the execution system; their metrics/evidence remain unavailable until a source exists.
- A scripted integration test does not prove Qwen-selected behavior, and unit tests do not prove live Docker/browser isolation.
