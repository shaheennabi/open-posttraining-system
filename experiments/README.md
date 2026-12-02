# Experiments: reserved for reproducible run definitions

This folder is empty today. It contains no experiment config, runner, trial loop, result writer, or CLI.

## How it fits later

~~~mermaid
flowchart LR
  Config[immutable experiment config] --> Runner[repeat task episodes]
  Runner --> Evaluation[verifiers and metrics]
  Evaluation --> Results[per-trial result records]
  Results --> Compare[analysis across model/config runs]
~~~

The current EpisodeOrchestrator can run one caller-supplied schedule. It does not repeat episodes, sample a task suite, aggregate metrics, or persist experiment records.

## Child folders

- [coding_agent_grpo/](coding_agent_grpo/README.md): empty placeholder for that experiment family.
- [recovery_rl/](recovery_rl/README.md): empty placeholder for recovery-related experiments.

## Manual use

There is no entry point or supported command to run from this directory.

## What a reproducible experiment needs

Record the code revision, model checkpoint and tokenizer, scenario/task version, environment image/config, seed, generation settings, verifier version, metric values, and failure details for each trial. Keep trial orchestration here, task semantics/verifiers in their own packages, and algorithm updates under algorithms/. Do not duplicate environment behavior or tool permission enforcement inside an experiment script.
