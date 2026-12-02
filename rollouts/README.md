# Rollouts: reserved collection package

The current files collector.py, sampler.py, scheduler.py, and worker.py each contain only a module docstring. There is no sampler, worker, collector API, persistent trajectory store, or rollout command.

## Intended place in the training path

~~~mermaid
flowchart LR
  Task[task selection] --> Sample[future sample scheduler]
  Sample --> Episode[agent and environment episode]
  Episode --> Record[ordered rollout record]
  Record --> Reward[verified outcome]
  Reward --> Algorithm[training objective]
~~~

This path is not wired today. EpisodeOrchestrator accepts a finite explicit list of agent IDs and returns EpisodeResult in memory. It does not use rollouts/scheduler.py or turn its result into a durable training trajectory. core/trajectory.py is also a placeholder.

## Manual use

There is no supported import or end-to-end command from this package. Use agents/orchestrator.py for the current explicit episode path.

## Before implementing collection

Define episode/step/agent identity, ordering, partial-episode handling, duplicate submission, concurrency, storage durability, failures, and backpressure. Keep agent conversation history distinct from training rollout records. Add deterministic tests that assert order, stop conditions, retries, and handling of failed tool/environment steps before connecting a learner.
