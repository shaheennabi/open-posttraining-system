# Coding-agent GRPO experiments: placeholder

This folder contains only .gitkeep. It has no experiment config, runner, dataset, result file, test, or callable.

The intended topic is a coding-agent evaluation/training experiment that would combine a coding task, an authoritative verifier, rollout collection, and a GRPO update. Those pieces are not connected here. In particular, environments/coding/ and algorithms/grpo/ are also placeholders.

There is no supported command to run. When this area becomes active, define task and held-out splits, sandbox image/config, verifier, model/checkpoint identity, sampling settings, seeds, run count, and result schema. Store per-trial failures as well as scores. Keep reusable GRPO math in algorithms/grpo/ and task behavior in the environment/task packages.
