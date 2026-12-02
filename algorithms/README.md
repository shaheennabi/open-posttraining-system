# Algorithms: post-training objective code

This folder is intended for model-update algorithms. It is downstream of rollout collection and reward/evaluation: an algorithm consumes a prepared batch and computes parameter updates. It is not part of the live agent turn path.

## Current contents

- [losses.py](losses.py) contains only a module docstring; it defines no objective function.
- [grpo/](grpo/README.md), [ppo/](ppo/README.md), and [sft/](sft/README.md) are empty placeholders.

There is no trainer, optimizer loop, algorithm config reader, command-line entry point, or policy-update API here today. The model forward pass in models/ is inference code, not a training algorithm.

## Intended place in a future training flow

~~~mermaid
flowchart LR
  Episode[environment and agents produce episodes] --> Collect[rollout collection]
  Collect --> Verify[task verifier and reward]
  Verify --> Batch[prepared training batch]
  Batch --> Objective[algorithm objective]
  Objective --> Update[learner and optimizer]
  Update --> Save[checkpoint]
~~~

Several boxes in this future flow are not connected in this repository. The current multi-agent episode orchestrator does not send EpisodeResult to this folder.

## What to pass when an API exists

No call is available to copy/import from algorithms today. A future objective must define its exact inputs: tensor shapes, token masks, old/reference policy log-probabilities if needed, reward/advantage conventions, reduction, and output fields. A future trainer should accept an explicit batch/config and return a documented update result rather than starting an environment or deciding task permissions.

## Existing nearby coverage

tests/test_loss_grad.py exercises the specific helper imported by that test; it does not establish a trainer in algorithms/losses.py. Read its import and assertions before using it as evidence for this folder.

When implementing an objective, add a small hand-computable numerical case, mask/edge cases, finite-value checks, and a gradient check. Keep rollout, verifier, learner, and checkpoint responsibilities separate.
