# PPO: reserved algorithm area

This folder is a placeholder for Proximal Policy Optimization. It contains no Python file, objective, trainer, config reader, or command. The name does not imply PPO updates are available in this project.

## Where PPO would fit

~~~mermaid
flowchart LR
  Rollouts[prepared policy samples] --> Ratios[new and old log probabilities]
  Ratios --> Objective[clipped policy objective]
  Rollouts --> Value[optional value objective]
  Objective --> Update[future learner update]
  Value --> Update
~~~

No current code produces these inputs for this folder or calls into a PPO implementation.

## Call status

There is no supported import or call. Do not construct a hypothetical PPO trainer. The live system can run agent episodes through agents/orchestrator.py, but that does not train model parameters.

## Contract needed before implementation

Define batch fields and tensor dimensions, the policy/value model assumptions, whether clipping and reductions are token-level or sequence-level, mask behavior, optimizer ownership, and the update result. Keep environment execution and rollout collection outside the objective. Add tests with tiny fixed tensors whose clipped loss can be checked manually, including padding, empty/masked cases, numerical stability, and gradients.
