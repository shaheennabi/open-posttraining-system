# Rewards: reserved verifier and reward package

This package has three Python files—base.py, reward_functions.py, and verifiers.py—and each currently contains only a module docstring. No verifier, reward function, interface, result schema, or command is available to call.

## Intended position

~~~mermaid
flowchart LR
  Episode[EpisodeResult and trusted environment snapshot] --> Verify[future task verifier]
  Verify --> Evidence[explicit success evidence]
  Evidence --> Reward[future reward mapping]
  Reward --> Batch[future training sample]
~~~

No current code calls this package from EpisodeOrchestrator, and no score is attached to EpisodeResult. A natural-language statement from the agent is not authoritative evidence.

## Verifier and reward have different jobs

A verifier answers whether task conditions are satisfied, preferably from trusted environment state. A reward maps observed/verified behavior to a learning signal. Keeping them separate lets evaluation report outcomes even when no training algorithm exists.

## Manual use and future contract

There is no supported import such as verify_episode(...) yet. A future verifier should state which task/config and environment record it accepts, how missing state is handled, and what evidence it returns. A reward function should state the mapping and numeric range. Tests should cover success, failure, boundary conditions, missing state, and conflicts between agent claims and world state.

Task-specific rules belong near their task/environment contract; shared implementations belong here only when their inputs and outputs are genuinely reusable. No tests were run for this README update.
