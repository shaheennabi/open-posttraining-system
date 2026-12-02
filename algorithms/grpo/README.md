# GRPO: reserved algorithm area

This folder contains only .gitkeep. There is no Python source, objective, config schema, trainer, or command to call.

GRPO is a possible future policy-update method, downstream of rollout collection and authoritative reward assignment. No current code produces a GRPO batch or imports this directory.

There is no supported API. Do not expect a GRPOTrainer or infer training support from the folder name. A future implementation must define how completions are grouped by prompt, how rewards are verified and normalized, what happens for equal or missing rewards, which tokens are masked, and how the objective reduces across tokens and sequences. It should consume prepared samples rather than start environments.

Add objective and integration tests with the implementation: hand-computable groups, zero-variance rewards, masks/padding, non-finite values, and gradients. Update this README with exact signatures and output fields when those callables exist.
