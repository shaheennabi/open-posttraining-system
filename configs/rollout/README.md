# Rollout configs: reserved location

Only .gitkeep is present. There is no rollout configuration file, schema, loader, or command here.

The current EpisodeOrchestrator receives its schedule as a Python argument. It does not read configs/rollout/ and the rollouts package currently contains no implemented sampler or collector.

There is no value to pass or result to retrieve from this directory today. If rollout configuration is introduced, define how it controls task sampling, turn limits, termination, model identity, and reproducibility, then implement a typed loader and validation tests together. Keep collection settings distinct from optimizer settings.
