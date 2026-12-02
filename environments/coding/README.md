# Coding environment: reserved placeholder

This folder contains only .gitkeep. It has no coding task, sandbox integration, test runner, verifier, or Environment implementation. There is no callable or command to use.

The reusable sandbox building blocks are in environments/sandbox_environment.py and environments/sandbox_image/. They do not by themselves define a coding benchmark. A coding task still needs an input Observation, an isolated per-episode workspace, allowed tool permissions, a trusted test command/verifier, bounded stdout/stderr, timeout handling, and cleanup.

When implemented, conform to the Environment protocol in environments/base.py and verify success from test results or trusted state, never from the agent's self-report alone. Keep hidden tests and scoring state out of the agent Observation. Add deterministic tests for successful solution, near miss, timeout, invalid path, and cleanup between episodes.
