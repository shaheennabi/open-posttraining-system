# Recovery RL experiments: placeholder

This folder contains only .gitkeep. It defines no recovery task, experiment config, runner, result store, or test.

The name suggests research on recovery after an error, but no recovery policy or task semantics are implemented in this directory. There is no current API or command.

A real experiment should define the initial task, what constitutes a recoverable failure, which corrective actions are allowed, how success is verified from authoritative state, and how repeated runs are compared. Record the exact model/scenario/environment configuration and preserve failures. Do not infer these details from the folder name or add a second episode orchestrator here.
