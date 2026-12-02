# Countdown environment: package marker only

This folder contains only __init__.py, which marks the directory as a Python package. There is no CountdownEnvironment class, task parser, action handler, observation builder, verifier, or command.

The matching data files are in [tasks/countdown/](../../tasks/countdown/README.md). No loader connects those JSONL files to this folder, and agents/orchestrator.py does not branch on Countdown.

## Future integration boundary

A real task environment should implement the methods in environments/base.py:
- initialize_episode(episode_id)
- tool_registry_for_episode(episode_id)
- build_observation(agent, session, step_index, unread_messages=(), visible_environment_state=None, tool_results=())
- close_episode(episode_id)

It must also validate the Countdown answer against authoritative task state and expose an explicit outcome. No API can be called from this directory today. tests/test_environment.py covers the generic interface, not Countdown rules.
