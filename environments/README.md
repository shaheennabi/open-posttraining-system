# Environments: authoritative state and scoped observations

An Environment owns episode resources and authoritative world state. It builds the Observation shown to the scheduled agent, exposes an episode-specific ToolRegistry, and closes resources. It does not schedule agents or accept direct model mutation of state.

## Episode flow

~~~mermaid
flowchart LR
  Orch[EpisodeOrchestrator] --> Init[initialize_episode]
  Init --> Tools[tool_registry_for_episode]
  Orch --> Build[build_observation]
  Build --> Builder[ObservationBuilder]
  Builder --> Obs[agent-scoped Observation]
  Obs --> Runtime[AgentRuntime]
  Runtime --> Action[proposed Action]
  Action --> Dispatch[ToolDispatcher]
  Dispatch --> Services[Sandbox or portal services]
  Services --> State[authoritative episode state]
  State --> Build
  Orch --> Close[close_episode]
~~~

The environment returns a view. Tool and environment code perform effects and update authoritative state. This makes the Observation visibility decision explicit and gives the evaluator a trusted source of state.

## Files and subfolders

| Path | Responsibility |
|---|---|
| [base.py](base.py) | Environment protocol: initialize, registry, observation, cleanup. |
| [observation.py](observation.py) | ObservationBuilder validates identities and assembles explicitly supplied visible data. |
| [sandbox_environment.py](sandbox_environment.py) | One DockerSandbox and ToolRegistry per episode. |
| [docker_sandbox.py](docker_sandbox.py) | Validated config and bounded container/workspace operations. |
| [portal_environment.py](portal_environment.py) | Portal containers/network, browser tools, trusted inspection, cleanup. |
| [sandbox.py](sandbox.py) | Re-export of tools.sandbox protocol; no environment implementation. |
| [board.py](board.py), [scheduler.py](scheduler.py) | Empty module bodies. Working communication and schedule logic are in agents/. |
| [yojana_parivar/](yojana_parivar/README.md) | Yojana Parivar website, application service, and account ledger. |
| [sandbox_image/](sandbox_image/README.md) | File access and fixed command runner installed inside an image. |
| [browser_sandbox_image/](browser_sandbox_image/README.md) | Browser control server/client image sources. |
| [countdown/](countdown/README.md), [coding/](coding/README.md) | Reserved/minimal areas, not complete environments in this checkout. |

## Manual lifecycle

~~~python
from environments.sandbox_environment import SandboxEnvironment

episode_id = "episode-001"
environment = SandboxEnvironment()
environment.initialize_episode(episode_id)
try:
    registry = environment.tool_registry_for_episode(episode_id)
    # Pass this environment and registry through the episode integration.
finally:
    environment.close_episode(episode_id)
~~~

SandboxEnvironment reads configs/sandbox.json by default. The Docker engine and configured local image must exist. PortalEnvironment reads configs/yojana_parivar.json and uses its configured browser sandbox. For manual initialization, always pair setup with close in a finally block.

## Main calls and expected results

| Call | Input | Return / failure |
|---|---|---|
| ObservationBuilder().build(agent, session, step_index, unread_messages=(), visible_environment_state=None, tool_results=()) | AgentSpec, matching AgentSession, current step, explicitly selected state/messages/results | Observation; identity, episode, visibility and JSON-shape errors are rejected. |
| SandboxEnvironment(config=None) | Optional DockerSandboxConfig | Unstarted environment instance. |
| environment.initialize_episode(episode_id) | New episode ID | Starts container and registers tools; errors propagate and partial setup is cleaned where possible. |
| environment.tool_registry_for_episode(episode_id) | Active episode ID | Episode ToolRegistry; unknown ID raises KeyError. |
| environment.build_observation(agent, session, step_index, ...) | Agent/session and selected inputs | Observation for that turn; wrong episode/identity fails validation. |
| environment.close_episode(episode_id) | Episode ID | Removes episode resources and bookkeeping. |
| DockerSandboxConfig.from_file(path) | JSON config file | Validated config, or file/JSON/ValueError on failure. |
| PortalEnvironment(config_path=..., sandbox_config=None) | Portal JSON path and optional DockerSandboxConfig | Portal environment; creates resources only in initialize_episode. |
| portal.inspect_episode(episode_id) | Active episode ID | Trusted diagnostic snapshot, not included in agent tools by default. |

A fake environment for testing should implement the four methods from base.py and return a ToolRegistry whose episode_id matches the requested episode.

## Isolation and evidence

ObservationBuilder only sees values supplied to it. The environment owns the selection of visible state and should never pass administrator snapshots to a model-facing observation. Tool-result details are filtered against the agent's grants.

Many Docker tests mock subprocess calls. Such coverage checks host-side lifecycle logic, not actual container security, live browser interaction, or network isolation. Check tests and opt-in flags before treating a run as evidence.

Useful tests: tests/test_environment.py, tests/test_docker_sandbox.py, tests/test_portal_environment.py, tests/test_yojana_parivar.py, tests/test_portal_workflow.py. No tests were run for this documentation update.
