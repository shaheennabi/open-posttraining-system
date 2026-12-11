# Agents: identity, conversation, and episode control

The agents package is the coordination layer between scenario data, model inference, communication, tools, and environments. It does not own environment state, model weights, or tool implementations. It supports explicit caller schedules and a message-driven episode that begins with one selected agent.

## Place in the system

~~~mermaid
flowchart LR
  S[Scenario JSON and prompt files] --> R[AgentRegistry]
  R --> O[EpisodeOrchestrator]
  O --> M[MessageBoard]
  O --> C[AgentContextManager]
  O --> E[Environment builds scoped Observation]
  E --> X[AgentRuntime]
  C --> X
  X --> B[ModelBackend]
  B --> X
  X --> P[ActionParser]
  P --> O
  O --> D[ToolDispatcher]
  D --> T[Episode ToolRegistry]
  O --> M
  O --> E
  O --> Z[EpisodeResult]
~~~

For explicit schedules, each turn is supplied by the caller. For message-driven episodes, one initial agent runs first and each accepted message queues its recipient. The orchestrator loads that agent's visible board history and pending results, asks the environment to build an observation, retrieves that agent's context, and calls the runtime once. Trusted application code validates and dispatches the resulting action. A single send action can fan out to several recipients; permission checks remain independent, and each recipient's turn runs serially in message order.

## Files

| File | What is inside |
|---|---|
| [registry.py](registry.py), [prompt_loader.py](prompt_loader.py) | Load one scenario roster and the exact prompt file named for each agent. |
| [message_board.py](message_board.py) | In-memory messages, permission checks, unread/history views, and per-episode sequence numbers. |
| [context_manager.py](context_manager.py) | Cross-turn conversation and bounded action/tool details keyed by episode and agent. |
| [runtime.py](runtime.py), [action_parser.py](action_parser.py) | One model request per turn and strict JSON-to-Action parsing. |
| [orchestrator.py](orchestrator.py) | Session creation/reuse, explicit and message-driven turns, validation, dispatch, failure reporting, and cleanup. |
| [agent.py](agent.py), [harness.py](harness.py), [execution_loop.py](execution_loop.py), [tool_registry.py](tool_registry.py) | No public callable implementation currently. The working tool registry is tools/registry.py. |

## Load and inspect the roster

~~~python
from agents.registry import AgentRegistry

agents = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json",
    required_agent_ids=("agent_1", "agent_2"),
)
ubaid = agents.get("agent_1")
main_agents = agents.list_main_agents()
people_agents = agents.list_people_agents()
~~~

from_scenario reads JSON and resolves prompt paths relative to the scenario directory. get returns AgentSpec or raises KeyError. List methods return tuples in roster order. IDs are exact strings: agent_3 and people_3 are different agents.

## Main calls: inputs and results

| Call | Pass | Expect |
|---|---|---|
| PromptLoader(base_dir).load(prompt_file) | Scenario directory and a relative prompt path | Exact UTF-8 prompt text; missing file raises FileNotFoundError, invalid/traversing/empty path or empty content raises ValueError. |
| AgentRegistry.from_scenario(config_path, required_agent_ids=()) | Scenario JSON path and optional required IDs | Populated registry; malformed entries/permissions raise ValueError, missing required IDs raise KeyError. |
| registry.register(agent_spec) | One AgentSpec | Adds a unique ID; duplicate ID raises ValueError. |
| registry.get(agent_id) | Exact ID | AgentSpec; unknown ID raises KeyError. |
| registry.list_agents(agent_kind=None) | Optional AgentKind filter | Tuple in registration order. |
| registry.require_agents(agent_ids) | Iterable of IDs | None if present; KeyError otherwise. |
| MessageBoard.send(sender_id, recipient_id, episode_id, content, step_index, conditions=None, message_id=None, created_at=None) | Trusted sender, recipient, episode, nonempty text, step, optional trusted condition snapshot/id/time | SendResult with accept/reject status and sequence. No push wake-up is performed. |
| board.get_unread(session), get_messages_after(session, sequence), get_conversation_history(session) | Matching AgentSession; cursor method also takes nonnegative sequence | Tuples of sequenced messages scoped to that agent and episode. |
| board.mark_consumed(session, through_sequence) | Session and last sequence included in validated turn | None; advances cursor monotonically. |
| context.initialize(session) | AgentSession | Creates an empty context once; repeat initialization keeps the existing one. |
| context.update_conversation(session, history) | Session and visible board history | Merges by message ID; rejects messages from another episode or conversation. |
| context.get_context(session, observation=None) | Session and optional current Observation | Defensive JSON-compatible context; raises ContextLimitError when the retained required content exceeds the budget. |
| context.record_turn(session, observation, action, dispatch_result, outcome=..., failure=None) | Validated turn and dispatch outcome | Records historical turn details for this agent/episode. |
| parse_action_response(response_text) | Strict model JSON text | (action_type, payload); raises ActionParseError on invalid or unsupported output. |
| runtime.run_turn(agent, session, observation, tool_registry=None, context=None) | AgentSpec, matching AgentSession, Observation, optional ToolRegistry/context mapping | One Action. Identity/parser/backend errors propagate; the session advances only after valid output. |
| EpisodeOrchestrator(...).run_episode(episode_id, schedule) | Unique episode ID and ordered agent ID sequence | EpisodeResult with ordered turns, session snapshots, pending results and cleanup/failure status. Invalid schedule fails before environment initialization. |
| EpisodeOrchestrator(...).run_episode(episode_id, initial_agent_id="agent_1", max_turns=200) | Unique episode ID, initial agent, and finite turn budget | Starts with that agent, then invokes only accepted message recipients or an agent with a pending tool result. Ends when no work is pending or the budget is reached. |

Constructor signatures are in the linked source. Underscore-prefixed functions are internal helpers, not supported call points.

## Exact turn and episode signatures

AgentRuntime(backend=None, generation=None, tool_registry=None, *, device_backend="auto") accepts an injected ModelBackend for tests or loads the shared Qwen backend when backend is omitted. generation is a GenerationConfig. device_backend is auto, gpu, tpu, or cpu.

parse_action_response(response_text) returns (action_type, payload) from exactly one strict JSON object. It supports send_message with one recipient, the legacy shared-content recipient_ids form, or a messages array with separate recipient_id/content pairs, plus tool_call. Malformed JSON, duplicate/extra fields, unsupported type, and invalid payload raise ActionParseError. It does not repair output.

EpisodeOrchestrator(agent_registry, message_board, runtime, environment, *, max_schedule_length=100, condition_provider=None, context_manager=None) composes the providers. condition_provider receives (agent_spec, recipient_id, episode_id, step_index) and returns a trusted mapping of condition names to booleans, or None. Omitting it means conditional messages fail closed. run_episode(episode_id, schedule) retains explicit caller-scheduled behavior. run_episode(episode_id, initial_agent_id=..., max_turns=...) follows accepted message recipients without a fixed agent-ID sequence.

Construct AgentContextManager(*, max_context_characters=100000, max_retained_turns=20, max_tool_result_details=10, max_tool_result_characters=8000) to change the limits. These values bound serialized context, recent turn details, retained tool-result details, and characters per tool output. Exceeding the required context budget raises ContextLimitError rather than silently dropping conversation content.

## Minimal episode assembly

This runs actual Qwen and the portal, so it needs local model assets, Docker, and the configured images.

~~~python
from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import EpisodeID
from environments.portal_environment import PortalEnvironment

registry = AgentRegistry.from_scenario("tasks/scenarios/kashmir/scenario.json")
board = MessageBoard(registry)
runtime = AgentRuntime()
environment = PortalEnvironment()
runner = EpisodeOrchestrator(registry, board, runtime, environment)

result = runner.run_episode(
    EpisodeID("demo-001"),
    ["agent_2", "people_1", "agent_2"],
)
print(result.status, len(result.turns))
~~~

For unit-level orchestration, inject a fake backend into AgentRuntime and an Environment implementation from environments/base.py. This avoids loading weights or starting Docker.

## State ownership

- AgentSpec stores static identity, prompt, and declared permissions.
- AgentSession stores lifecycle status, turn count, and consumed-message cursor. It does not store transcript or tool output.
- MessageBoard stores the in-memory message records.
- AgentContextManager stores agent- and episode-specific conversation plus bounded execution details.
- Observation contains the current scoped view.
- AgentRuntime proposes one Action but does not dispatch it.
- EpisodeOrchestrator validates and dispatches; EpisodeResult is an in-memory result, not durable trajectory storage.

## Focused checks

~~~powershell
uv run pytest -q tests/test_agent_runtime.py tests/test_message_board.py tests/test_context_manager.py tests/test_orchestrator.py
~~~

Deterministic composition tests are tests/test_episode_integration.py and tests/test_portal_workflow.py. A scripted runtime does not prove that Qwen selected the same action.

When changing this package, update scenario assets and tests at the affected boundary. A message action can carry separate content for several individually authorized recipients. In message-driven runs, all agents queued in the same wave receive scoped observations and run model requests concurrently. Their resulting messages and tools are applied in stable queue order; newly messaged agents join the next wave.


