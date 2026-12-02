# Core: shared records and type boundaries

The core package is the vocabulary shared across agents, tools, environments, and orchestration. It defines data shapes, validation, and JSON serialization; it does not run episodes or persist records.

## How records fit together

~~~mermaid
flowchart LR
  Spec[AgentSpec: static definition] --> Session[AgentSession: episode lifecycle]
  Msg[Message: sender to recipient] --> Obs[Observation: scoped input]
  Session --> Obs
  Obs --> Act[Action: proposed output]
  Act --> Dispatch[Trusted validation and dispatch]
  Session -. snapshot .-> Result[EpisodeResult and TurnResult]
  Env[Environment state transition] -. result today .-> Result
~~~

There are no EnvironmentEvent or Trajectory record definitions in core today. core/trajectory.py is a module docstring only; the orchestrator returns ordered TurnResult records inside EpisodeResult.

## Files

- [types.py](types.py): identifiers, enums, communication rules, AgentSpec, AgentSession, Message, Observation, Action.
- [protocols.py](protocols.py): module docstring only; no shared protocol definitions.
- [config.py](config.py): module docstring only; no shared config model.
- [trajectory.py](trajectory.py): module docstring only; no trajectory record or persistence API.

## Records you will pass

| Type | Responsibility and key fields |
|---|---|
| AgentID, EpisodeID, MessageID, ObservationID, ActionID | NewType aliases around strings. Static type checkers can distinguish them; runtime checks validate the string values. |
| AgentKind, SessionStatus | String enums for main/people agent kinds and ready/active/completed/failed lifecycle. |
| ConditionalCommunicationRule | Frozen declaration of a recipient, condition name, and allow/deny value. Trusted board code evaluates conditions. |
| CommunicationPermissions | Immutable allow/block/conditional recipient lists. Declares policy; does not send or authorize a message itself. |
| AgentSpec | Frozen static definition: identity, name, kind, system prompt, communication permissions, tool permissions. |
| AgentSession | Mutable per-agent-per-episode state: status, turn count, consumed-message cursor. No transcript or tool result history. |
| Message | Frozen addressed communication record with episode, sender, recipient, content, step and aware timestamp. |
| Observation | Frozen snapshot for one agent/episode/step with JSON-compatible visible state and addressed messages. |
| Action | Frozen structured proposal tied to an Observation ID and originating agent/episode/step. |

## Construct and round-trip records

~~~python
from core.types import AgentSession, SessionStatus

session = AgentSession(agent_id="agent_1", episode_id="episode-001")
session.session_status = SessionStatus.ACTIVE
session.increment_turn()
session.consume_through(3)

payload = session.to_dict()
restored = AgentSession.from_dict(payload)
~~~

For other records, use to_dict() for a JSON-compatible mapping and the corresponding from_dict(mapping) classmethod to restore a validated record. Timestamps are serialized as ISO-8601 strings and must be timezone-aware. Construction freezes nested JSON-compatible mappings/sequences so later edits to the original input do not change the record.

## Validation calls

| Call | What to pass | Result |
|---|---|---|
| CommunicationPermissions.from_dict(data) | Allowed, blocked and conditional recipient fields | Validated frozen permission record; invalid or duplicate entries raise ValueError. |
| AgentSpec.from_dict(data) | Serialized static agent definition | AgentSpec; invalid kind, prompt, identity or permission fields raise ValueError. |
| AgentSession.increment_turn() | No arguments | Increments the nonnegative integer turn count. |
| AgentSession.consume_through(sequence) | Nonnegative integer sequence | Advances the cursor only; attempting to move it backward has no effect. |
| Message.from_dict(data) | Serialized Message | Message with parsed aware datetime. |
| Observation.from_dict(data) | Serialized Observation mapping | Observation; rejects messages for another recipient/episode or from a future step. |
| Action.validate_against(observation) | Expected source Observation | None on matching provenance; ValueError if action source/identity/step differs. |

Constructors validate record shape and provenance, not task policy. Supported action types are checked by agents/action_parser.py; tool permission and execution are checked by tools/dispatcher.py; communication authorization is checked by agents/message_board.py.

## Package boundaries

agents creates and moves these records. tools consumes Action and AgentSpec to authorize tools. environments creates the Observation from selected authoritative state. models/adapters.py contains a separate model request/response interface and should not be mixed into core agent records.

There is no dedicated test_core_types.py in the current tree. Constructor/serialization behavior is covered indirectly by agent, tool, environment and episode tests. tests/test_trajectory.py is empty. When adding a new record, define its owner, invariants, JSON round trip, and consumers before adding fields. Preserve the distinction between static definition, lifecycle state, conversation history, and authoritative environment state.
