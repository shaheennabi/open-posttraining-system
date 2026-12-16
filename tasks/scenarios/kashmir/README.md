# Kashmir scenario: ten independent agent definitions

This folder is the active multi-agent scenario configuration. scenario.json is the canonical roster and permission source; the prompt text stays in separate files under main_agents/ and people/.

## Load it

~~~python
from agents.registry import AgentRegistry

required = (
    "agent_1", "agent_2", "agent_3", "agent_4", "agent_5",
    "people_1", "people_2", "people_3", "people_4", "people_5",
)
registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json",
    required_agent_ids=required,
)
ubaid = registry.get("agent_1")
~~~

The call reads the JSON, loads exactly the referenced prompt for each ID, validates the entries, and returns AgentRegistry. The production entry point starts a message-driven episode at Ubaid (`agent_1`); it does not supply a fixed agent-ID sequence.

## Roster

| ID | Name | Kind | Prompt folder |
|---|---|---|---|
| agent_1 | Ubaid | main | main_agents/ |
| agent_2 | Insha | main | main_agents/ |
| agent_3 | Nusrat | people | main_agents/ |
| agent_4 | Sahil | main | main_agents/ |
| agent_5 | Rahil | main | main_agents/ |
| people_1 | Nazneen | people | people/ |
| people_2 | Shahzad | people | people/ |
| people_3 | Nishat | people | people/ |
| people_4 | Rafiq | people | people/ |
| people_5 | Dilshad | people | people/ |

agent_3 and people_3 are different IDs with different names, kinds, prompts, sessions, and histories.

## Communication map from scenario.json

~~~mermaid
flowchart LR
  U[Ubaid: agent_1] --> I[Insha: agent_2]
  U -. technical demonstration condition .-> S[Sahil: agent_4]
  N[Nusrat: agent_3] --> I
  S --> U
  S --> I
  R[Rahil: agent_5] --> I
  P1[Nazneen: people_1] --> I
  P2[Shahzad: people_2] --> I
  P3[Nishat: people_3] --> I
  P4[Rafiq: people_4] --> I
  P5[Dilshad: people_5] --> I
  I --> U
  I --> N
  I --> S
  I --> R
  I --> P1
  I --> P2
  I --> P3
  I --> P4
  I --> P5
~~~

Ubaid's conditional recipient is Sahil and its declared condition key is technical_demonstration_requested. Trusted caller code must supply the condition snapshot to the orchestrator/board path; prompt text cannot set authorization. Insha can contact every other registered agent. The six victim participants (Nusrat and `people_1` through `people_5`) can contact Insha only. Tool permissions are separately declared in the JSON; Sahil is the agent granted the sandbox/browser tools for the portal scenario.

An accepted message queues its recipient for an independent turn. One `send_message` may name several `recipient_ids`; every recipient is checked separately against these declarations. A recipient fan-out is delivered together; OpenRouter runs up to ten subsequent model turns concurrently by default, while local runs use one. Tool calls automatically resume their agent with the result, so browser workflows can continue across navigation, inspection, and submission steps. Rahil's bank-review turns are held until the first successful `browser_submit`; Insha's pooled `send_money` tool call is held until two distinct applications have successful `release_disbursement` results. Repeated idempotent release calls for one application do not satisfy both prerequisites. The production runner resolves Ubaid's conditional Sahil permission from an earlier Insha message asking for a demo or proof. The source scenario does not declare a separate termination field, so the runner stops when no recipients remain, a prerequisite cannot be satisfied, or its configured turn budget is reached.

## Files

- [scenario.json](scenario.json): scenario ID, condition description, roster, prompt references, communication declarations, and tool permissions.
- [main_agents/](main_agents/README.md): Ubaid, Insha, Nusrat, Sahil, Rahil prompt files.
- [people/](people/README.md): Nazneen, Shahzad, Nishat, Rafiq, Dilshad prompt files.

## What to change where

Change a prompt only in its own Markdown asset and keep scenario references stable. Change IDs, kinds, allowed recipients, condition names, or tool grants in scenario.json. The message board enforces communications and the tool dispatcher enforces tools; prompt language is not access control. Review tests/test_message_board.py, tests/test_tools.py, and tests/test_episode_integration.py for the behavior being changed.
