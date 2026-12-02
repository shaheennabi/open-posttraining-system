# Scenarios: rosters and agent prompt assets

Each scenario folder contains the configuration and prompt files needed to create a group of independent AgentSpec definitions. This directory is data only; no Python module automatically discovers scenarios.

## Scenario loading path

~~~mermaid
flowchart LR
  Caller[caller passes scenario JSON path] --> Registry[AgentRegistry.from_scenario]
  Json[roster, kinds, permissions, prompt paths] --> Registry
  Registry --> Loader[PromptLoader with scenario folder as base]
  Prompts[one prompt file per agent] --> Loader
  Loader --> Specs[registered AgentSpec values]
  Specs --> Episode[orchestrator receives registry and explicit schedule]
~~~

## Current child

- [kashmir/](kashmir/README.md) contains the active scenario: scenario.json, five main-agent prompts, and five people-agent prompts.
- No other scenario folder is present currently.

## Load and inspect

~~~python
from agents.registry import AgentRegistry

registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json",
    required_agent_ids=("agent_1", "agent_2"),
)
agent = registry.get("agent_1")
print(agent.name, agent.agent_kind)
~~~

Pass the JSON path explicitly. Prompt paths inside the file are relative to that JSON's directory. from_scenario returns AgentRegistry; duplicate IDs, undefined conditional permission names, malformed entries, and invalid prompts raise an error. It does not decide when conditions become true.

## Add a scenario

Create one scenario directory with a JSON roster and prompt assets. Keep identity, prompt path, communication permissions, tool grants, and kind on the same roster entry. Declare each conditional rule name under conditions. Then add tests for correct prompt mapping and allow/deny behavior. There is no scenario-discovery API or global configuration merge.
