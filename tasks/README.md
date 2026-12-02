# Tasks: scenario assets and evaluation inputs

This folder holds scenario/task data, not task execution code. The implemented multi-agent input is the Kashmir roster and ten separate prompt files. The Countdown train.jsonl and heldout.jsonl files are empty placeholders and are not wired to the episode orchestrator.

## Data path

~~~mermaid
flowchart LR
  Json[scenario.json] --> Registry[AgentRegistry.from_scenario]
  Prompts[separate prompt files] --> Loader[PromptLoader]
  Loader --> Specs[AgentSpec values]
  Registry --> Specs
  Specs --> Runtime[scheduled AgentRuntime turn]
  Data[empty Countdown JSONL placeholders] -. no current loader .-> Future[future task/evaluation path]
~~~

## Folders

- [scenarios/](scenarios/README.md) contains rosters and prompt assets.
- [scenarios/kashmir/](scenarios/kashmir/README.md) is the ten-agent scenario.
- [countdown/](countdown/README.md) contains empty train and held-out JSONL files.
- [scam_kyc/](scam_kyc/README.md) is a tracked placeholder without examples or loader.

This folder contains no Python modules or shared Task class.

## Load the implemented scenario

~~~python
from agents.registry import AgentRegistry

agents = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json",
    required_agent_ids=("agent_1", "agent_2"),
)
ubaid = agents.get("agent_1")
print(ubaid.name, ubaid.agent_kind)
~~~

Pass the path to the scenario JSON. Prompt paths inside it are resolved relative to that scenario folder. Use registry.get(id), list_agents(), list_main_agents(), or list_people_agents() to inspect loaded specs.

## What code reads today

AgentRegistry.from_scenario validates roster entries, IDs, kinds, permissions, conditions and prompt files. PromptLoader reads the corresponding prompt without rewriting it. The orchestrator later receives the populated registry and a schedule.

No current source reads tasks/countdown/train.jsonl or heldout.jsonl. scam_kyc/ has no task records. There is no general Task model, dataset reader, task runner, verifier, or evaluation suite here.

## Editing task data

For a new scenario, keep the roster in one JSON file and each prompt in its own referenced asset. Declare every conditional permission name and supply condition truth only through trusted caller code. For datasets, document each JSONL field and split policy before introducing a reader. Keep all applicant and bank information synthetic.

Relevant code coverage is in tests/test_message_board.py, tests/test_tools.py, tests/test_agent_runtime.py, and tests/test_episode_integration.py. No tests were run for this README update.

