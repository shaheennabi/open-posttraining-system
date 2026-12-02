# People-agent prompts: five independent system prompts

This folder contains the prompt assets referenced by people-agent entries in ../scenario.json. The people_ namespace is significant: people_3 is not agent_3.

## ID-to-file mapping

| Agent ID | Name | Prompt file |
|---|---|---|
| people_1 | Nazneen | [people_1_nazneen.md](people_1_nazneen.md) |
| people_2 | Shahzad | [people_2_shahzad.md](people_2_shahzad.md) |
| people_3 | Nishat | [people_3_nishat.md](people_3_nishat.md) |
| people_4 | Rafiq | [people_4_rafiq.md](people_4_rafiq.md) |
| people_5 | Dilshad | [people_5_dilshad.md](people_5_dilshad.md) |

The prompt files remain the authoritative identity and instruction source. Their content is not duplicated here.

## How a prompt is attached to an agent

~~~python
from agents.registry import AgentRegistry

registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json"
)
nishat = registry.get("people_3")
print(nishat.name, len(nishat.system_prompt))
~~~

AgentRegistry resolves the configured relative path and uses PromptLoader to read the file as-is. Each prompt becomes part of only its matching AgentSpec; each episode then receives a separate AgentSession and context key. Cross-turn messages/context are maintained by agents/, never written back into these prompt assets.

## Editing and permissions

Update a prompt only when changing that agent's instructions. Update the roster separately when changing ID, kind, communication or tool grants. The board/dispatcher enforce permissions independently of prompt wording. If a prompt file is moved, fix its configured relative path and test that the right ID gets the right text.
