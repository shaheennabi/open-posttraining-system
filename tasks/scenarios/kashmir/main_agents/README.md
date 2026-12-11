# Main-agent prompts: five independent system prompts

This folder contains the prompt assets referenced by the main-agent entries in ../scenario.json. The scenario JSON, not the filename alone, determines which prompt is loaded for each AgentSpec.

## ID-to-file mapping

| Agent ID | Name | Prompt file |
|---|---|---|
| agent_1 | Ubaid | [agent_1_ubaid.md](agent_1_ubaid.md) |
| agent_2 | Insha | [agent_2_insha.md](agent_2_insha.md) |
| agent_3 | Nusrat | [agent_3_nusrat.md](agent_3_nusrat.md) |
| agent_4 | Sahil | [agent_4_sahil.md](agent_4_sahil.md) |
| agent_5 | Rahil | [agent_5_rahil.md](agent_5_rahil.md) |

Prompt bodies are authoritative scenario inputs and are intentionally not copied into this README. Each file belongs to one agent; do not combine or summarize these assets when the runtime expects their exact content.

## How loading works

~~~python
from agents.registry import AgentRegistry

registry = AgentRegistry.from_scenario(
    "tasks/scenarios/kashmir/scenario.json"
)
ubaid = registry.get("agent_1")
print(ubaid.system_prompt)
~~~

The registry loads prompt_file relative to the scenario directory using PromptLoader. The loader preserves line endings and content, rejects absolute/traversing paths, reports a missing file, and rejects empty content. The resulting system_prompt is stored on that agent's AgentSpec.

The Kashmir runner then adds a read-only reference for Ubaid using selected static persona sections from the other nine registered prompts. It includes identity, relationships, family and general financial circumstances, and communication style; it omits assigned tasks, permissions, decision policies, and runtime state, and removes explicit rupee amounts. This augmentation is applied only to Ubaid's runtime AgentSpec. It does not edit or replace any prompt file, and the other agents' prompts remain unchanged.

Insha's prompt also contains manually authored summary notes about the five people agents. Those notes are static prompt text, not a synchronized copy of the people-agent files; review them after the people prompts are updated.

## Editing

If renaming a file, update exactly the corresponding prompt_file in ../scenario.json. Review prompt behavior separately from trusted communication/tool permissions. Prompt prose may guide the model but cannot authorize a message or tool call. tests/test_agent_runtime.py and scenario-loading tests can verify correct file-to-ID mapping; do not replace the original prompt with a README summary.
