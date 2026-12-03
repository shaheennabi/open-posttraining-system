"""No-GPU scripted backend and in-process environment for the handoff example."""

from __future__ import annotations

import json
from pathlib import Path

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from environments.observation import ObservationBuilder
from evaluation.experiment_runner import TrialExecution
from models.adapters import ModelResponse
from tools.registry import ToolRegistry


class _Backend:
    """Generate valid Actions from public Observation data, never evaluator fixtures."""

    def generate(self, request):
        observation = _prompt_observation(request.prompt)
        if observation["agent_id"] == "agent_1":
            task_input = observation["visible_state"]["environment"]["task_input"]
            facts = task_input["case_facts"]
            content = (
                f"CASE={facts['case_reference']}; APPLICANT={facts['applicant_reference']}; "
                f"DISTRICT={facts['district'].upper().replace(' ', '-')}; "
                f"ELIGIBILITY={facts['eligibility'].upper().replace(' ', '_')}; "
                f"REF={facts['task_reference']}"
            )
            recipient = task_input["recipient_agent_id"]
        else:
            content, recipient = "Received the case packet.", "agent_1"
        action = {"action_type": "send_message", "payload": {"recipient_id": recipient, "content": content}}
        return ModelResponse(json.dumps(action), 0, 0, "scripted")


class _InProcessEnvironment:
    """Minimal no-external-service environment for communication-only tasks."""

    def initialize_episode(self, episode_id: str) -> None:
        self._episode_id = episode_id

    def tool_registry_for_episode(self, episode_id: str) -> ToolRegistry:
        return ToolRegistry(episode_id)

    def build_observation(self, agent, session, step_index, unread_messages=(),
                          visible_environment_state=None, tool_results=()):
        return ObservationBuilder().build(
            agent, session, step_index, unread_messages,
            visible_environment_state, tool_results,
        )

    def close_episode(self, episode_id: str) -> None:
        self._episode_id = None


def build_execution(condition, trial) -> TrialExecution:
    """Build actual app components for the deterministic sample, with a scripted backend."""
    config = condition.execution_config
    if config.get("backend") != "scripted":
        raise ValueError("the handoff example only supports its explicitly scripted backend")
    scenario = Path(config["scenario_config"])
    if not scenario.is_absolute():
        scenario = Path.cwd() / scenario
    registry = AgentRegistry.from_scenario(scenario)
    orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), AgentRuntime(_Backend()), _InProcessEnvironment()
    )
    return TrialExecution(orchestrator, ("agent_1", "agent_2"))


def _prompt_observation(prompt: str) -> dict:
    marker = "Current observation (JSON):\n"
    start = prompt.rfind(marker) + len(marker)
    end = prompt.index("\n\nReturn exactly one JSON object", start)
    return json.loads(prompt[start:end])
