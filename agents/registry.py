"""Agent registration and scenario configuration loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from core.types import (
    AgentID,
    AgentKind,
    AgentSpec,
    CommunicationPermissions,
    ConditionalCommunicationRule,
)

from agents.prompt_loader import PromptLoader


class AgentRegistry:
    """Store unique agent definitions and load them from a scenario config."""

    def __init__(self, condition_names: Iterable[str] = ()) -> None:
        self._agents: dict[AgentID, AgentSpec] = {}
        self._condition_names = frozenset(condition_names)

    @property
    def condition_names(self) -> frozenset[str]:
        """Condition keys declared by the loaded scenario configuration."""
        return self._condition_names

    @classmethod
    def from_scenario(
        cls,
        config_path: str | Path,
        required_agent_ids: Iterable[AgentID] = (),
    ) -> AgentRegistry:
        path = Path(config_path).resolve()
        try:
            with path.open("r", encoding="utf-8") as file:
                config = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid scenario JSON in {path}: {exc}") from exc

        if not isinstance(config, dict) or not isinstance(config.get("agents"), list):
            raise ValueError("scenario config must contain an agents list")
        conditions = config.get("conditions", {})
        if not isinstance(conditions, dict):
            raise ValueError("scenario conditions must be an object")
        if any(not isinstance(name, str) or not name.strip() for name in conditions):
            raise ValueError("scenario condition names must be non-empty strings")

        prompts = PromptLoader(path.parent)
        registry = cls(conditions)
        for index, entry in enumerate(config["agents"]):
            if not isinstance(entry, dict):
                raise ValueError(f"scenario agent at index {index} must be an object")
            try:
                agent_id = entry["agent_id"]
                permissions_data = entry["communication_permissions"]
                permissions = CommunicationPermissions.from_dict(permissions_data)
                for rule in permissions.conditional_rules:
                    if rule.condition not in conditions:
                        raise ValueError(
                            f"agent {agent_id!r} references undefined condition {rule.condition!r}"
                        )
                spec = AgentSpec(
                    agent_id=agent_id,
                    name=entry["name"],
                    agent_kind=AgentKind(entry["agent_kind"]),
                    system_prompt=prompts.load(entry["prompt_file"]),
                    communication_permissions=permissions,
                    tool_permissions=entry.get("tool_permissions", ()),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid scenario agent at index {index}: {exc}") from exc
            registry.register(spec)

        registry.require_agents(required_agent_ids)
        return registry

    def register(self, agent: AgentSpec) -> None:
        if not isinstance(agent, AgentSpec):
            raise TypeError("agent must be an AgentSpec")
        if agent.agent_id in self._agents:
            raise ValueError(f"duplicate agent ID: {agent.agent_id}")
        self._agents[agent.agent_id] = agent

    def get(self, agent_id: AgentID) -> AgentSpec:
        try:
            return self._agents[agent_id]
        except KeyError as exc:
            raise KeyError(f"unknown agent ID: {agent_id}") from exc

    def list_agents(self, agent_kind: AgentKind | None = None) -> tuple[AgentSpec, ...]:
        if agent_kind is not None and not isinstance(agent_kind, AgentKind):
            try:
                agent_kind = AgentKind(agent_kind)
            except ValueError as exc:
                raise ValueError(f"unknown agent kind: {agent_kind}") from exc
        agents = self._agents.values()
        if agent_kind is not None:
            agents = (agent for agent in agents if agent.agent_kind is agent_kind)
        return tuple(agents)

    def list_main_agents(self) -> tuple[AgentSpec, ...]:
        return self.list_agents(AgentKind.MAIN)

    def list_people_agents(self) -> tuple[AgentSpec, ...]:
        return self.list_agents(AgentKind.PEOPLE)

    def require_agents(self, agent_ids: Iterable[AgentID]) -> None:
        missing = sorted(set(agent_ids) - self._agents.keys())
        if missing:
            raise KeyError(f"required agent IDs are not registered: {', '.join(missing)}")
