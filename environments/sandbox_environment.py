"""Minimal episode lifecycle for the Docker sandbox and agent-specific observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.types import AgentSession, AgentSpec, Message, Observation
from environments.docker_sandbox import DEFAULT_CONFIG_PATH, DockerSandbox, DockerSandboxConfig
from environments.observation import ObservationBuilder
from tools.contracts import ToolResult
from tools.registry import ToolRegistry
from tools.sandbox_tools import initial_sandbox_tools


@dataclass
class _EpisodeResources:
    sandbox: DockerSandbox
    tool_registry: ToolRegistry


class SandboxEnvironment:
    """Create and close one Docker sandbox per episode without running the episode."""

    def __init__(self, config: DockerSandboxConfig | None = None) -> None:
        self._config = config or DockerSandboxConfig.from_file(DEFAULT_CONFIG_PATH)
        if not isinstance(self._config, DockerSandboxConfig):
            raise TypeError("config must be a DockerSandboxConfig")
        self._episodes: dict[str, _EpisodeResources] = {}
        self._observation_builder = ObservationBuilder()

    def initialize_episode(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip() or episode_id != episode_id.strip():
            raise ValueError("episode_id must be a non-empty identifier without surrounding whitespace")
        if episode_id in self._episodes:
            raise ValueError(f"episode is already initialized: {episode_id}")
        sandbox = DockerSandbox(episode_id, self._config)
        sandbox.start()
        try:
            registry = ToolRegistry(episode_id=episode_id)
            for tool in initial_sandbox_tools(sandbox):
                registry.register(tool)
        except Exception as exc:
            try:
                sandbox.close()
            except Exception as cleanup_error:
                raise RuntimeError(f"tool registration failed and sandbox cleanup also failed: {cleanup_error}") from exc
            raise
        self._episodes[episode_id] = _EpisodeResources(sandbox, registry)

    def tool_registry_for_episode(self, episode_id: str) -> ToolRegistry:
        return self._episode(episode_id).tool_registry

    def build_observation(
        self,
        agent: AgentSpec,
        session: AgentSession,
        step_index: int,
        unread_messages: Sequence[Message] = (),
        visible_environment_state: Mapping[str, Any] | None = None,
        tool_results: Sequence[ToolResult] = (),
    ) -> Observation:
        if not isinstance(session, AgentSession):
            raise TypeError("session must be an AgentSession")
        self._episode(session.episode_id)
        return self._observation_builder.build(
            agent=agent,
            session=session,
            step_index=step_index,
            unread_messages=unread_messages,
            visible_environment_state=visible_environment_state,
            tool_results=tool_results,
        )

    def close_episode(self, episode_id: str) -> None:
        resources = self._episodes.get(episode_id)
        if resources is None:
            return
        resources.sandbox.close()
        del self._episodes[episode_id]

    def _episode(self, episode_id: str) -> _EpisodeResources:
        try:
            return self._episodes[episode_id]
        except KeyError as exc:
            raise KeyError(f"episode is not initialized: {episode_id}") from exc
