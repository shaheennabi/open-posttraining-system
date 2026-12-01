"""Registration and trusted capability views for tools."""

from __future__ import annotations

from core.types import AgentSpec, EpisodeID

from tools.contracts import Tool, ToolSpec


class ToolRegistry:
    """Store unique tools; permissions remain part of each AgentSpec."""

    def __init__(self, episode_id: EpisodeID | None = None) -> None:
        if episode_id is not None and (not isinstance(episode_id, str) or not episode_id.strip()):
            raise ValueError("episode_id must be a non-empty string when provided")
        self._episode_id = episode_id
        self._tools: dict[str, Tool] = {}

    @property
    def episode_id(self) -> EpisodeID | None:
        """Episode this registry is bound to, if it contains episode-scoped tools."""
        return self._episode_id

    def register(self, tool: Tool) -> None:
        spec = getattr(tool, "spec", None)
        if not isinstance(spec, ToolSpec) or not callable(getattr(tool, "execute", None)):
            raise TypeError("tool must expose a ToolSpec as spec and implement execute(arguments)")
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool registration: {spec.name}")
        self._tools[spec.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"unknown tool: {name}") from exc

    def list_tools(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    def specs_for(self, agent: AgentSpec) -> tuple[ToolSpec, ...]:
        if not isinstance(agent, AgentSpec):
            raise TypeError("agent must be an AgentSpec")
        missing = set(agent.tool_permissions) - self._tools.keys()
        if missing:
            raise KeyError(f"authorized tools are not registered: {', '.join(sorted(missing))}")
        return tuple(self._tools[name].spec for name in agent.tool_permissions)
