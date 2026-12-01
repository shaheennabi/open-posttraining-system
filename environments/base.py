"""Provider-independent environment interface used by a future orchestrator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from core.types import AgentSession, AgentSpec, Message, Observation
from tools.contracts import ToolResult
from tools.registry import ToolRegistry


class Environment(Protocol):
    """Episode lifecycle and observation interface; it does not schedule agents."""

    def initialize_episode(self, episode_id: str) -> None: ...

    def tool_registry_for_episode(self, episode_id: str) -> ToolRegistry: ...

    def build_observation(
        self,
        agent: AgentSpec,
        session: AgentSession,
        step_index: int,
        unread_messages: Sequence[Message] = (),
        visible_environment_state: Mapping[str, Any] | None = None,
        tool_results: Sequence[ToolResult] = (),
    ) -> Observation: ...

    def close_episode(self, episode_id: str) -> None: ...
