"""Build agent-scoped observations from explicitly supplied information."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import uuid4

from core.types import AgentSession, AgentSpec, Message, Observation, ObservationID
from tools.contracts import ToolResult


class ObservationBuilder:
    """Combine caller-selected state, messages, and authorized tool results."""

    def build(
        self,
        agent: AgentSpec,
        session: AgentSession,
        step_index: int,
        unread_messages: Sequence[Message] = (),
        visible_environment_state: Mapping[str, Any] | None = None,
        tool_results: Sequence[ToolResult] = (),
    ) -> Observation:
        if not isinstance(agent, AgentSpec) or not isinstance(session, AgentSession):
            raise TypeError("agent and session must use the core contracts")
        if agent.agent_id != session.agent_id:
            raise ValueError("AgentSpec and AgentSession agent_id must match")
        if visible_environment_state is not None and not isinstance(visible_environment_state, Mapping):
            raise TypeError("visible_environment_state must be a mapping")

        state: dict[str, Any] = {"environment": dict(visible_environment_state or {})}
        messages = tuple(unread_messages)
        results = tuple(tool_results)
        if any(not isinstance(message, Message) for message in messages):
            raise TypeError("unread_messages must contain Message values")
        if any(not isinstance(result, ToolResult) for result in results):
            raise TypeError("tool_results must contain ToolResult values")

        if agent.tool_permissions:
            state["sandbox"] = {"workspace": "/workspace"}
            visible_results = [
                result.to_dict() for result in results if result.tool_name in agent.tool_permissions
            ]
            if visible_results:
                state["tool_results"] = visible_results

        return Observation(
            observation_id=ObservationID(uuid4().hex),
            agent_id=agent.agent_id,
            episode_id=session.episode_id,
            step_index=step_index,
            visible_state=state,
            messages=messages,
        )
