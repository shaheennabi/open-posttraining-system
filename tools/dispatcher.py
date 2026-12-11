"""Authorize, validate, and execute a single structured tool-call Action."""

from __future__ import annotations

from collections.abc import Mapping

from core.types import Action, AgentSpec

from tools.contracts import ToolErrorKind, ToolExecutionError, ToolResult, validate_arguments
from tools.registry import ToolRegistry


class ToolDispatchError(ValueError):
    """A tool call is malformed, unsupported, or unauthorized."""
    def __init__(self, message: str, reason_code: str = "invalid_request") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class ToolDispatcher:
    def __init__(self, registry: ToolRegistry) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry")
        self._registry = registry

    def dispatch(self, agent: AgentSpec, action: Action) -> ToolResult:
        if not isinstance(agent, AgentSpec) or not isinstance(action, Action):
            raise TypeError("dispatch requires an AgentSpec and Action")
        if action.agent_id != agent.agent_id:
            raise ToolDispatchError("action agent_id does not match the trusted agent", "identity_mismatch")
        if self._registry.episode_id is not None and action.episode_id != self._registry.episode_id:
            raise ToolDispatchError("action episode_id does not match the sandbox registry episode", "episode_mismatch")
        if action.action_type != "tool_call":
            raise ToolDispatchError("action_type must be 'tool_call'", "invalid_action")
        payload = action.payload
        if not isinstance(payload, Mapping) or set(payload) != {"tool_name", "arguments"}:
            raise ToolDispatchError("tool_call payload must contain tool_name and arguments only", "invalid_arguments")
        tool_name = payload["tool_name"]
        arguments = payload["arguments"]
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ToolDispatchError("tool_name must be a non-empty string", "invalid_arguments")
        if not isinstance(arguments, Mapping):
            raise ToolDispatchError("tool arguments must be an object", "invalid_arguments")
        if tool_name not in agent.tool_permissions:
            raise ToolDispatchError(f"agent {agent.agent_id!r} is not authorized to use {tool_name!r}", "permission_denied")
        try:
            tool = self._registry.get(tool_name)
        except KeyError as exc:
            raise ToolDispatchError(str(exc), "unknown_tool") from exc
        try:
            validate_arguments(tool.spec, arguments)
        except ValueError as exc:
            raise ToolDispatchError(str(exc), "invalid_arguments") from exc

        try:
            execute_for_agent = getattr(tool, "execute_for_agent", None)
            output = execute_for_agent(agent.agent_id, arguments) if callable(execute_for_agent) else tool.execute(arguments)
            return ToolResult(tool_name=tool_name, success=True, output=output)
        except ToolExecutionError as exc:
            return ToolResult.failed(tool_name, ToolErrorKind.EXPECTED, exc.code, exc.message)
        except Exception:
            return ToolResult.failed(
                tool_name,
                ToolErrorKind.UNEXPECTED,
                "tool_execution_failed",
                "tool execution failed unexpectedly",
            )
