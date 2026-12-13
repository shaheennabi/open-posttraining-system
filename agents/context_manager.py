"""Episode-local, agent-scoped context for cross-turn model requests."""

from __future__ import annotations

import json
import hashlib
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterable

from agents.message_board import SendResult, SequencedMessage
from core.types import Action, AgentSession, Message, Observation
from tools.contracts import ToolResult


class ContextLimitError(ValueError):
    """Raised when the newest required context cannot fit the configured budget."""


@dataclass
class _AgentContext:
    messages: dict[str, dict[str, Any]] = field(default_factory=dict)
    turns: list[dict[str, Any]] = field(default_factory=list)


class AgentContextManager:
    """Keep authorized messages and recent execution details for each agent/episode.

    All visible conversation messages are retained internally for the episode.
    Model context includes the newest messages and turn records that fit the
    character budget; omission counts are included so older context is not silently
    represented as complete. Detailed turn records are limited to the newest
    ``max_retained_turns``. Older tool output is explicitly marked expired.
    """

    def __init__(
        self,
        *,
        max_context_characters: int = 2_500_000,
        max_retained_turns: int = 300,
        max_tool_result_details: int = 300,
        max_tool_result_characters: int = 100_000,
    ) -> None:
        for name, value in (
            ("max_context_characters", max_context_characters),
            ("max_retained_turns", max_retained_turns),
            ("max_tool_result_details", max_tool_result_details),
            ("max_tool_result_characters", max_tool_result_characters),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.max_context_characters = max_context_characters
        self.max_retained_turns = max_retained_turns
        self.max_tool_result_details = max_tool_result_details
        self.max_tool_result_characters = max_tool_result_characters
        self._contexts: dict[tuple[str, str], _AgentContext] = {}

    @staticmethod
    def _key(session: AgentSession) -> tuple[str, str]:
        if not isinstance(session, AgentSession):
            raise TypeError("session must be an AgentSession")
        return session.episode_id, session.agent_id

    def initialize(self, session: AgentSession) -> None:
        """Create an empty context; repeated initialization preserves it."""
        self._contexts.setdefault(self._key(session), _AgentContext())

    def update_conversation(
        self, session: AgentSession, history: Iterable[SequencedMessage]
    ) -> None:
        """Merge the MessageBoard's agent-visible sent/received history by ID."""
        key = self._key(session)
        context = self._contexts.setdefault(key, _AgentContext())
        for record in history:
            if not isinstance(record, SequencedMessage) or not isinstance(record.message, Message):
                raise TypeError("history must contain SequencedMessage values")
            message = record.message
            if message.episode_id != session.episode_id:
                raise ValueError("conversation history contains another episode's message")
            if session.agent_id not in (message.sender_id, message.recipient_id):
                raise PermissionError("conversation history contains a message outside this agent's conversation")
            context.messages.setdefault(message.message_id, message.to_dict())
        self._check_budget(self._render(context, set(), []))

    def get_context(self, session: AgentSession, observation: Observation | None = None) -> dict[str, Any]:
        """Return a JSON-compatible historical context, excluding current duplicates."""
        if observation is not None and (
            observation.agent_id != session.agent_id or observation.episode_id != session.episode_id
        ):
            raise ValueError("observation does not belong to this agent session")
        context = self._contexts.get(self._key(session), _AgentContext())
        current_message_ids = {message.message_id for message in observation.messages} if observation else set()
        current_results = [
            self._fingerprint(item)
            for item in observation.to_dict()["visible_state"].get("tool_results", ())
        ] if observation else []
        result = self._render(context, current_message_ids, current_results)
        self._check_budget(result)
        return result

    def record_turn(
        self,
        session: AgentSession,
        observation: Observation,
        action: Action,
        dispatch_result: SendResult | tuple[SendResult, ...] | ToolResult | None,
        *,
        outcome: str,
        failure: str | None = None,
    ) -> None:
        """Record one generated action and its dispatch outcome for its owner."""
        key = self._key(session)
        if observation.agent_id != session.agent_id or observation.episode_id != session.episode_id:
            raise ValueError("observation does not belong to this agent session")
        action.validate_against(observation)
        if not isinstance(outcome, str) or not outcome:
            raise ValueError("outcome must be a non-empty string")
        if dispatch_result is not None and not isinstance(dispatch_result, (SendResult, ToolResult)):
            if not (isinstance(dispatch_result, tuple) and all(isinstance(item, SendResult) for item in dispatch_result)):
                raise TypeError("dispatch_result must be a SendResult, message batch, ToolResult, or None")

        state = observation.to_dict()["visible_state"]
        state.pop("tool_results", None)  # retained once below, with explicit expiry metadata
        event: dict[str, Any] = {
            "step_index": observation.step_index,
            "agent_id": session.agent_id,
            "observation": {"observation_id": observation.observation_id, "visible_state": state},
            "action": action.to_dict(),
            "dispatch_outcome": self._dispatch_dict(dispatch_result),
            "tool_result": deepcopy(dispatch_result.to_dict()) if isinstance(dispatch_result, ToolResult) else None,
            "outcome": outcome,
        }
        if failure is not None:
            event["failure"] = failure
        if isinstance(dispatch_result, ToolResult):
            event["tool_result_fingerprint"] = self._fingerprint(event["tool_result"])
            self._bound_tool_output(event["tool_result"])

        context = self._contexts.setdefault(key, _AgentContext())
        context.turns.append(event)
        context.turns[:] = context.turns[-self.max_retained_turns:]
        self._expire_old_tool_outputs(context.turns)
        self._check_budget(self._render(context, set(), []))

    def snapshot(self, session: AgentSession) -> dict[str, Any]:
        """Return a defensive copy for inspection and testing."""
        return self.get_context(session)

    def clear_episode(self, episode_id: str) -> None:
        """Remove all in-memory context associated with a completed episode."""
        for key in tuple(self._contexts):
            if key[0] == episode_id:
                del self._contexts[key]

    def _render(
        self, context: _AgentContext, current_message_ids: set[str], current_results: list[str]
    ) -> dict[str, Any]:
        messages = [
            deepcopy(message) for message_id, message in context.messages.items()
            if message_id not in current_message_ids
        ]
        turns = deepcopy(context.turns)
        remaining_results = list(current_results)
        for turn in reversed(turns):
            fingerprint = turn.pop("tool_result_fingerprint", None)
            tool_result = turn.get("tool_result")
            candidate = fingerprint or (
                self._fingerprint(tool_result) if tool_result is not None else None
            )
            if candidate in remaining_results:
                remaining_results.remove(candidate)
                turn["tool_result"] = None
                turn["tool_result_in_current_observation"] = True
        omitted_messages = 0
        omitted_turns = 0
        result: dict[str, Any] = {"messages": messages, "turns": turns}
        while len(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)) > self.max_context_characters:
            if messages:
                messages.pop(0)
                omitted_messages += 1
            elif turns:
                turns.pop(0)
                omitted_turns += 1
            else:
                break
            result = {"messages": messages, "turns": turns}
            if omitted_messages:
                result["omitted_older_message_count"] = omitted_messages
            if omitted_turns:
                result["omitted_older_turn_count"] = omitted_turns
        return result

    @staticmethod
    def _dispatch_dict(result: SendResult | tuple[SendResult, ...] | ToolResult | None) -> dict[str, Any] | None:
        if isinstance(result, ToolResult):
            return {"type": "tool_result", "success": result.success}
        if isinstance(result, SendResult):
            return {
                "type": "send_result", "accepted": result.accepted,
                "message_id": result.message.message_id if result.message else None,
                "sequence": result.sequence,
                "reason": result.reason, "reason_code": result.reason_code,
                "duplicate": result.duplicate,
            }
        if isinstance(result, tuple) and all(isinstance(item, SendResult) for item in result):
            return {
                "type": "send_batch",
                "results": [AgentContextManager._dispatch_dict(item) for item in result],
            }
        return None

    def _bound_tool_output(self, result: dict[str, Any]) -> None:
        size = len(self._canonical(result["output"])) if result.get("output") is not None else 0
        if size > self.max_tool_result_characters:
            result["output"] = None
            result["output_expired"] = True
            result["output_expiry_reason"] = "exceeded max_tool_result_characters"

    def _expire_old_tool_outputs(self, turns: list[dict[str, Any]]) -> None:
        retained = 0
        for turn in reversed(turns):
            result = turn.get("tool_result")
            if result is None:
                continue
            retained += 1
            if retained > self.max_tool_result_details and result.get("output") is not None:
                result["output"] = None
                result["output_expired"] = True
                result["output_expiry_reason"] = "older than max_tool_result_details"

    def _check_budget(self, value: dict[str, Any]) -> None:
        size = len(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))
        if size > self.max_context_characters:
            raise ContextLimitError(
                f"required agent context is {size} characters; limit is {self.max_context_characters}"
            )

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def _fingerprint(cls, value: Any) -> str:
        return hashlib.sha256(cls._canonical(value).encode("utf-8")).hexdigest()
