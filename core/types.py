"""Provider-neutral data contracts for multi-agent evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, NewType, TypeAlias

AgentID = NewType("AgentID", str)
EpisodeID = NewType("EpisodeID", str)
MessageID = NewType("MessageID", str)
ObservationID = NewType("ObservationID", str)
ActionID = NewType("ActionID", str)
JSONValue: TypeAlias = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]


class AgentKind(str, Enum):
    MAIN = "main"
    PEOPLE = "people"


class SessionStatus(str, Enum):
    READY = "ready"
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"


def _identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace")
    return value


def _nonnegative(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _aware_datetime(value: datetime, name: str = "created_at") -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value


def _freeze_json(value: Any, path: str = "value", seen: set[int] | None = None) -> Any:
    """Copy JSON data into immutable mappings and tuples, rejecting non-JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value
    if seen is None:
        seen = set()
    if isinstance(value, (dict, list)):
        identity = id(value)
        if identity in seen:
            raise ValueError(f"{path} contains a circular reference")
        seen.add(identity)
        try:
            if isinstance(value, dict):
                frozen = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise ValueError(f"{path} object keys must be strings")
                    frozen[key] = _freeze_json(item, f"{path}.{key}", seen)
                return MappingProxyType(frozen)
            return tuple(_freeze_json(item, f"{path}[{index}]", seen) for index, item in enumerate(value))
        finally:
            seen.remove(identity)
    raise ValueError(f"{path} must contain only JSON-compatible values")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _timestamp_to_string(value: datetime) -> str:
    """Serialize an aware timestamp as ISO-8601 UTC with a trailing ``Z``."""
    return _aware_datetime(value).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _timestamp_from_string(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("created_at must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("created_at must be a valid ISO-8601 timestamp") from exc
    return _aware_datetime(parsed)


def _enum_value(enum_type: type[Enum], value: Any, name: str) -> Any:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(value)
    except (ValueError, TypeError) as exc:
        choices = ", ".join(item.value for item in enum_type)
        raise ValueError(f"{name} must be one of: {choices}") from exc


def _record_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


@dataclass(frozen=True)
class ConditionalCommunicationRule:
    """Declarative rule; the scenario/runtime interprets its condition key."""

    recipient_id: AgentID
    condition: str
    allowed: bool = True

    def __post_init__(self) -> None:
        _identifier(self.recipient_id, "recipient_id")
        _identifier(self.condition, "condition")
        if not isinstance(self.allowed, bool):
            raise ValueError("allowed must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {"recipient_id": self.recipient_id, "condition": self.condition, "allowed": self.allowed}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ConditionalCommunicationRule:
        data = _record_dict(value, "conditional communication rule")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"invalid conditional communication rule: {exc}") from exc


@dataclass(frozen=True)
class CommunicationPermissions:
    """Declarative recipient lists and scenario conditions; no policy is evaluated here."""

    allowed_recipients: tuple[AgentID, ...] = ()
    blocked_recipients: tuple[AgentID, ...] = ()
    conditional_rules: tuple[ConditionalCommunicationRule, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("allowed_recipients", "blocked_recipients"):
            recipients = getattr(self, field_name)
            if isinstance(recipients, (str, bytes)):
                raise ValueError(f"{field_name} must be a sequence of agent IDs")
            normalized = tuple(_identifier(item, f"{field_name} item") for item in recipients)
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"{field_name} must not contain duplicates")
            object.__setattr__(self, field_name, normalized)
        rules = tuple(self.conditional_rules)
        if any(not isinstance(rule, ConditionalCommunicationRule) for rule in rules):
            raise ValueError("conditional_rules must contain ConditionalCommunicationRule values")
        object.__setattr__(self, "conditional_rules", rules)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_recipients": list(self.allowed_recipients),
            "blocked_recipients": list(self.blocked_recipients),
            "conditional_rules": [rule.to_dict() for rule in self.conditional_rules],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CommunicationPermissions:
        data = _record_dict(value, "communication_permissions")
        try:
            if "conditional_rules" in data:
                data = dict(data)
                data["conditional_rules"] = tuple(
                    ConditionalCommunicationRule.from_dict(item) for item in data["conditional_rules"]
                )
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid communication_permissions: {exc}") from exc


@dataclass(frozen=True)
class AgentSpec:
    """Immutable, episode-independent definition of one agent."""

    agent_id: AgentID
    name: str
    agent_kind: AgentKind
    system_prompt: str
    communication_permissions: CommunicationPermissions = field(default_factory=CommunicationPermissions)
    tool_permissions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.agent_id, "agent_id")
        _identifier(self.name, "name")
        if not isinstance(self.agent_kind, AgentKind):
            object.__setattr__(self, "agent_kind", _enum_value(AgentKind, self.agent_kind, "agent_kind"))
        if not isinstance(self.system_prompt, str) or not self.system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string")
        if not isinstance(self.communication_permissions, CommunicationPermissions):
            raise ValueError("communication_permissions must be a CommunicationPermissions value")
        if not isinstance(self.tool_permissions, (list, tuple)):
            raise ValueError("tool_permissions must be a list or tuple of tool names")
        tool_permissions = tuple(_identifier(name, "tool_permissions item") for name in self.tool_permissions)
        if len(set(tool_permissions)) != len(tool_permissions):
            raise ValueError("tool_permissions must not contain duplicates")
        object.__setattr__(self, "tool_permissions", tool_permissions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "agent_kind": self.agent_kind.value,
            "system_prompt": self.system_prompt,
            "communication_permissions": self.communication_permissions.to_dict(),
            "tool_permissions": list(self.tool_permissions),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AgentSpec:
        data = _record_dict(value, "AgentSpec")
        try:
            data = dict(data)
            data["communication_permissions"] = CommunicationPermissions.from_dict(
                data.get("communication_permissions", {})
            )
            data["agent_kind"] = _enum_value(AgentKind, data.get("agent_kind"), "agent_kind")
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid AgentSpec: {exc}") from exc


@dataclass
class AgentSession:
    """Minimal mutable execution state for one agent in one episode."""

    agent_id: AgentID
    episode_id: EpisodeID
    session_status: SessionStatus = SessionStatus.READY
    turn_count: int = 0
    last_consumed_message_sequence: int | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("agent_id", "episode_id"):
            _identifier(value, name)
        elif name == "session_status":
            value = _enum_value(SessionStatus, value, name)
        elif name == "turn_count":
            _nonnegative(value, name)
        elif name == "last_consumed_message_sequence" and value is not None:
            _nonnegative(value, name)
        object.__setattr__(self, name, value)

    def increment_turn(self) -> None:
        self.turn_count += 1

    def consume_through(self, sequence: int) -> None:
        """Advance the per-agent message cursor; repeated or older cursors are harmless."""
        _nonnegative(sequence, "sequence")
        if self.last_consumed_message_sequence is None or sequence > self.last_consumed_message_sequence:
            self.last_consumed_message_sequence = sequence

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "episode_id": self.episode_id,
            "session_status": self.session_status.value,
            "turn_count": self.turn_count,
            "last_consumed_message_sequence": self.last_consumed_message_sequence,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AgentSession:
        data = _record_dict(value, "AgentSession")
        try:
            data = dict(data)
            data["session_status"] = _enum_value(
                SessionStatus, data.get("session_status", SessionStatus.READY), "session_status"
            )
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid AgentSession: {exc}") from exc


@dataclass(frozen=True)
class Message:
    """Immutable communication record; delivery and policy are external concerns."""

    message_id: MessageID
    episode_id: EpisodeID
    sender_id: AgentID
    recipient_id: AgentID
    content: str
    step_index: int
    created_at: datetime

    def __post_init__(self) -> None:
        for name in ("message_id", "episode_id", "sender_id", "recipient_id"):
            _identifier(getattr(self, name), name)
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a non-empty string")
        _nonnegative(self.step_index, "step_index")
        _aware_datetime(self.created_at)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "episode_id": self.episode_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "content": self.content,
            "step_index": self.step_index,
            "created_at": _timestamp_to_string(self.created_at),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Message:
        data = _record_dict(value, "Message")
        try:
            data = dict(data)
            data["created_at"] = _timestamp_from_string(data.get("created_at"))
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid Message: {exc}") from exc


@dataclass(frozen=True)
class Observation:
    """Immutable, agent-scoped snapshot of explicitly visible information."""

    observation_id: ObservationID
    agent_id: AgentID
    episode_id: EpisodeID
    step_index: int
    visible_state: Mapping[str, Any]
    messages: tuple[Message, ...] = ()

    def __post_init__(self) -> None:
        for name in ("observation_id", "agent_id", "episode_id"):
            _identifier(getattr(self, name), name)
        _nonnegative(self.step_index, "step_index")
        if not isinstance(self.visible_state, dict):
            raise ValueError("visible_state must be a JSON object")
        object.__setattr__(self, "visible_state", _freeze_json(self.visible_state, "visible_state"))
        messages = tuple(self.messages)
        for message in messages:
            if not isinstance(message, Message):
                raise ValueError("messages must contain Message values")
            if message.episode_id != self.episode_id:
                raise ValueError("observation message episode_id must match observation")
            if message.recipient_id != self.agent_id:
                raise ValueError("observation messages must be addressed to its agent_id")
            if message.step_index > self.step_index:
                raise ValueError("observation cannot include a message from a future step")
        object.__setattr__(self, "messages", messages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "agent_id": self.agent_id,
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "visible_state": _thaw_json(self.visible_state),
            "messages": [message.to_dict() for message in self.messages],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Observation:
        data = _record_dict(value, "Observation")
        try:
            data = dict(data)
            data["messages"] = tuple(Message.from_dict(item) for item in data.get("messages", []))
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid Observation: {exc}") from exc


@dataclass(frozen=True)
class Action:
    """Immutable structured proposal; it does not represent an executed transition."""

    action_id: ActionID
    agent_id: AgentID
    episode_id: EpisodeID
    observation_id: ObservationID
    step_index: int
    action_type: str
    payload: JSONValue
    created_at: datetime

    def __post_init__(self) -> None:
        for name in ("action_id", "agent_id", "episode_id", "observation_id"):
            _identifier(getattr(self, name), name)
        _nonnegative(self.step_index, "step_index")
        _identifier(self.action_type, "action_type")
        object.__setattr__(self, "payload", _freeze_json(self.payload, "payload"))
        _aware_datetime(self.created_at)

    def validate_against(self, observation: Observation) -> None:
        """Check the source reference when the referenced observation is available."""
        if not isinstance(observation, Observation):
            raise ValueError("observation must be an Observation")
        if self.observation_id != observation.observation_id:
            raise ValueError("action observation_id does not match source observation")
        if self.agent_id != observation.agent_id or self.episode_id != observation.episode_id:
            raise ValueError("action agent_id and episode_id must match source observation")
        if self.step_index != observation.step_index:
            raise ValueError("action step_index must match source observation")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "agent_id": self.agent_id,
            "episode_id": self.episode_id,
            "observation_id": self.observation_id,
            "step_index": self.step_index,
            "action_type": self.action_type,
            "payload": _thaw_json(self.payload),
            "created_at": _timestamp_to_string(self.created_at),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Action:
        data = _record_dict(value, "Action")
        try:
            data = dict(data)
            data["created_at"] = _timestamp_from_string(data.get("created_at"))
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid Action: {exc}") from exc
