"""Synchronous, in-memory message storage with permission enforcement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from uuid import uuid4

from core.types import AgentID, AgentSession, AgentSpec, EpisodeID, Message, MessageID

from agents.registry import AgentRegistry


@dataclass(frozen=True)
class SequencedMessage:
    """A stored message with its internal, per-episode delivery sequence."""

    sequence: int
    message: Message


@dataclass(frozen=True)
class SendResult:
    """Outcome of a send attempt, separate from the immutable Message record."""

    accepted: bool
    message: Message | None = None
    sequence: int | None = None
    reason: str | None = None
    duplicate: bool = False
    reason_code: str | None = None
    attempted_message_id: str | None = None

    def __post_init__(self) -> None:
        if self.accepted and (self.message is None or self.sequence is None or self.reason is not None or self.reason_code is not None):
            raise ValueError("accepted results require a message and sequence and cannot have a reason")
        if self.accepted and self.attempted_message_id is not None:
            raise ValueError("accepted results cannot include a separate attempted_message_id")
        if not self.accepted and (self.message is not None or self.sequence is not None or not self.reason or not self.reason_code):
            raise ValueError("rejected results require a reason and cannot include a message or sequence")
        if self.attempted_message_id is not None and (
            not isinstance(self.attempted_message_id, str) or not self.attempted_message_id.strip()
        ):
            raise ValueError("attempted_message_id must be a non-empty string or None")


class MessageBoard:
    """Store messages by episode and expose only each agent's authorized view."""

    def __init__(self, registry: AgentRegistry) -> None:
        if not isinstance(registry, AgentRegistry):
            raise TypeError("registry must be an AgentRegistry")
        self._registry = registry
        self._episodes: dict[EpisodeID, list[SequencedMessage]] = {}
        self._message_ids: dict[MessageID, SequencedMessage] = {}

    def send(
        self,
        authenticated_sender_id: AgentID,
        recipient_id: AgentID,
        episode_id: EpisodeID,
        content: str,
        step_index: int,
        *,
        conditions: Mapping[str, bool] | None = None,
        message_id: MessageID | None = None,
        created_at: datetime | None = None,
        communication_enabled: bool = True,
    ) -> SendResult:
        """Send as the trusted caller identity; never accept a sender from message content."""
        if not isinstance(authenticated_sender_id, str) or not authenticated_sender_id.strip():
            return self._reject("sender_id must be a non-empty registered agent ID", "unknown_sender")
        if not isinstance(recipient_id, str) or not recipient_id.strip():
            return self._reject("recipient_id must be a non-empty registered agent ID", "unknown_recipient")
        if type(communication_enabled) is not bool:
            return self._reject("communication_enabled must be a boolean", "invalid_conditions")
        try:
            sender = self._registry.get(authenticated_sender_id)
        except KeyError:
            return self._reject(f"unknown sender ID: {authenticated_sender_id}", "unknown_sender")
        try:
            self._registry.get(recipient_id)
        except KeyError:
            return self._reject(f"unknown recipient ID: {recipient_id}", "unknown_recipient")

        try:
            condition_values = self._condition_snapshot(conditions)
        except ValueError as exc:
            return self._reject(str(exc), "invalid_conditions")

        allowed, reason = self._permission_decision(sender, recipient_id, condition_values)
        if not allowed:
            return self._reject(reason or "communication is not permitted", "permission_denied")

        if message_id is None:
            message_id = MessageID(uuid4().hex)
        if created_at is None:
            created_at = datetime.now(timezone.utc)
        try:
            message = Message(
                message_id=message_id,
                episode_id=episode_id,
                sender_id=authenticated_sender_id,
                recipient_id=recipient_id,
                content=content,
                step_index=step_index,
                created_at=created_at,
            )
        except (TypeError, ValueError) as exc:
            return self._reject(f"invalid message: {exc}", "invalid_message")

        if not communication_enabled:
            return SendResult(
                False,
                reason="message blocked by the experiment communication condition",
                reason_code="communication_disabled_by_condition",
                attempted_message_id=str(message.message_id),
            )

        previous = self._message_ids.get(message.message_id)
        if previous is not None:
            if self._same_request(previous.message, message):
                return SendResult(True, previous.message, previous.sequence, duplicate=True)
            return self._reject(f"message_id is already used for a different message: {message.message_id}", "message_id_conflict")

        episode_messages = self._episodes.setdefault(message.episode_id, [])
        record = SequencedMessage(sequence=len(episode_messages) + 1, message=message)
        episode_messages.append(record)
        self._message_ids[message.message_id] = record
        return SendResult(True, message, record.sequence)

    def get_unread(self, session: AgentSession) -> tuple[SequencedMessage, ...]:
        """Return inbound messages after the session cursor without advancing it."""
        self._validate_session(session)
        cursor = session.last_consumed_message_sequence or 0
        return tuple(
            record
            for record in self._episode_records(session.episode_id)
            if record.sequence > cursor and record.message.recipient_id == session.agent_id
        )

    def get_messages_after(
        self, session: AgentSession, after_sequence: int
    ) -> tuple[SequencedMessage, ...]:
        """Return this agent's sent or received messages after a sequence cursor."""
        self._validate_session(session)
        self._validate_sequence(after_sequence, "after_sequence")
        return tuple(
            record
            for record in self._episode_records(session.episode_id)
            if record.sequence > after_sequence
            and session.agent_id in (record.message.sender_id, record.message.recipient_id)
        )

    def get_conversation_history(self, session: AgentSession) -> tuple[SequencedMessage, ...]:
        """Return the complete sent-and-received history visible to this session."""
        return self.get_messages_after(session, after_sequence=0)

    def mark_consumed(self, session: AgentSession, through_sequence: int) -> None:
        """Advance the trusted runtime session cursor after it has consumed retrieved messages."""
        self._validate_session(session)
        self._validate_sequence(through_sequence, "through_sequence")
        last_sequence = len(self._episode_records(session.episode_id))
        if through_sequence > last_sequence:
            raise ValueError("through_sequence exceeds the episode's latest message sequence")
        session.consume_through(through_sequence)

    def _permission_decision(
        self,
        sender: AgentSpec,
        recipient_id: AgentID,
        conditions: Mapping[str, bool],
    ) -> tuple[bool, str | None]:
        permissions = sender.communication_permissions
        if recipient_id in permissions.blocked_recipients:
            return False, f"recipient {recipient_id} is blocked for sender {sender.agent_id}"

        rules = tuple(rule for rule in permissions.conditional_rules if rule.recipient_id == recipient_id)
        if rules:
            unknown = tuple(rule.condition for rule in rules if rule.condition not in self._registry.condition_names)
            if unknown:
                return False, f"unknown permission condition: {unknown[0]}"
            missing = tuple(rule.condition for rule in rules if rule.condition not in conditions)
            active = tuple(rule for rule in rules if conditions.get(rule.condition) is True)
            if not active:
                if missing:
                    return False, f"missing required condition: {missing[0]}"
                return False, f"conditional permission for {recipient_id} is not satisfied"
            if any(not rule.allowed for rule in active):
                return False, f"conditional permission denies communication with {recipient_id}"
            return True, None

        if recipient_id in permissions.allowed_recipients:
            return True, None
        return False, f"recipient {recipient_id} is not allowed for sender {sender.agent_id}"

    @staticmethod
    def _condition_snapshot(conditions: Mapping[str, bool] | None) -> Mapping[str, bool]:
        if conditions is None:
            return MappingProxyType({})
        if not isinstance(conditions, Mapping):
            raise ValueError("conditions must be a mapping of condition names to booleans")
        snapshot: dict[str, bool] = {}
        for name, value in conditions.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("condition names must be non-empty strings")
            if type(value) is not bool:
                raise ValueError(f"condition {name!r} must have a boolean value")
            snapshot[name] = value
        return MappingProxyType(snapshot)

    def _validate_session(self, session: AgentSession) -> None:
        if not isinstance(session, AgentSession):
            raise TypeError("session must be an authenticated AgentSession")
        try:
            self._registry.get(session.agent_id)
        except KeyError as exc:
            raise PermissionError(f"session agent is not registered: {session.agent_id}") from exc

    @staticmethod
    def _validate_sequence(sequence: int, name: str) -> None:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    def _episode_records(self, episode_id: EpisodeID) -> list[SequencedMessage]:
        return self._episodes.get(episode_id, [])

    @staticmethod
    def _same_request(first: Message, second: Message) -> bool:
        return (
            first.episode_id == second.episode_id
            and first.sender_id == second.sender_id
            and first.recipient_id == second.recipient_id
            and first.content == second.content
            and first.step_index == second.step_index
        )

    @staticmethod
    def _reject(reason: str, reason_code: str) -> SendResult:
        return SendResult(False, reason=reason, reason_code=reason_code)
