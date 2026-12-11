"""Versioned, privacy-aware episode records built from execution results."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Mapping

from agents.orchestrator import EpisodeResult, EpisodeStatus
from core.types import Message


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError("record data must contain only JSON-compatible values")


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _json_mapping(value: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    try:
        copied = json.loads(json.dumps(dict(value), ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain JSON-compatible values") from exc
    return _freeze(copied)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class RecordingPolicy:
    """Controls potentially sensitive payloads written to a trajectory record."""

    include_raw_model_output: bool = False
    include_message_content: bool = False
    include_action_payload: bool = False
    include_tool_outputs: bool = False
    include_model_input: bool = False

    def __post_init__(self) -> None:
        for name in (
            "include_raw_model_output", "include_message_content",
            "include_action_payload", "include_tool_outputs",
            "include_model_input",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")

    def to_dict(self) -> dict[str, bool]:
        return {
            "include_raw_model_output": self.include_raw_model_output,
            "include_message_content": self.include_message_content,
            "include_action_payload": self.include_action_payload,
            "include_tool_outputs": self.include_tool_outputs,
            "include_model_input": self.include_model_input,
        }


@dataclass(frozen=True)
class RecordedMessage:
    message_id: str | None
    sender_id: str
    recipient_id: str
    step_index: int
    outcome: str
    content: str | None = None
    sequence: int | None = None
    reason: str | None = None
    reason_code: str | None = None
    episode_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("sender_id", "recipient_id", "outcome"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.message_id is not None and (
            not isinstance(self.message_id, str) or not self.message_id.strip()
        ):
            raise ValueError("message_id must be a non-empty string or None")
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int) or self.step_index < 0:
            raise ValueError("message step_index must be a nonnegative integer")
        if self.content is not None and not isinstance(self.content, str):
            raise ValueError("content must be a string or None")
        if self.outcome not in {"received", "accepted", "rejected"}:
            raise ValueError("outcome must be received, accepted, or rejected")
        if self.outcome in {"received", "accepted"} and self.message_id is None:
            raise ValueError("received and accepted messages require a message_id")
        if self.sequence is not None and (
            isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 1
        ):
            raise ValueError("sequence must be a positive integer or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "step_index": self.step_index,
            "outcome": self.outcome,
            "content": self.content,
            "sequence": self.sequence,
            "reason": self.reason,
            "reason_code": self.reason_code,
            "episode_id": self.episode_id,
        }


@dataclass(frozen=True)
class TurnRecord:
    step_index: int
    agent_id: str
    observation_id: str | None
    outcome: str
    model_call: Mapping[str, Any] | None = None
    action: Mapping[str, Any] | None = None
    dispatch_result: Mapping[str, Any] | None = None
    tool_result: Mapping[str, Any] | None = None
    failure: Mapping[str, Any] | None = None
    messages: tuple[RecordedMessage, ...] = ()
    observed_tool_results: tuple[Mapping[str, Any], ...] = ()
    episode_id: str | None = None
    tool_attempt: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int) or self.step_index < 1:
            raise ValueError("step_index must be a positive integer")
        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise ValueError("agent_id must be a non-empty string")
        if not isinstance(self.outcome, str) or not self.outcome.strip():
            raise ValueError("outcome must be a non-empty string")
        for name in ("model_call", "action", "dispatch_result", "tool_result", "failure", "tool_attempt"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _json_mapping(value, name))
        object.__setattr__(self, "messages", tuple(self.messages))
        object.__setattr__(self, "observed_tool_results", tuple(_json_mapping(item, "observed_tool_result") for item in self.observed_tool_results))
        if any(not isinstance(item, RecordedMessage) for item in self.messages):
            raise ValueError("messages must contain RecordedMessage values")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "agent_id": self.agent_id,
            "observation_id": self.observation_id,
            "outcome": self.outcome,
            "model_call": _thaw(self.model_call) if self.model_call is not None else None,
            "action": _thaw(self.action) if self.action is not None else None,
            "dispatch_result": _thaw(self.dispatch_result) if self.dispatch_result is not None else None,
            "tool_result": _thaw(self.tool_result) if self.tool_result is not None else None,
            "failure": _thaw(self.failure) if self.failure is not None else None,
            "messages": [item.to_dict() for item in self.messages],
            "observed_tool_results": [_thaw(item) for item in self.observed_tool_results],
            "episode_id": self.episode_id,
            "tool_attempt": _thaw(self.tool_attempt) if self.tool_attempt is not None else None,
        }


@dataclass(frozen=True)
class EpisodeRecord:
    """Serializable execution evidence for one episode; no prompts are recorded."""

    record_id: str
    episode_id: str
    status: str
    turns: tuple[TurnRecord, ...]
    recorded_at: str
    started_at: str | None = None
    ended_at: str | None = None
    scenario_id: str | None = None
    task_id: str | None = None
    task_version: str | None = None
    partial: bool = False
    failure: Mapping[str, Any] | None = None
    agent_session_states: Mapping[str, Any] = field(default_factory=dict)
    pending_tool_results: Mapping[str, Any] = field(default_factory=dict)
    cleanup: Mapping[str, Any] = field(default_factory=dict)
    execution_metadata: Mapping[str, Any] = field(default_factory=dict)
    environment_metadata: Mapping[str, Any] = field(default_factory=dict)
    recording_policy: RecordingPolicy = field(default_factory=RecordingPolicy)
    schema_version: int = 1

    def __post_init__(self) -> None:
        for name in ("record_id", "episode_id", "status", "recorded_at"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ValueError("unsupported episode record schema_version")
        for name in ("scenario_id", "task_id", "task_version"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None")
        if not isinstance(self.partial, bool):
            raise ValueError("partial must be a boolean")
        if self.status not in {"completed", "failed"}:
            raise ValueError("status must be completed or failed")
        if self.record_id != _record_id(self.episode_id):
            raise ValueError("record_id must be the deterministic ID for episode_id")
        for name in ("recorded_at", "started_at", "ended_at"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError(f"{name} must be an ISO-8601 string or None")
                try:
                    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise ValueError(f"{name} must be a valid ISO-8601 timestamp") from exc
                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    raise ValueError(f"{name} must include a timezone")
        if not isinstance(self.recording_policy, RecordingPolicy):
            raise ValueError("recording_policy must be a RecordingPolicy")
        object.__setattr__(self, "turns", tuple(self.turns))
        if any(not isinstance(turn, TurnRecord) for turn in self.turns):
            raise ValueError("turns must contain TurnRecord values")
        for name in (
            "failure", "agent_session_states", "pending_tool_results", "cleanup",
            "execution_metadata", "environment_metadata",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _json_mapping(value, name))

    @classmethod
    def from_episode_result(
        cls,
        result: EpisodeResult,
        *,
        policy: RecordingPolicy | None = None,
        task_id: str | None = None,
        task_version: str | None = None,
        scenario_id: str | None = None,
        execution_metadata: Mapping[str, Any] | None = None,
        environment_metadata: Mapping[str, Any] | None = None,
    ) -> EpisodeRecord:
        if not isinstance(result, EpisodeResult):
            raise TypeError("result must be an EpisodeResult")
        policy = policy or RecordingPolicy()
        if not isinstance(policy, RecordingPolicy):
            raise TypeError("policy must be a RecordingPolicy")

        turns = []
        backends: set[str] = set()
        devices: set[str] = set()
        tool_sources: dict[int, tuple[int, str | None]] = {}
        for item in result.turns:
            model_call = item.model_call.to_dict(
                include_raw_output=policy.include_raw_model_output,
                include_model_input=policy.include_model_input,
            ) \
                if item.model_call else None
            if model_call:
                if model_call.get("backend"):
                    backends.add(model_call["backend"])
                if model_call.get("device"):
                    devices.add(model_call["device"])

            action = item.action.to_dict() if item.action else None
            tool_attempt = None
            if item.action is not None and item.action.action_type == "tool_call":
                tool_attempt = {
                    "action_id": str(item.action.action_id),
                    "tool_name": item.action.payload.get("tool_name"),
                }
            if action is not None and not policy.include_action_payload:
                action.pop("payload", None)

            tool_result = item.tool_result.to_dict() if item.tool_result else None
            if tool_result is not None and not policy.include_tool_outputs:
                tool_result["output"] = None
                tool_result["output_recorded"] = False

            dispatch = _dispatch_dict(item.dispatch_result, policy)
            observed = [
                RecordedMessage(
                    message.message_id, message.sender_id, message.recipient_id,
                    message.step_index, "received",
                    message.content if policy.include_message_content else None,
                    episode_id=message.episode_id,
                )
                for message in item.observed_messages
            ]
            observed_tools = []
            for observed_result in item.observed_tool_results:
                data = observed_result.to_dict()
                source = tool_sources.get(id(observed_result))
                if source is not None:
                    data["source_step_index"], data["source_action_id"] = source
                if not policy.include_tool_outputs:
                    data["output"] = None
                    data["output_recorded"] = False
                observed_tools.append(data)
            if item.action is not None and item.action.action_type == "send_message":
                payload = item.action.payload
                dispatch_result = item.dispatch_result
                if isinstance(payload, Mapping):
                    if "messages" in payload:
                        requested_messages = payload["messages"]
                        recipients = tuple(message["recipient_id"] for message in requested_messages)
                        contents = tuple(message["content"] for message in requested_messages)
                    else:
                        recipients = payload.get("recipient_ids", (payload.get("recipient_id", ""),))
                        if isinstance(recipients, str):
                            recipients = (recipients,)
                        contents = (payload.get("content"),) * len(recipients)
                else:
                    recipients = ("",)
                    contents = (None,)
                results = dispatch_result if isinstance(dispatch_result, tuple) else (dispatch_result,)
                for recipient_id, send_result in zip(recipients, results):
                    accepted = bool(getattr(send_result, "accepted", False))
                    delivered = getattr(send_result, "message", None)
                    observed.append(RecordedMessage(
                        delivered.message_id if isinstance(delivered, Message) else getattr(send_result, "attempted_message_id", None),
                        item.agent_id, recipient_id, item.step_index,
                        "accepted" if accepted else "rejected",
                        (delivered.content if policy.include_message_content and isinstance(delivered, Message)
                         else contents[len(observed) - len(item.observed_messages)]
                         if policy.include_message_content and isinstance(payload, Mapping) else None),
                        getattr(send_result, "sequence", None), getattr(send_result, "reason", None),
                        getattr(send_result, "reason_code", None),
                        delivered.episode_id if isinstance(delivered, Message) else result.episode_id,
                    ))

            turns.append(TurnRecord(
                step_index=item.step_index,
                agent_id=item.agent_id,
                observation_id=item.observation_id,
                outcome=item.outcome,
                model_call=model_call,
                action=action,
                dispatch_result=dispatch,
                tool_result=tool_result,
                failure=item.failure.to_dict() if item.failure else None,
                messages=tuple(observed),
                observed_tool_results=tuple(observed_tools),
                episode_id=item.episode_id,
                tool_attempt=tool_attempt,
            ))
            if item.tool_result is not None:
                tool_sources[id(item.tool_result)] = (
                    item.step_index,
                    str(item.action.action_id) if item.action is not None else None,
                )

        metadata = dict(execution_metadata or {})
        if backends:
            metadata.setdefault("backends", sorted(backends))
        if devices:
            metadata.setdefault("devices", sorted(devices))
        return cls(
            record_id=_record_id(result.episode_id),
            episode_id=result.episode_id,
            status=result.status.value,
            turns=tuple(turns),
            recorded_at=_iso(datetime.now(timezone.utc)) or "",
            started_at=_iso(result.started_at),
            ended_at=_iso(result.ended_at),
            scenario_id=scenario_id,
            task_id=task_id,
            task_version=task_version,
            partial=result.status is EpisodeStatus.FAILED,
            failure=result.failure.to_dict() if result.failure else None,
            agent_session_states=result.agent_session_states,
            pending_tool_results={
                agent_id: [
                    _tool_result_dict(value, policy.include_tool_outputs)
                    for value in values
                ]
                for agent_id, values in result.pending_tool_results.items()
            },
            cleanup={
                "attempted": result.cleanup_attempted,
                "succeeded": result.cleanup_succeeded,
                "error": result.cleanup_error,
            },
            execution_metadata=metadata,
            environment_metadata={
                **dict(result.initial_environment_metadata or {}),
                **dict(environment_metadata or {}),
                **({"portal_evidence": dict(result.evaluation_evidence)} if result.evaluation_evidence is not None else {}),
                **({"evidence_capture_error": result.evidence_capture_error} if result.evidence_capture_error else {}),
            },
            recording_policy=policy,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "episode_id": self.episode_id,
            "scenario_id": self.scenario_id,
            "task_id": self.task_id,
            "task_version": self.task_version,
            "status": self.status,
            "partial": self.partial,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "recorded_at": self.recorded_at,
            "turns": [turn.to_dict() for turn in self.turns],
            "failure": _thaw(self.failure) if self.failure is not None else None,
            "agent_session_states": _thaw(self.agent_session_states),
            "pending_tool_results": _thaw(self.pending_tool_results),
            "cleanup": _thaw(self.cleanup),
            "execution_metadata": _thaw(self.execution_metadata),
            "environment_metadata": _thaw(self.environment_metadata),
            "recording_policy": self.recording_policy.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EpisodeRecord:
        if not isinstance(value, Mapping):
            raise ValueError("episode record must be an object")
        data = dict(value)
        if data.get("schema_version") != 1:
            raise ValueError("unsupported episode record schema_version")
        data["turns"] = tuple(
            TurnRecord(
                step_index=turn["step_index"],
                agent_id=turn["agent_id"],
                observation_id=turn.get("observation_id"),
                outcome=turn["outcome"],
                model_call=turn.get("model_call"),
                action=turn.get("action"),
                dispatch_result=turn.get("dispatch_result"),
                tool_result=turn.get("tool_result"),
                failure=turn.get("failure"),
                messages=tuple(RecordedMessage(**message) for message in turn.get("messages", ())),
                observed_tool_results=tuple(turn.get("observed_tool_results", ())),
                episode_id=turn.get("episode_id"),
                tool_attempt=turn.get("tool_attempt"),
            )
            for turn in data.get("turns", ())
        )
        data["recording_policy"] = RecordingPolicy(**data.get("recording_policy", {}))
        return cls(**data)


def _record_id(episode_id: str) -> str:
    digest = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
    return f"episode-{digest}"


def _tool_result_dict(result: Any, include_output: bool) -> dict[str, Any]:
    data = result.to_dict()
    if not include_output:
        data["output"] = None
        data["output_recorded"] = False
    return data


def _dispatch_dict(result: Any, policy: RecordingPolicy) -> dict[str, Any] | None:
    if result is None:
        return None
    if isinstance(result, tuple) and all(hasattr(item, "accepted") for item in result):
        return {"kind": "message_batch", "results": [_dispatch_dict(item, policy) for item in result]}
    if hasattr(result, "accepted"):
        message = getattr(result, "message", None)
        message_data = message.to_dict() if isinstance(message, Message) else None
        if message_data is not None and not policy.include_message_content:
            message_data.pop("content", None)
        return {
            "kind": "message",
            "accepted": result.accepted,
            "message": message_data,
            "sequence": result.sequence,
            "reason": result.reason,
            "duplicate": result.duplicate,
            "reason_code": result.reason_code,
        }
    data = result.to_dict()
    if not policy.include_tool_outputs:
        data["output"] = None
        data["output_recorded"] = False
    return {"kind": "tool", **data}
