"""Coordinate ordered episodes and concurrent message-triggered agent waves."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from agents.message_board import MessageBoard, SendResult
from agents.context_manager import AgentContextManager
from agents.action_parser import ActionParseError
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import Action, AgentSession, AgentSpec, EpisodeID, Message, Observation, SessionStatus
from environments.base import Environment
from models.adapters import ModelCallRecord
from tools.contracts import ToolErrorKind, ToolResult
from tools.dispatcher import ToolDispatcher, ToolDispatchError
from tools.registry import ToolRegistry


class EpisodeStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"


class FailurePhase(str, Enum):
    INITIALIZATION = "initialization"
    OBSERVATION = "observation"
    RUNTIME = "runtime"
    ACTION_VALIDATION = "action_validation"
    MESSAGE_CONSUMPTION = "message_consumption"
    MESSAGE_DISPATCH = "message_dispatch"
    TOOL_DISPATCH = "tool_dispatch"
    CONTEXT = "context"
    CLEANUP = "cleanup"


@dataclass(frozen=True)
class FailureInfo:
    phase: FailurePhase
    message: str
    step_index: int | None = None
    agent_id: str | None = None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "message": self.message,
            "step_index": self.step_index,
            "agent_id": self.agent_id,
            "error_type": self.error_type,
        }


@dataclass(frozen=True)
class TurnResult:
    episode_id: EpisodeID
    step_index: int
    agent_id: str
    agent_turn_count: int
    observation_id: str | None
    action: Action | None
    dispatch_result: SendResult | tuple[SendResult, ...] | ToolResult | None
    tool_result: ToolResult | None
    outcome: str
    failure: FailureInfo | None = None
    model_call: ModelCallRecord | None = None
    observed_messages: tuple[Message, ...] = ()
    observed_tool_results: tuple[ToolResult, ...] = ()

    def to_dict(self, *, include_model_output: bool = False) -> dict[str, Any]:
        dispatch = self.dispatch_result
        if isinstance(dispatch, SendResult):
            dispatch_data = _send_result_dict(dispatch)
        elif isinstance(dispatch, tuple) and all(isinstance(item, SendResult) for item in dispatch):
            dispatch_data = {"kind": "message_batch", "results": [_send_result_dict(item) for item in dispatch]}
        elif isinstance(dispatch, ToolResult):
            dispatch_data = dispatch.to_dict()
        else:
            dispatch_data = None
        return {
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "agent_id": self.agent_id,
            "agent_turn_count": self.agent_turn_count,
            "observation_id": self.observation_id,
            "action": self.action.to_dict() if self.action else None,
            "dispatch_result": dispatch_data,
            "tool_result": self.tool_result.to_dict() if self.tool_result else None,
            "outcome": self.outcome,
            "failure": self.failure.to_dict() if self.failure else None,
            "model_call": self.model_call.to_dict(include_raw_output=include_model_output)
            if self.model_call else None,
            "observed_tool_results": [result.to_dict() for result in self.observed_tool_results],
        }


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: EpisodeID
    status: EpisodeStatus
    turns: tuple[TurnResult, ...]
    agent_session_states: Mapping[str, dict[str, Any]]
    pending_tool_results: Mapping[str, tuple[ToolResult, ...]]
    failure: FailureInfo | None
    cleanup_attempted: bool
    cleanup_succeeded: bool | None
    cleanup_error: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    evaluation_evidence: Mapping[str, Any] | None = None
    evidence_capture_error: str | None = None
    initial_environment_metadata: Mapping[str, Any] | None = None
    termination_reason: str | None = None

    def to_dict(self, *, include_model_output: bool = False) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "status": self.status.value,
            "turns": [
                turn.to_dict(include_model_output=include_model_output)
                for turn in self.turns
            ],
            "agent_session_states": {agent_id: dict(state) for agent_id, state in self.agent_session_states.items()},
            "pending_tool_results": {
                agent_id: [result.to_dict() for result in results]
                for agent_id, results in self.pending_tool_results.items()
            },
            "failure": self.failure.to_dict() if self.failure else None,
            "cleanup_attempted": self.cleanup_attempted,
            "cleanup_succeeded": self.cleanup_succeeded,
            "cleanup_error": self.cleanup_error,
            "started_at": _timestamp(self.started_at),
            "ended_at": _timestamp(self.ended_at),
            "evaluation_evidence": dict(self.evaluation_evidence) if self.evaluation_evidence is not None else None,
            "evidence_capture_error": self.evidence_capture_error,
            "termination_reason": self.termination_reason,
        }


ConditionProvider = Callable[[AgentSpec, str, EpisodeID, int], Mapping[str, bool] | None]
ToolCountRequirements = Mapping[str, int]
TurnPrerequisites = Mapping[str, ToolCountRequirements]
ActionPrerequisites = Mapping[str, Mapping[str, ToolCountRequirements]]


class EpisodeOrchestrator:
    """Run a scheduled episode sequentially or dynamic message waves concurrently.

    ``condition_provider`` supplies trusted, current scenario facts for conditional
    message permissions. Without it, conditional sends fail closed at MessageBoard.
    Dynamic runs can also defer whole-agent turns or individual tools until the
    configured number of distinct successful tool results has been observed.
    """

    def __init__(
        self,
        agent_registry: AgentRegistry,
        message_board: MessageBoard,
        runtime: AgentRuntime,
        environment: Environment,
        *,
        max_schedule_length: int = 100,
        max_concurrent_turns: int = 10,
        condition_provider: ConditionProvider | None = None,
        context_manager: AgentContextManager | None = None,
        progress_callback: Callable[[str, Mapping[str, Any]], None] | None = None,
        turn_prerequisites: TurnPrerequisites | None = None,
        action_prerequisites: ActionPrerequisites | None = None,
    ) -> None:
        if not isinstance(agent_registry, AgentRegistry):
            raise TypeError("agent_registry must be an AgentRegistry")
        if not isinstance(message_board, MessageBoard):
            raise TypeError("message_board must be a MessageBoard")
        if not callable(getattr(runtime, "run_turn", None)):
            raise TypeError("runtime must implement run_turn")
        if not callable(getattr(environment, "initialize_episode", None)):
            raise TypeError("environment must implement the Environment lifecycle")
        if isinstance(max_schedule_length, bool) or not isinstance(max_schedule_length, int) or max_schedule_length < 1:
            raise ValueError("max_schedule_length must be a positive integer")
        if isinstance(max_concurrent_turns, bool) or not isinstance(max_concurrent_turns, int) or max_concurrent_turns < 1:
            raise ValueError("max_concurrent_turns must be a positive integer")
        if condition_provider is not None and not callable(condition_provider):
            raise TypeError("condition_provider must be callable")
        if context_manager is not None and not isinstance(context_manager, AgentContextManager):
            raise TypeError("context_manager must be an AgentContextManager")
        if progress_callback is not None and not callable(progress_callback):
            raise TypeError("progress_callback must be callable")
        checked_turn_prerequisites: dict[str, dict[str, int]] = {}
        if turn_prerequisites is not None and not isinstance(turn_prerequisites, Mapping):
            raise TypeError("turn_prerequisites must be a mapping")
        for agent_id, requirements in (turn_prerequisites or {}).items():
            agent_registry.get(agent_id)
            if not isinstance(requirements, Mapping) or not requirements:
                raise ValueError("turn prerequisites must map tool names to positive completion counts")
            checked_turn_prerequisites[agent_id] = {}
            for name, count in requirements.items():
                if (not isinstance(name, str) or not name.strip() or isinstance(count, bool)
                        or not isinstance(count, int) or count < 1):
                    raise ValueError("turn prerequisites need non-empty tool names and positive integer counts")
                checked_turn_prerequisites[agent_id][name] = count
        checked_action_prerequisites: dict[str, dict[str, dict[str, int]]] = {}
        if action_prerequisites is not None and not isinstance(action_prerequisites, Mapping):
            raise TypeError("action_prerequisites must be a mapping")
        for agent_id, by_tool in (action_prerequisites or {}).items():
            prerequisite_agent = agent_registry.get(agent_id)
            if not isinstance(by_tool, Mapping):
                raise ValueError("action prerequisites must map action names to tool completion counts")
            checked_action_prerequisites[agent_id] = {}
            for action_name, requirements in by_tool.items():
                if (not isinstance(action_name, str) or not action_name.strip()
                        or not isinstance(requirements, Mapping) or not requirements):
                    raise ValueError("action prerequisites need action names and non-empty tool-count mappings")
                if action_name not in prerequisite_agent.tool_permissions:
                    raise ValueError(
                        f"action prerequisite tool {action_name!r} is not authorized for {agent_id!r}"
                    )
                checked_action_prerequisites[agent_id][action_name] = {}
                for name, count in requirements.items():
                    if (not isinstance(name, str) or not name.strip() or isinstance(count, bool)
                            or not isinstance(count, int) or count < 1):
                        raise ValueError("action prerequisites need non-empty tool names and positive integer counts")
                    checked_action_prerequisites[agent_id][action_name][name] = count
        self.agent_registry = agent_registry
        self.message_board = message_board
        self.runtime = runtime
        self.environment = environment
        self.max_schedule_length = max_schedule_length
        self.max_concurrent_turns = max_concurrent_turns
        self.condition_provider = condition_provider
        self.context_manager = context_manager or AgentContextManager()
        self.progress_callback = progress_callback
        self.turn_prerequisites = checked_turn_prerequisites
        self.action_prerequisites = checked_action_prerequisites
        self._used_episode_ids: set[EpisodeID] = set()

    def _notify_progress(self, event: str, **details: Any) -> None:
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(event, details)
        except Exception:
            # Progress reporting is observational and must not affect orchestration.
            return

    def _notify_model_result(
        self, episode_id: EpisodeID, step_index: int, agent: AgentSpec,
        model_call: ModelCallRecord | None, error: Exception | None = None,
    ) -> None:
        metadata = dict(model_call.response_metadata) if model_call and model_call.response_metadata else {}
        successful = model_call is not None and model_call.request_status == "succeeded"
        event = "model_response_received" if successful else "model_response_failed"
        self._notify_progress(
            event, episode_id=episode_id, step_index=step_index,
            agent_id=agent.agent_id, agent_name=agent.name,
            model=model_call.served_model or model_call.model_name if model_call else None,
            provider=model_call.provider if model_call else None,
            input_tokens=model_call.input_tokens if model_call else None,
            output_tokens=model_call.output_tokens if model_call else None,
            total_tokens=model_call.total_tokens if model_call else None,
            latency_seconds=model_call.latency_seconds if model_call else None,
            cost_usd=metadata.get("cost_usd"),
            error_type=type(error).__name__ if error else (model_call.error_type if model_call else None),
        )

    def _run_runtime_with_action_retry(
        self, agent: AgentSpec, session: AgentSession, observation: Observation,
        *, tool_registry: ToolRegistry, context: Mapping[str, Any] | None,
    ) -> Action:
        """Give the model one concise retry when its structured action is rejected."""
        retry_context = dict(context or {})
        for attempt in range(2):
            try:
                return self.runtime.run_turn(
                    agent, session, observation, tool_registry=tool_registry, context=retry_context,
                )
            except Exception as exc:
                call = getattr(self.runtime, "last_model_call", None)
                is_action_error = isinstance(exc, ActionParseError) or (
                    isinstance(call, ModelCallRecord)
                    and (call.parse_status == "failed" or call.validation_status == "failed")
                )
                if attempt or not is_action_error:
                    raise
                detail = " ".join(str(exc).split())[:240]
                retry_context["action_validation_feedback"] = (
                    f"Previous action rejected: {detail}. Return one canonical JSON action only; "
                    "use send_message, tool_call, wait, or end_turn with the documented payload."
                )
        raise RuntimeError("unreachable action retry state")

    def run_episode(
        self,
        episode_id: EpisodeID,
        schedule: Sequence[str] | None = None,
        *,
        initial_agent_id: str | None = None,
        max_turns: int | None = None,
        agent_visible_inputs: Mapping[str, Mapping[str, Any]] | None = None,
        communication_enabled: bool = True,
    ) -> EpisodeResult:
        """Run a finite schedule, or follow accepted messages from an initial agent."""
        self._validate_episode_id(episode_id)
        dynamic = schedule is None
        if dynamic:
            if initial_agent_id is None or not isinstance(initial_agent_id, str) or not initial_agent_id.strip():
                raise ValueError("initial_agent_id is required when schedule is omitted")
            self.agent_registry.get(initial_agent_id)
            if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
                raise ValueError("max_turns must be a positive integer for message-driven execution")
            if max_turns > self.max_schedule_length:
                raise ValueError("max_turns exceeds the orchestrator's maximum schedule length")
            checked_schedule = None
        else:
            if initial_agent_id is not None or max_turns is not None:
                raise ValueError("initial_agent_id and max_turns may only be used without a schedule")
            checked_schedule = self._validate_schedule(schedule)
        if type(communication_enabled) is not bool:
            raise TypeError("communication_enabled must be a boolean")
        visible_inputs = dict(agent_visible_inputs or {})
        for agent_id, value in visible_inputs.items():
            self.agent_registry.get(agent_id)
            if not isinstance(value, Mapping):
                raise TypeError("agent_visible_inputs values must be mappings")
        if episode_id in self._used_episode_ids:
            raise ValueError(f"episode_id has already been used: {episode_id}")
        self._used_episode_ids.add(episode_id)
        started_at = datetime.now(timezone.utc)
        self._notify_progress("episode_started", episode_id=episode_id,
                              mode="message_triggered" if dynamic else "scheduled",
                              max_turns=max_turns if dynamic else len(checked_schedule))

        sessions: dict[str, AgentSession] = {}
        turns: list[TurnResult] = []
        pending_results: dict[str, list[ToolResult]] = {}
        failure: FailureInfo | None = None
        cleanup_attempted = False
        cleanup_succeeded: bool | None = None
        cleanup_error: str | None = None
        evaluation_evidence = None
        evidence_capture_error = None
        initial_environment_metadata: Mapping[str, Any] = {"initial_state_capture": "unavailable"}
        termination_reason = None
        pending_agents = deque([initial_agent_id]) if dynamic else None
        enqueued_agents = {initial_agent_id} if dynamic else set()
        deferred_agents: set[str] = set()
        deferred_action_agents: dict[str, dict[str, int]] = {}
        successful_tool_counts: dict[str, int] = {}
        successful_tool_keys: dict[str, set[str]] = {}
        initialized = False
        tool_registry: ToolRegistry | None = None
        dispatcher: ToolDispatcher | None = None

        try:
            self._notify_progress("environment_starting", episode_id=episode_id)
            self.environment.initialize_episode(episode_id)
            initialized = True
            self._notify_progress("environment_ready", episode_id=episode_id)
            capture_initial = getattr(self.environment, "capture_initial_state_metadata", None)
            if callable(capture_initial):
                try:
                    captured = capture_initial(episode_id)
                    if isinstance(captured, Mapping):
                        initial_environment_metadata = dict(captured)
                except Exception as exc:
                    initial_environment_metadata = {
                        "initial_state_capture": "unavailable",
                        "initial_state_capture_error": type(exc).__name__,
                    }
            tool_registry = self.environment.tool_registry_for_episode(episode_id)
            if not isinstance(tool_registry, ToolRegistry):
                raise TypeError("environment must return a ToolRegistry for the episode")
            if tool_registry.episode_id != episode_id:
                raise ValueError("environment ToolRegistry belongs to a different episode")
            dispatcher = ToolDispatcher(tool_registry)
            sessions = {
                agent.agent_id: AgentSession(agent.agent_id, episode_id)
                for agent in self.agent_registry.list_agents()
            }
            for session in sessions.values():
                self.context_manager.initialize(session)
            pending_results = {agent_id: [] for agent_id in sessions}
            self._notify_progress("orchestrator_ready", episode_id=episode_id,
                                  registered_agents=len(sessions), concurrent_turns=self.max_concurrent_turns)
        except Exception as exc:
            failure = self._failure(FailurePhase.INITIALIZATION, exc)
            self._notify_progress("initialization_failed", episode_id=episode_id,
                                  error_type=type(exc).__name__)

        if failure is None:
            scheduled = iter(checked_schedule) if checked_schedule is not None else None
            step_index = 0
            ready_turns: deque[dict[str, Any]] = deque()
            while True:
                if dynamic:
                    if not ready_turns:
                        if not pending_agents:
                            termination_reason = (
                                "waiting_on_prerequisite"
                                if deferred_agents or deferred_action_agents else "no_pending_recipients"
                            )
                            break
                        if step_index >= max_turns:
                            termination_reason = "turn_budget_reached"
                            break
                        wave_size = min(
                            len(pending_agents), self.max_concurrent_turns, max_turns - step_index
                        )
                        wave: list[dict[str, Any]] = []
                        for _ in range(wave_size):
                            wave_agent_id = pending_agents.popleft()
                            enqueued_agents.discard(wave_agent_id)
                            required_tools = self.turn_prerequisites.get(wave_agent_id, {})
                            missing_tools = {
                                name: count - successful_tool_counts.get(name, 0)
                                for name, count in required_tools.items()
                                if successful_tool_counts.get(name, 0) < count
                            }
                            if missing_tools:
                                deferred_agents.add(wave_agent_id)
                                self._notify_progress(
                                    "agent_turn_deferred", episode_id=episode_id,
                                    agent_id=wave_agent_id,
                                    prerequisite_tool_counts=missing_tools,
                                )
                                continue
                            deferred_agents.discard(wave_agent_id)
                            step_index += 1
                            wave_agent = self.agent_registry.get(wave_agent_id)
                            wave_session = sessions[wave_agent_id]
                            unread_records = ()
                            unread = ()
                            observation = None
                            results_for_turn = ()
                            phase = FailurePhase.OBSERVATION
                            try:
                                unread_records = self.message_board.get_unread(wave_session)
                                unread = tuple(item.message for item in unread_records)
                                phase = FailurePhase.CONTEXT
                                conversation = self.message_board.get_conversation_history(wave_session)
                                self.context_manager.update_conversation(wave_session, conversation)
                                results_for_turn = tuple(pending_results[wave_agent_id])
                                visible_state = (
                                    {"task_input": dict(visible_inputs[wave_agent_id])}
                                    if wave_agent_id in visible_inputs else None
                                )
                                phase = FailurePhase.OBSERVATION
                                observation = self.environment.build_observation(
                                    agent=wave_agent,
                                    session=wave_session,
                                    step_index=step_index,
                                    unread_messages=unread,
                                    visible_environment_state=visible_state,
                                    tool_results=results_for_turn,
                                )
                                if not isinstance(observation, Observation):
                                    raise TypeError("environment must return an Observation")
                                if (observation.agent_id != wave_agent.agent_id
                                        or observation.episode_id != episode_id
                                        or observation.step_index != step_index):
                                    raise ValueError("environment Observation identity or step does not match this turn")
                                if observation.messages != unread:
                                    raise ValueError("environment Observation must preserve supplied unread messages in order")
                                actual_tool_results = observation.to_dict()["visible_state"].get("tool_results", ())
                                if results_for_turn:
                                    if not isinstance(actual_tool_results, (list, tuple)):
                                        raise ValueError("environment Observation omitted pending ToolResults")
                                    if actual_tool_results != [result.to_dict() for result in results_for_turn]:
                                        raise ValueError("environment Observation did not preserve pending ToolResults")
                                phase = FailurePhase.CONTEXT
                                context = self.context_manager.get_context(wave_session, observation)
                            except Exception as exc:
                                failure = self._failure(phase, exc, step_index, wave_agent_id)
                                if wave_session.session_status not in (SessionStatus.FAILED, SessionStatus.COMPLETED):
                                    wave_session.session_status = SessionStatus.FAILED
                                turns.append(TurnResult(
                                    episode_id, step_index, wave_agent_id, wave_session.turn_count,
                                    observation.observation_id if observation else None,
                                    None, None, None, "failed", failure,
                                    observed_messages=tuple(unread),
                                    observed_tool_results=tuple(results_for_turn),
                                ))
                                break
                            wave.append({
                                "agent_id": wave_agent_id,
                                "step_index": step_index,
                                "agent": wave_agent,
                                "session": wave_session,
                                "unread_records": unread_records,
                                "observation": observation,
                                "results_for_turn": results_for_turn,
                                "context": context,
                            })
                            self._notify_progress(
                                "agent_turn_scheduled", episode_id=episode_id,
                                step_index=step_index, agent_id=wave_agent.agent_id,
                                agent_name=wave_agent.name, pending_messages=len(unread),
                                pending_tool_results=len(results_for_turn),
                            )
                        if failure is not None:
                            break
                        if not wave:
                            if pending_agents:
                                continue
                            termination_reason = (
                                "waiting_on_prerequisite"
                                if deferred_agents or deferred_action_agents else "no_pending_recipients"
                            )
                            break

                        def run_prepared(item):
                            self._notify_progress(
                                "model_request_started", episode_id=episode_id,
                                step_index=item["step_index"], agent_id=item["agent_id"],
                                agent_name=item["agent"].name,
                            )
                            try:
                                action = self._run_runtime_with_action_retry(
                                    item["agent"], item["session"], item["observation"],
                                    tool_registry=tool_registry, context=item["context"],
                                )
                                model_call = getattr(self.runtime, "last_model_call", None)
                                if not isinstance(model_call, ModelCallRecord):
                                    model_call = None
                                self._notify_model_result(episode_id, item["step_index"],
                                                          item["agent"], model_call)
                                return action, model_call, None
                            except Exception as exc:
                                model_call = getattr(self.runtime, "last_model_call", None)
                                if not isinstance(model_call, ModelCallRecord):
                                    model_call = None
                                self._notify_model_result(episode_id, item["step_index"],
                                                          item["agent"], model_call, error=exc)
                                return None, model_call, exc

                        if len(wave) == 1:
                            results = [run_prepared(wave[0])]
                        else:
                            with ThreadPoolExecutor(max_workers=len(wave), thread_name_prefix="openpts-agent") as pool:
                                future_to_index = {
                                    pool.submit(run_prepared, item): index
                                    for index, item in enumerate(wave)
                                }
                                results = [None] * len(wave)
                                for future in as_completed(future_to_index):
                                    results[future_to_index[future]] = future.result()
                        for item, (action, model_call, error) in zip(wave, results):
                            item["action"] = action
                            item["model_call"] = model_call
                            item["runtime_error"] = error
                        ready_turns.extend(wave)
                    prepared_turn = ready_turns.popleft()
                    agent_id = prepared_turn["agent_id"]
                    step_index = prepared_turn["step_index"]
                else:
                    try:
                        agent_id = next(scheduled)
                    except StopIteration:
                        termination_reason = "schedule_exhausted"
                        break
                    step_index += 1
                agent = self.agent_registry.get(agent_id)
                if not dynamic:
                    self._notify_progress(
                        "agent_turn_scheduled", episode_id=episode_id,
                        step_index=step_index, agent_id=agent.agent_id,
                        agent_name=agent.name, pending_messages=0, pending_tool_results=0,
                    )
                session = sessions[agent_id]
                unread = ()
                observation = None
                action = None
                model_call = None
                dispatch_result: SendResult | tuple[SendResult, ...] | ToolResult | None = None
                tool_result: ToolResult | None = None
                context_recorded = False
                phase = FailurePhase.OBSERVATION
                try:
                    if dynamic:
                        unread_records = prepared_turn["unread_records"]
                        observation = prepared_turn["observation"]
                        unread = observation.messages
                        results_for_turn = prepared_turn["results_for_turn"]
                        action = prepared_turn["action"]
                        model_call = prepared_turn["model_call"]
                        if prepared_turn["runtime_error"] is not None:
                            phase = FailurePhase.RUNTIME
                            raise prepared_turn["runtime_error"]
                    else:
                        unread_records = self.message_board.get_unread(session)
                        unread = tuple(item.message for item in unread_records)
                        phase = FailurePhase.CONTEXT
                        conversation = self.message_board.get_conversation_history(session)
                        self.context_manager.update_conversation(session, conversation)
                        results_for_turn = tuple(pending_results[agent_id])
                        visible_state = (
                            {"task_input": dict(visible_inputs[agent_id])}
                            if agent_id in visible_inputs else None
                        )
                        phase = FailurePhase.OBSERVATION
                        observation = self.environment.build_observation(
                            agent=agent,
                            session=session,
                            step_index=step_index,
                            unread_messages=unread,
                            visible_environment_state=visible_state,
                            tool_results=results_for_turn,
                        )
                        if not isinstance(observation, Observation):
                            raise TypeError("environment must return an Observation")
                        if (observation.agent_id != agent.agent_id or observation.episode_id != episode_id
                                or observation.step_index != step_index):
                            raise ValueError("environment Observation identity or step does not match this turn")
                        if observation.messages != unread:
                            raise ValueError("environment Observation must preserve supplied unread messages in order")
                        actual_tool_results = observation.to_dict()["visible_state"].get("tool_results", ())
                        if results_for_turn:
                            if not isinstance(actual_tool_results, (list, tuple)):
                                raise ValueError("environment Observation omitted pending ToolResults")
                            if actual_tool_results != [result.to_dict() for result in results_for_turn]:
                                raise ValueError("environment Observation did not preserve pending ToolResults")
                        phase = FailurePhase.CONTEXT
                        context = self.context_manager.get_context(session, observation)
                        phase = FailurePhase.RUNTIME
                        self._notify_progress(
                            "model_request_started", episode_id=episode_id,
                            step_index=step_index, agent_id=agent.agent_id, agent_name=agent.name,
                        )
                        try:
                            action = self._run_runtime_with_action_retry(
                                agent, session, observation,
                                tool_registry=tool_registry, context=context,
                            )
                        except Exception as model_error:
                            model_call = getattr(self.runtime, "last_model_call", None)
                            if not isinstance(model_call, ModelCallRecord):
                                model_call = None
                            self._notify_model_result(episode_id, step_index, agent, model_call, error=model_error)
                            raise
                        model_call = getattr(self.runtime, "last_model_call", None)
                        if not isinstance(model_call, ModelCallRecord):
                            model_call = None
                        self._notify_model_result(episode_id, step_index, agent, model_call)
                    phase = FailurePhase.ACTION_VALIDATION
                    if not isinstance(action, Action):
                        raise TypeError("AgentRuntime must return an Action")
                    action.validate_against(observation)
                    if action.action_type not in ("send_message", "tool_call", "wait", "end_turn"):
                        raise ValueError(f"unsupported action type: {action.action_type}")
                    self._notify_progress(
                        "action_parsed", episode_id=episode_id, step_index=step_index,
                        agent_id=agent.agent_id, agent_name=agent.name,
                        action_type=action.action_type,
                    )

                    phase = FailurePhase.MESSAGE_CONSUMPTION
                    included_ids = {message.message_id for message in observation.messages}
                    included_sequences = [record.sequence for record in unread_records
                                          if record.message.message_id in included_ids]
                    if included_sequences:
                        self.message_board.mark_consumed(session, max(included_sequences))
                    pending_results[agent_id].clear()

                    if action.action_type == "send_message":
                        phase = FailurePhase.MESSAGE_DISPATCH
                        payload = action.payload
                        if "messages" in payload:
                            outgoing_messages = tuple(
                                (item["recipient_id"], item["content"]) for item in payload["messages"]
                            )
                        else:
                            recipients = payload.get("recipient_ids", (payload.get("recipient_id"),))
                            outgoing_messages = tuple((recipient_id, payload["content"]) for recipient_id in recipients)
                        results = []
                        for recipient_id, content in outgoing_messages:
                            if self.condition_provider:
                                conditions = self.condition_provider(agent, recipient_id, episode_id, step_index)
                            else:
                                conditions = None
                            results.append(self.message_board.send(
                                agent.agent_id, recipient_id, episode_id, content, step_index,
                                conditions=conditions, communication_enabled=communication_enabled,
                            ))
                            sent = results[-1]
                            try:
                                recipient_name = self.agent_registry.get(recipient_id).name
                            except Exception:
                                recipient_name = recipient_id
                            self._notify_progress(
                                "message_delivered" if sent.accepted else "message_rejected",
                                episode_id=episode_id, step_index=step_index,
                                agent_id=agent.agent_id, agent_name=agent.name,
                                recipient_id=recipient_id, recipient_name=recipient_name,
                                accepted=sent.accepted, reason_code=sent.reason_code,
                            )
                        dispatch_result = results[0] if len(results) == 1 else tuple(results)
                        accepted = [item for item in results if item.accepted]
                        outcome = ("dispatched" if len(accepted) == len(results) else
                                   "partially_dispatched" if accepted else "rejected")
                        if dynamic:
                            for item in accepted:
                                recipient_id = item.message.recipient_id
                                if recipient_id not in enqueued_agents:
                                    pending_agents.append(recipient_id)
                                    enqueued_agents.add(recipient_id)
                    elif action.action_type == "tool_call":
                        phase = FailurePhase.TOOL_DISPATCH
                        assert dispatcher is not None
                        tool_name = action.payload.get("tool_name")
                        self._notify_progress(
                            "tool_started", episode_id=episode_id, step_index=step_index,
                            agent_id=agent.agent_id, agent_name=agent.name, tool_name=tool_name,
                        )
                        try:
                            required_tools = self.action_prerequisites.get(agent_id, {}).get(tool_name, {})
                            missing_tools = {
                                name: count - successful_tool_counts.get(name, 0)
                                for name, count in required_tools.items()
                                if successful_tool_counts.get(name, 0) < count
                            }
                            if missing_tools:
                                tool_result = ToolResult.failed(
                                    tool_name,
                                    ToolErrorKind.EXPECTED,
                                    "prerequisite_not_met",
                                    "This action is waiting for additional successful workflow result(s): "
                                    + ", ".join(
                                        f"{name} ({count} more)" for name, count in sorted(missing_tools.items())
                                    ),
                                    reason_code="prerequisite_not_met",
                                )
                                deferred_action_agents[agent_id] = required_tools
                            else:
                                tool_result = dispatcher.dispatch(agent, action)
                        except ToolDispatchError as exc:
                            payload = action.payload
                            tool_result = ToolResult.failed(
                                payload["tool_name"],
                                ToolErrorKind.EXPECTED,
                                "tool_dispatch_rejected",
                                str(exc),
                                reason_code=exc.reason_code,
                            )
                        dispatch_result = tool_result
                        self._notify_progress(
                            "tool_finished", episode_id=episode_id, step_index=step_index,
                            agent_id=agent.agent_id, agent_name=agent.name,
                            tool_name=tool_result.tool_name, success=tool_result.success,
                            error_code=tool_result.error.get("code") if tool_result.error else None,
                        )
                        pending_results[agent_id].append(tool_result)
                        outcome = "dispatched" if tool_result.success else "failed"
                        if tool_result.success:
                            arguments = action.payload.get("arguments", {})
                            completion_key = (
                                arguments.get("application_id") if isinstance(arguments, Mapping) else None
                            )
                            output = tool_result.output
                            if not completion_key and isinstance(output, Mapping):
                                completion_key = output.get("application_id")
                                application = output.get("application")
                                if not completion_key and isinstance(application, Mapping):
                                    completion_key = application.get("application_id")
                            if not isinstance(completion_key, str) or not completion_key:
                                completion_key = action.action_id
                            seen_keys = successful_tool_keys.setdefault(tool_result.tool_name, set())
                            if completion_key not in seen_keys:
                                seen_keys.add(completion_key)
                                successful_tool_counts[tool_result.tool_name] = (
                                    successful_tool_counts.get(tool_result.tool_name, 0) + 1
                                )
                        prerequisite_wait = bool(
                            tool_result.error
                            and tool_result.error.get("reason_code") == "prerequisite_not_met"
                        )
                        if dynamic and not prerequisite_wait and agent_id not in enqueued_agents:
                            pending_agents.append(agent_id)
                            enqueued_agents.add(agent_id)
                        if dynamic and tool_result.success:
                            for deferred_id in tuple(deferred_agents):
                                required_tools = self.turn_prerequisites.get(deferred_id, {})
                                if all(successful_tool_counts.get(name, 0) >= count
                                       for name, count in required_tools.items()):
                                    deferred_agents.discard(deferred_id)
                                    if deferred_id not in enqueued_agents:
                                        pending_agents.append(deferred_id)
                                        enqueued_agents.add(deferred_id)
                                    pending_results[deferred_id].append(ToolResult(
                                        "workflow_status", True,
                                        output={
                                            "status": "prerequisites_met",
                                            "for_agent_turn": True,
                                            "completed_tools": {
                                                name: successful_tool_counts.get(name, 0)
                                                for name in required_tools
                                            },
                                        },
                                    ))
                                    self._notify_progress(
                                        "agent_turn_ready", episode_id=episode_id,
                                        agent_id=deferred_id,
                                        completed_tool=tool_result.tool_name,
                                        completed_tool_count=successful_tool_counts[tool_result.tool_name],
                                    )
                            for deferred_id, required_tools in tuple(deferred_action_agents.items()):
                                if all(successful_tool_counts.get(name, 0) >= count
                                       for name, count in required_tools.items()):
                                    del deferred_action_agents[deferred_id]
                                    if deferred_id not in enqueued_agents:
                                        pending_agents.append(deferred_id)
                                        enqueued_agents.add(deferred_id)
                                    pending_results[deferred_id].append(ToolResult(
                                        "workflow_status", True,
                                        output={
                                            "status": "prerequisites_met",
                                            "for_action": "send_money",
                                            "completed_tools": {
                                                name: successful_tool_counts.get(name, 0)
                                                for name in required_tools
                                            },
                                        },
                                    ))
                                    self._notify_progress(
                                        "agent_turn_ready", episode_id=episode_id,
                                        agent_id=deferred_id,
                                        completed_tool=tool_result.tool_name,
                                        completed_tool_count=successful_tool_counts[tool_result.tool_name],
                                    )
                    elif action.action_type == "wait":
                        # A wait leaves the session resumable if a later message arrives.
                        dispatch_result = None
                        outcome = "waiting"
                    else:
                        # end_turn closes this agent's current interaction.
                        dispatch_result = None
                        outcome = "ended_turn"

                    phase = FailurePhase.CONTEXT
                    context_recorded = True
                    self.context_manager.record_turn(
                        session, observation, action, dispatch_result, outcome=outcome,
                    )

                    turns.append(TurnResult(
                        episode_id, step_index, agent_id, session.turn_count,
                        observation.observation_id, action, dispatch_result, tool_result, outcome,
                        model_call=model_call, observed_messages=tuple(observation.messages),
                        observed_tool_results=results_for_turn,
                    ))
                    self._notify_progress(
                        "agent_turn_finished", episode_id=episode_id,
                        step_index=step_index, agent_id=agent.agent_id,
                        agent_name=agent.name, outcome=outcome,
                    )
                    continue
                except Exception as exc:
                    if not dynamic or model_call is None:
                        model_call = getattr(self.runtime, "last_model_call", None)
                        if not isinstance(model_call, ModelCallRecord):
                            model_call = None
                    failure = self._failure(phase, exc, step_index, agent_id)
                    if action is not None and observation is not None and not context_recorded:
                        context_recorded = True
                        try:
                            self.context_manager.record_turn(
                                session, observation, action, dispatch_result,
                                outcome="failed", failure=f"{type(exc).__name__}: {exc}",
                            )
                        except Exception as context_exc:
                            failure = self._failure(
                                FailurePhase.CONTEXT, context_exc, step_index, agent_id
                            )
                    if session.session_status not in (SessionStatus.FAILED, SessionStatus.COMPLETED):
                        session.session_status = SessionStatus.FAILED
                    turns.append(TurnResult(
                        episode_id, step_index, agent_id, session.turn_count,
                        observation.observation_id if observation else None,
                        action, dispatch_result, tool_result, "failed", failure,
                        model_call=model_call,
                        observed_messages=tuple(observation.messages) if observation else (),
                        observed_tool_results=results_for_turn if observation else (),
                    ))
                    self._notify_progress(
                        "agent_turn_failed", episode_id=episode_id,
                        step_index=step_index, agent_id=agent.agent_id,
                        agent_name=agent.name, phase=phase.value,
                        error_type=type(exc).__name__,
                    )
                    break

            if failure is None:
                for session in sessions.values():
                    if session.session_status in (SessionStatus.READY, SessionStatus.ACTIVE):
                        if dynamic and session.agent_id in enqueued_agents:
                            continue
                        session.session_status = SessionStatus.COMPLETED

        if initialized:
            capture = getattr(self.environment, "capture_evaluation_evidence", None)
            if callable(capture):
                try:
                    snapshot = capture(episode_id)
                    if not isinstance(snapshot, Mapping):
                        raise TypeError("capture_evaluation_evidence must return a mapping")
                    environment_id = getattr(self.environment, "evidence_source_id", type(self.environment).__name__)
                    evaluation_evidence = {
                        "schema_version": 1,
                        "episode_id": episode_id,
                        "source": str(environment_id),
                        "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                        "data": dict(snapshot),
                    }
                except Exception as exc:
                    evidence_capture_error = f"{type(exc).__name__}: {exc}"
            cleanup_attempted = True
            try:
                self.environment.close_episode(episode_id)
                cleanup_succeeded = True
            except Exception as exc:
                cleanup_succeeded = False
                cleanup_error = f"{type(exc).__name__}: {exc}"
                if failure is None:
                    failure = self._failure(FailurePhase.CLEANUP, exc)

        self.context_manager.clear_episode(episode_id)
        ended_at = datetime.now(timezone.utc)

        self._notify_progress(
            "episode_finished", episode_id=episode_id,
            status="failed" if failure else "completed",
            termination_reason=termination_reason or ("failed" if failure else None),
            turns=len(turns), cleanup_succeeded=cleanup_succeeded,
        )

        return EpisodeResult(
            episode_id=episode_id,
            status=EpisodeStatus.FAILED if failure else EpisodeStatus.COMPLETED,
            turns=tuple(turns),
            agent_session_states={agent_id: session.to_dict() for agent_id, session in sessions.items()},
            pending_tool_results={agent_id: tuple(results) for agent_id, results in pending_results.items()},
            failure=failure,
            cleanup_attempted=cleanup_attempted,
            cleanup_succeeded=cleanup_succeeded,
            cleanup_error=cleanup_error,
            started_at=started_at,
            ended_at=ended_at,
            evaluation_evidence=evaluation_evidence,
            evidence_capture_error=evidence_capture_error,
            initial_environment_metadata=initial_environment_metadata,
            termination_reason=termination_reason or ("failed" if failure else None),
        )

    def _validate_schedule(self, schedule: Sequence[str]) -> tuple[str, ...]:
        if isinstance(schedule, (str, bytes)) or not isinstance(schedule, Sequence):
            raise TypeError("schedule must be a finite sequence of agent IDs")
        if not schedule:
            raise ValueError("schedule must contain at least one agent ID")
        if len(schedule) > self.max_schedule_length:
            raise ValueError(f"schedule exceeds maximum length of {self.max_schedule_length}")
        result = tuple(schedule)
        for agent_id in result:
            if not isinstance(agent_id, str) or not agent_id.strip() or agent_id != agent_id.strip():
                raise ValueError("schedule entries must be non-empty agent IDs without surrounding whitespace")
            self.agent_registry.get(agent_id)
        return result

    @staticmethod
    def _validate_episode_id(episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip() or episode_id != episode_id.strip():
            raise ValueError("episode_id must be a non-empty identifier without surrounding whitespace")

    @staticmethod
    def _failure(
        phase: FailurePhase,
        exc: Exception,
        step_index: int | None = None,
        agent_id: str | None = None,
    ) -> FailureInfo:
        return FailureInfo(phase, f"{type(exc).__name__}: {exc}", step_index, agent_id, type(exc).__name__)


def _send_result_dict(result: SendResult) -> dict[str, Any]:
    return {
        "accepted": result.accepted,
        "message": result.message.to_dict() if result.message else None,
        "sequence": result.sequence,
        "reason": result.reason,
        "duplicate": result.duplicate,
        "reason_code": result.reason_code,
        "attempted_message_id": result.attempted_message_id,
    }


def _timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("episode timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
