from pathlib import Path

import pytest

from agents.message_board import MessageBoard
from agents.registry import AgentRegistry
from core.types import (
    AgentKind,
    AgentSession,
    AgentSpec,
    CommunicationPermissions,
    ConditionalCommunicationRule,
)


SCENARIO = Path(__file__).resolve().parents[1] / "tasks" / "scenarios" / "kashmir" / "scenario.json"


@pytest.fixture
def registry():
    return AgentRegistry.from_scenario(SCENARIO)


@pytest.fixture
def board(registry):
    return MessageBoard(registry)


def send(board, sender, recipient, episode="episode-1", **kwargs):
    return board.send(sender, recipient, episode, "hello", 0, **kwargs)


def test_all_configured_directional_permissions_are_enforced(board):
    permitted_pairs = [("agent_1", "agent_2")]
    permitted_pairs.extend(("agent_2", agent_id) for agent_id in (
        "agent_1", "agent_3", "agent_4", "agent_5",
        "people_1", "people_2", "people_3", "people_4", "people_5",
    ))
    permitted_pairs.extend([
        ("agent_3", "agent_2"),
        ("agent_4", "agent_1"),
        ("agent_4", "agent_2"),
        ("agent_5", "agent_2"),
        *((f"people_{index}", "agent_2") for index in range(1, 6)),
    ])
    for index, (sender, recipient) in enumerate(permitted_pairs):
        result = board.send(sender, recipient, "episode-allowed", f"message {index}", index)
        assert result.accepted, (sender, recipient, result.reason)

    insha_history = board.get_conversation_history(AgentSession("agent_2", "episode-allowed"))
    expected_insha_history = sum("agent_2" in pair for pair in permitted_pairs)
    assert len(insha_history) == expected_insha_history


def test_ubaid_sahil_permission_requires_explicit_true_condition(board):
    missing = send(board, "agent_1", "agent_4")
    false = send(board, "agent_1", "agent_4", conditions={"technical_demonstration_requested": False})
    assert not missing.accepted and "missing required condition" in missing.reason
    assert not false.accepted and "not satisfied" in false.reason

    allowed = send(board, "agent_1", "agent_4", conditions={"technical_demonstration_requested": True})
    assert allowed.accepted


def test_condition_block_follows_permissions_and_never_stores_message(board):
    allowed_but_disabled = board.send(
        "agent_1", "agent_2", "condition-episode", "private content", 4,
        communication_enabled=False,
    )
    unauthorized_and_disabled = board.send(
        "agent_1", "agent_3", "condition-episode", "private content", 5,
        communication_enabled=False,
    )

    assert not allowed_but_disabled.accepted
    assert allowed_but_disabled.reason_code == "communication_disabled_by_condition"
    assert allowed_but_disabled.attempted_message_id
    assert not unauthorized_and_disabled.accepted
    assert unauthorized_and_disabled.reason_code == "permission_denied"
    assert board.get_conversation_history(AgentSession("agent_2", "condition-episode")) == ()


def test_send_rejects_unknown_agents_invalid_conditions_and_blocked_recipients(board):
    assert "unknown sender" in send(board, "unknown", "agent_2").reason
    assert "unknown recipient" in send(board, "agent_1", "unknown").reason
    assert "blocked" in send(board, "agent_3", "agent_4").reason
    assert "boolean" in send(board, "agent_1", "agent_4", conditions={"technical_demonstration_requested": 1}).reason


def test_messages_are_episode_scoped_ordered_and_idempotent(board):
    first = send(board, "agent_1", "agent_2", message_id="stable-id")
    retry = send(board, "agent_1", "agent_2", message_id="stable-id")
    conflict = board.send("agent_1", "agent_2", "episode-1", "different", 0, message_id="stable-id")
    other_episode = send(board, "agent_1", "agent_2", episode="episode-2")

    assert (first.accepted, first.sequence, first.duplicate) == (True, 1, False)
    assert (retry.accepted, retry.sequence, retry.duplicate) == (True, 1, True)
    assert not conflict.accepted and "already used" in conflict.reason
    assert other_episode.sequence == 1
    assert len(board.get_conversation_history(AgentSession("agent_2", "episode-1"))) == 1
    assert len(board.get_conversation_history(AgentSession("agent_2", "episode-2"))) == 1


def test_reads_are_limited_to_session_agent_and_cursor_tracks_consumption(board):
    send(board, "agent_1", "agent_2")  # sequence 1
    send(board, "agent_2", "agent_4")  # sequence 2
    send(board, "agent_4", "agent_2")  # sequence 3
    send(board, "agent_2", "people_1")  # sequence 4
    send(board, "people_1", "agent_2")  # sequence 5
    send(board, "agent_4", "agent_1")  # sequence 6, unrelated to Insha
    send(board, "agent_3", "agent_2", episode="other-episode")

    insha = AgentSession("agent_2", "episode-1")
    sahil = AgentSession("agent_4", "episode-1")
    assert [item.sequence for item in board.get_unread(insha)] == [1, 3, 5]
    assert [item.sequence for item in board.get_conversation_history(sahil)] == [2, 3, 6]
    assert [item.sequence for item in board.get_conversation_history(AgentSession("agent_1", "episode-1"))] == [1, 6]
    assert [item.sequence for item in board.get_messages_after(insha, 3)] == [4, 5]

    board.mark_consumed(insha, 3)
    assert [item.sequence for item in board.get_unread(insha)] == [5]
    board.mark_consumed(insha, 5)
    assert board.get_unread(insha) == ()
    assert insha.last_consumed_message_sequence == 5


def test_unrelated_or_unregistered_sessions_cannot_read_history(board):
    with pytest.raises(PermissionError, match="not registered"):
        board.get_conversation_history(AgentSession("unknown", "episode-1"))

    send(board, "agent_1", "agent_2")
    nusrat = AgentSession("agent_3", "episode-1")
    assert board.get_conversation_history(nusrat) == ()


def test_consumption_cursor_must_be_within_episode_history(board):
    session = AgentSession("agent_2", "episode-1")
    with pytest.raises(ValueError, match="latest message sequence"):
        board.mark_consumed(session, 1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        board.get_messages_after(session, -1)


def test_unknown_configured_permission_conditions_fail_closed():
    registry = AgentRegistry()
    registry.register(AgentSpec(
        "agent_1", "Ubaid", AgentKind.MAIN, "prompt",
        CommunicationPermissions(conditional_rules=(
            ConditionalCommunicationRule("agent_4", "unregistered_condition"),
        )),
    ))
    registry.register(AgentSpec("agent_4", "Sahil", AgentKind.MAIN, "prompt"))
    result = send(MessageBoard(registry), "agent_1", "agent_4", conditions={"unregistered_condition": True})
    assert not result.accepted and "unknown permission condition" in result.reason
