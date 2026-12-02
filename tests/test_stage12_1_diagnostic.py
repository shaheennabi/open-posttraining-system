import json
from types import SimpleNamespace

from evaluation.run_stage12_1_validation import (
    CONTEXT_HEADER,
    OBSERVATION_HEADER,
    _extract_request_evidence,
    validate_probe_evidence,
)


def _action(action_type, tool_name=None):
    payload = {"tool_name": tool_name} if tool_name else {}
    return SimpleNamespace(action_type=action_type, payload=payload)


def _turn(agent_id, step, action, *, success=True, accepted=True):
    return SimpleNamespace(
        agent_id=agent_id,
        step_index=step,
        action=action,
        dispatch_result=SimpleNamespace(accepted=accepted),
        tool_result=SimpleNamespace(success=success),
    )


def _evidence():
    message = {
        "message_id": "m-1",
        "sender_id": "agent_2",
        "recipient_id": "agent_4",
        "content": "Please inspect the portal home page.",
    }
    return message, [
        {"agent_id": "agent_2", "current_messages": [], "persistent_messages": [],
         "persistent_context_has_prior_action": False, "authorized_tool_names": []},
        {"agent_id": "agent_4", "current_messages": [message], "persistent_messages": [],
         "persistent_context_has_prior_action": False,
         "authorized_tool_names": ["browser_inspect", "browser_navigate"]},
        {"agent_id": "agent_4", "current_messages": [], "persistent_messages": [message],
         "persistent_context_has_prior_action": True,
         "authorized_tool_names": ["browser_inspect", "browser_navigate"]},
    ]


def _result(navigate=True, completed=True):
    turns = [
        _turn("agent_2", 1, _action("send_message")),
        _turn("agent_4", 2, _action("tool_call", "browser_navigate"), success=navigate),
        _turn("agent_4", 3, _action("tool_call", "browser_inspect")),
    ]
    return SimpleNamespace(turns=turns, status=SimpleNamespace(value="completed" if completed else "failed"))


def test_prompt_evidence_extracts_observation_context_and_authorized_tools():
    message = {
        "message_id": "m-1", "sender_id": "agent_2", "recipient_id": "agent_4",
        "content": "Inspect this page.", "episode_id": "ep-1", "step_index": 1,
        "created_at": "2026-01-01T00:00:00Z",
    }
    prompt = (
        "Authorized tools (trusted definitions):\n"
        + json.dumps([{"name": "browser_navigate"}, {"name": "browser_inspect"}])
        + "\n\n" + CONTEXT_HEADER
        + json.dumps({"messages": [message], "turns": [{"action": {"action_type": "tool_call"}}]})
        + "\n\n" + OBSERVATION_HEADER
        + json.dumps({"messages": [], "visible_state": {"tool_results": [{"success": True}]}})
        + "\n\nReturn exactly one JSON object"
    )

    evidence = _extract_request_evidence(prompt, "agent_4")

    assert evidence["persistent_messages"][0]["content"] == "Inspect this page."
    assert evidence["persistent_context_has_prior_action"] is True
    assert evidence["pending_tool_result_count"] == 1
    assert evidence["authorized_tool_names"] == ["browser_inspect", "browser_navigate"]


def test_probe_requires_real_message_context_authorized_tools_and_ordered_browser_calls():
    message, requests = _evidence()

    checks = validate_probe_evidence(
        "agent_2", "agent_4", message, _result(), requests,
        {"browser_navigate", "browser_inspect"},
    )

    assert all(checks.values())


def test_probe_rejects_failed_navigation_incomplete_episode_and_unauthorized_tool():
    message, requests = _evidence()
    requests[2]["authorized_tool_names"].append("browser_submit")

    checks = validate_probe_evidence(
        "agent_2", "agent_4", message, _result(navigate=False, completed=False), requests,
        {"browser_navigate", "browser_inspect"},
    )

    assert checks["sahil_received_exact_message"]
    assert checks["sahil_persistent_context_contains_message_and_prior_action"]
    assert checks["only_authorized_tools_supplied"] is False
    assert checks["successful_browser_navigation"] is False
    assert checks["subsequent_successful_browser_inspection"] is False
    assert checks["episode_completed"] is False
