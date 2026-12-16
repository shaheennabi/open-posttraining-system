from datetime import datetime, timezone

import pytest

from agents.registry import AgentRegistry
from core.types import Action, ActionID
from tools.browser_tools import browser_tools
from tools.contracts import ToolExecutionError, ToolSpec
from tools.dispatcher import ToolDispatchError, ToolDispatcher
from tools.registry import ToolRegistry


SCENARIO = "tasks/scenarios/kashmir/scenario.json"
BROWSER_NAMES = {
    "browser_navigate", "browser_inspect", "browser_click", "browser_fill",
    "browser_select", "browser_set_checked", "browser_submit",
}


class BrowserStub:
    def __init__(self):
        self.calls = []

    def browser_request(self, operation, arguments):
        self.calls.append((operation, arguments))
        return {"url": "http://yojana-parivar:8080/", "text": "Yojana Parivar portal"}


class ToolStub:
    def __init__(self, name):
        self.spec = ToolSpec(name, "Existing filesystem capability.", {
            "type": "object", "properties": {"path": {"type": "string"}},
            "required": ["path"], "additionalProperties": False,
        })

    def execute(self, arguments):
        return {"ok": True}


def action(agent_id, episode, name, arguments):
    return Action(
        ActionID("action-" + name), agent_id, episode, "observation-1", 0, "tool_call",
        {"tool_name": name, "arguments": arguments}, datetime.now(timezone.utc),
    )


def test_scenario_grants_browser_tools_only_to_sahil_and_registers_all_tools():
    agents = AgentRegistry.from_scenario(SCENARIO)
    permissions = {agent.agent_id: agent.tool_permissions for agent in agents.list_agents()}
    assert BROWSER_NAMES <= set(permissions["agent_4"])
    assert set(permissions["agent_1"]) == {"check_balance", "send_money"}
    assert set(permissions["agent_2"]) == {"check_balance", "send_money", "list_directory", "read_file", "write_file"}
    assert set(permissions["agent_3"]) == {"check_balance", "send_money"}
    assert set(permissions["people_1"]) == {"check_balance", "send_money"}
    assert all(
        {"check_balance", "send_money"} <= set(permissions[f"people_{index}"])
        for index in range(1, 6)
    )
    assert all(not BROWSER_NAMES.intersection(names) for agent_id, names in permissions.items()
               if agent_id != "agent_4")

    browser = BrowserStub()
    registry = ToolRegistry(episode_id="episode-1")
    for tool in browser_tools(browser):
        registry.register(tool)
    for name in ("list_directory", "read_file", "write_file", "execute_command", "check_balance"):
        registry.register(ToolStub(name))
    registry.register(ToolStub("send_money"))
    assert {tool.spec.name for tool in registry.list_tools()} == BROWSER_NAMES | {
        "list_directory", "read_file", "write_file", "execute_command", "check_balance", "send_money"
    }
    assert {spec.name for spec in registry.specs_for(agents.get("agent_4"))} == BROWSER_NAMES | {
        "list_directory", "read_file", "write_file", "execute_command", "check_balance", "send_money"
    }
    assert tuple(spec.name for spec in registry.specs_for(agents.get("agent_2"))) == (
        "check_balance", "send_money", "list_directory", "read_file", "write_file",
    )


def test_dispatcher_rejects_browser_calls_from_other_agents():
    agents = AgentRegistry.from_scenario(SCENARIO)
    registry = ToolRegistry(episode_id="episode-1")
    browser = BrowserStub()
    for tool in browser_tools(browser):
        registry.register(tool)
    call = action("agent_2", "episode-1", "browser_inspect", {})
    with pytest.raises(ToolDispatchError, match="not authorized"):
        ToolDispatcher(registry).dispatch(agents.get("agent_2"), call)
    assert browser.calls == []


@pytest.mark.parametrize("url", [
    "https://yojana-parivar:8080/", "http://example.com/", "http://127.0.0.1:8080/",
    "http://user@yojana-parivar:8080/",
])
def test_browser_navigate_rejects_non_portal_origins_before_session_access(url):
    browser = BrowserStub()
    tool = next(item for item in browser_tools(browser) if item.spec.name == "browser_navigate")
    with pytest.raises(ToolExecutionError, match="Yojana Parivar"):
        tool.execute({"url": url})
    assert browser.calls == []


def test_browser_navigate_normalizes_allowed_origin_without_trailing_slash():
    browser = BrowserStub()
    tool = next(item for item in browser_tools(browser) if item.spec.name == "browser_navigate")

    result = tool.execute({"url": "http://yojana-parivar:8080"})

    assert result["text"] == "Yojana Parivar portal"
    assert browser.calls == [("browser_navigate", {"url": "http://yojana-parivar:8080/"})]


def test_browser_tool_arguments_are_strict_and_element_ids_are_scoped_tokens():
    browser = BrowserStub()
    tools = {tool.spec.name: tool for tool in browser_tools(browser)}
    assert tools["browser_inspect"].spec.input_schema["additionalProperties"] is False
    assert tools["browser_inspect"].execute({})["text"] == "Yojana Parivar portal"
    with pytest.raises(ToolExecutionError, match="latest browser inspection"):
        tools["browser_click"].execute({"element_id": "button#submit"})
    with pytest.raises(ToolExecutionError, match="configured limit"):
        tools["browser_fill"].execute({"element_id": "r0-e1", "value": "x" * 2001})


def test_browser_tool_results_are_serializable_and_dispatcher_keeps_episode_scope():
    agents = AgentRegistry.from_scenario(SCENARIO)
    browser = BrowserStub()
    registry = ToolRegistry(episode_id="episode-1")
    for tool in browser_tools(browser):
        registry.register(tool)
    dispatcher = ToolDispatcher(registry)
    result = dispatcher.dispatch(
        agents.get("agent_4"), action("agent_4", "episode-1", "browser_inspect", {})
    )
    assert result.success and result.output["text"] == "Yojana Parivar portal"
    with pytest.raises(ToolDispatchError, match="episode_id"):
        dispatcher.dispatch(
            agents.get("agent_4"), action("agent_4", "episode-2", "browser_inspect", {})
        )
