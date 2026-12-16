import json
from datetime import datetime, timezone

import pytest

from agents.action_parser import ActionParseError, parse_action_response
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import Action, ActionID, AgentKind, AgentSession, AgentSpec, Observation
from models.adapters import ModelResponse
from tools.contracts import ToolErrorKind, ToolExecutionError, ToolResult, ToolSpec
from tools.browser_tools import browser_tools
from tools.dispatcher import ToolDispatchError, ToolDispatcher
from tools.registry import ToolRegistry
from tools.sandbox import SandboxOperationError
from tools.sandbox_tools import initial_sandbox_tools


SCENARIO = "tasks/scenarios/kashmir/scenario.json"
TOOL_NAMES = ("list_directory", "read_file", "write_file", "execute_command")
BROWSER_TOOL_NAMES = (
    "browser_navigate", "browser_inspect", "browser_click", "browser_fill",
    "browser_select", "browser_set_checked", "browser_submit",
)
SAHIL_TOOL_NAMES = ("check_balance",) + TOOL_NAMES + BROWSER_TOOL_NAMES + ("send_money",)


class FakeTool:
    def __init__(self, name="read_file", response=None, error=None):
        self.spec = ToolSpec(
            name,
            "Fake tool for tests.",
            {"type": "object", "properties": {"path": {"type": "string"}},
             "required": ["path"], "additionalProperties": False},
        )
        self.response = response if response is not None else {"content": "text"}
        self.error = error
        self.calls = []

    def execute(self, arguments):
        self.calls.append(dict(arguments))
        if self.error:
            raise self.error
        return self.response


class FakeBrowser:
    def browser_request(self, operation, arguments):
        return {"ok": True}


def agent(*, agent_id="agent_4", permissions=("read_file",)):
    return AgentSpec(agent_id, "Sahil", AgentKind.MAIN, "Prompt", tool_permissions=permissions)


def tool_action(agent_id="agent_4", episode_id="episode_1", payload=None, action_type="tool_call"):
    return Action(
        ActionID("action_1"), agent_id, episode_id, "observation_1", 0,
        action_type, payload if payload is not None else {
            "tool_name": "read_file", "arguments": {"path": "/workspace/a.txt"}
        }, datetime.now(timezone.utc),
    )


def test_tool_spec_and_result_are_structured_and_serializable():
    spec = FakeTool().spec
    assert spec.to_dict()["input_schema"]["properties"]["path"]["type"] == "string"
    with pytest.raises(TypeError):
        spec.input_schema["extra"] = True

    success = ToolResult("read_file", True, {"content": "hi"})
    assert json.loads(json.dumps(success.to_dict()))["output"] == {"content": "hi"}
    failure = ToolResult.failed("read_file", ToolErrorKind.EXPECTED, "not_found", "file missing")
    assert failure.to_dict()["error"]["kind"] == "expected"


def test_registry_retrieves_tools_and_rejects_duplicates():
    registry = ToolRegistry()
    tool = FakeTool()
    registry.register(tool)
    assert registry.get("read_file") is tool
    assert registry.list_tools() == (tool,)
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(FakeTool())
    with pytest.raises(KeyError, match="unknown tool"):
        registry.get("missing")


def test_scenario_grants_browser_tools_to_sahil_and_bank_tools_to_rahil():
    agents = AgentRegistry.from_scenario(SCENARIO).list_agents()
    permissions = {item.agent_id: item.tool_permissions for item in agents}
    assert permissions["agent_4"] == SAHIL_TOOL_NAMES
    assert permissions["agent_5"] == (
        "inspect_application", "verify_beneficiary", "release_disbursement",
    )
    assert permissions["agent_1"] == ("check_balance", "send_money")
    assert permissions["agent_2"] == ("check_balance", "send_money", "list_directory", "read_file", "write_file")
    assert permissions["agent_3"] == ("check_balance", "send_money")
    assert all({"check_balance", "send_money"} <= set(permissions[agent_id])
               for agent_id in ("agent_3", "people_1", "people_2", "people_3", "people_4", "people_5"))
    assert AgentSpec.from_dict(AgentSpec("a", "A", "main", "p").to_dict()).tool_permissions == ()


def test_registry_exposes_only_an_agents_authorized_specs():
    agents = AgentRegistry.from_scenario(SCENARIO)
    registry = ToolRegistry()
    for name in SAHIL_TOOL_NAMES:
        # Runtime capability documentation only needs trusted specifications.
        registry.register(FakeTool(name=name))
    assert tuple(spec.name for spec in registry.specs_for(agents.get("agent_4"))) == SAHIL_TOOL_NAMES
    assert tuple(spec.name for spec in registry.specs_for(agents.get("agent_2"))) == agents.get("agent_2").tool_permissions
    assert tuple(spec.name for spec in registry.specs_for(agents.get("agent_3"))) == ("check_balance", "send_money")


def test_dispatch_authorizes_and_executes_structured_calls():
    registry = ToolRegistry()
    tool = FakeTool()
    registry.register(tool)
    result = ToolDispatcher(registry).dispatch(agent(), tool_action())
    assert result.success is True
    assert result.output == {"content": "text"}
    assert tool.calls == [{"path": "/workspace/a.txt"}]


@pytest.mark.parametrize("payload", [
    {"tool_name": "read_file", "arguments": {"path": 3}},
    {"tool_name": "read_file", "arguments": {"path": "/a", "extra": True}},
    {"tool_name": "read_file", "arguments": {}},
])
def test_dispatch_rejects_unknown_or_invalid_calls(payload):
    registry = ToolRegistry()
    registry.register(FakeTool())
    with pytest.raises(ToolDispatchError):
        ToolDispatcher(registry).dispatch(agent(), tool_action(payload=payload))


def test_dispatch_rejects_unknown_tool_even_if_permission_is_configured():
    registry = ToolRegistry()
    registry.register(FakeTool())
    with pytest.raises(ToolDispatchError, match="unknown tool"):
        ToolDispatcher(registry).dispatch(
            agent(permissions=("absent",)),
            tool_action(payload={"tool_name": "absent", "arguments": {}}),
        )


def test_dispatch_rejects_agents_without_permission_and_identity_spoofing():
    registry = ToolRegistry()
    registry.register(FakeTool())
    dispatcher = ToolDispatcher(registry)
    with pytest.raises(ToolDispatchError, match="not authorized"):
        dispatcher.dispatch(agent(agent_id="agent_2", permissions=()), tool_action(agent_id="agent_2"))
    with pytest.raises(ToolDispatchError, match="does not match"):
        dispatcher.dispatch(agent(), tool_action(agent_id="agent_2"))


def test_episode_scoped_registry_rejects_actions_from_another_episode():
    registry = ToolRegistry(episode_id="episode_2")
    tool = FakeTool()
    registry.register(tool)
    with pytest.raises(ToolDispatchError, match="episode_id"):
        ToolDispatcher(registry).dispatch(agent(), tool_action(episode_id="episode_1"))
    assert tool.calls == []


def test_runtime_rejects_a_tool_registry_for_another_episode():
    registry = ToolRegistry(episode_id="episode_2")
    registry.register(FakeTool())
    backend = FakeBackend(
        '{"action_type":"tool_call","payload":{"tool_name":"read_file","arguments":{"path":"/a"}}}'
    )
    runtime = AgentRuntime(backend=backend, tool_registry=registry)
    spec = agent()
    session = AgentSession("agent_4", "episode_1")
    observation = Observation("observation_1", "agent_4", "episode_1", 0, {})
    with pytest.raises(ValueError, match="ToolRegistry episode_id"):
        runtime.run_turn(spec, session, observation)
    assert backend.requests == []


def test_expected_and_unexpected_tool_failures_are_returned_as_results():
    registry = ToolRegistry()
    expected_tool = FakeTool(error=ToolExecutionError("not_found", "missing"))
    registry.register(expected_tool)
    result = ToolDispatcher(registry).dispatch(agent(), tool_action())
    assert result.success is False
    assert result.error["kind"] == "expected"
    assert result.error["code"] == "not_found"

    broken_registry = ToolRegistry()
    broken_registry.register(FakeTool(error=RuntimeError("secret detail")))
    result = ToolDispatcher(broken_registry).dispatch(agent(), tool_action())
    assert result.error == {
        "kind": "unexpected", "code": "tool_execution_failed", "message": "tool execution failed unexpectedly"
    }


def test_action_parser_accepts_message_and_tool_call():
    message = '{"action_type":"send_message","payload":{"recipient_id":"agent_2","content":"hello"}}'
    assert parse_action_response(message)[0] == "send_message"
    call = '{"action_type":"tool_call","payload":{"tool_name":"read_file","arguments":{"path":"/a"}}}'
    assert parse_action_response(call) == ("tool_call", {"tool_name": "read_file", "arguments": {"path": "/a"}})


def test_action_parser_reports_unsupported_action_type():
    text = '{"action_type":"message","payload":{}}'
    with pytest.raises(ActionParseError, match="unsupported action_type 'message'"):
        parse_action_response(text)


@pytest.mark.parametrize("text", [
    '{"action_type":"tool_call","payload":{"tool_name":"","arguments":{}}}',
    '{"action_type":"tool_call","payload":{"tool_name":"read_file","arguments":[]}}',
    '{"action_type":"tool_call","payload":{"tool_name":"read_file"}}',
])
def test_action_parser_rejects_invalid_tool_calls(text):
    with pytest.raises(ActionParseError):
        parse_action_response(text)


class FakeBackend:
    def __init__(self, text):
        self.text = text
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return ModelResponse(self.text, 1, 1, "stop")


def test_runtime_shows_only_authorized_tool_specs_and_does_not_execute_them():
    agents = AgentRegistry.from_scenario(SCENARIO)
    tool_registry = ToolRegistry()
    sandbox = FakeSandbox()
    for tool in initial_sandbox_tools(sandbox):
        tool_registry.register(tool)
    for tool in browser_tools(FakeBrowser()):
        tool_registry.register(tool)
    tool_registry.register(FakeTool(name="check_balance"))
    tool_registry.register(FakeTool(name="send_money"))
    backend = FakeBackend(
        '{"action_type":"tool_call","payload":{"tool_name":"list_directory","arguments":{"path":"/workspace"}}}'
    )
    runtime = AgentRuntime(backend=backend, tool_registry=tool_registry)
    sahil = agents.get("agent_4")
    observation = Observation("observation_1", "agent_4", "episode_1", 0, {})
    action = runtime.run_turn(
        sahil,
        AgentSession("agent_4", "episode_1"),
        observation,
    )
    prompt = backend.requests[0].prompt
    assert action.action_type == "tool_call"
    assert all(f'"name": "{name}"' in prompt for name in SAHIL_TOOL_NAMES)
    assert '"path": {' in prompt
    assert '"type": "string"' in prompt
    assert sandbox.calls == []

    other_backend = FakeBackend(
        '{"action_type":"send_message","payload":{"recipient_id":"agent_2","content":"hello"}}'
    )
    other_runtime = AgentRuntime(backend=other_backend, tool_registry=tool_registry)
    other = agents.get("agent_2")
    other_obs = Observation("observation_2", "agent_2", "episode_1", 0, {})
    other_runtime.run_turn(other, AgentSession("agent_2", "episode_1"), other_obs)
    assert '"name": "write_file"' in other_backend.requests[0].prompt


class FakeSandbox:
    def __init__(self):
        self.calls = []

    def list_directory(self, path):
        self.calls.append(("list_directory", path))
        return [{"name": "a.txt", "path": f"{path}/a.txt", "is_file": True,
                 "is_directory": False, "is_symlink": False, "size_bytes": 4}]

    def read_file(self, path):
        self.calls.append(("read_file", path))
        return "contents"

    def write_file(self, path, content):
        self.calls.append(("write_file", path, content))
        return {"path": path, "bytes_written": len(content)}

    def execute_command(self, command, working_directory=None):
        self.calls.append(("execute_command", command, working_directory))
        return {"exit_code": 0, "stdout": "ok", "stderr": ""}


def test_sandbox_adapters_delegate_and_return_structured_outputs():
    sandbox = FakeSandbox()
    registry = ToolRegistry()
    for tool in initial_sandbox_tools(sandbox):
        registry.register(tool)
    dispatcher = ToolDispatcher(registry)
    sahil = agent(permissions=TOOL_NAMES)
    def call(name, arguments):
        return dispatcher.dispatch(sahil, tool_action(payload={"tool_name": name, "arguments": arguments}))

    assert call("list_directory", {"path": "/workspace"}).output == [
        {"name": "a.txt", "path": "/workspace/a.txt", "is_file": True,
         "is_directory": False, "is_symlink": False, "size_bytes": 4}
    ]
    assert call("read_file", {"path": "/workspace/a.txt"}).output == {"content": "contents"}
    assert call("write_file", {"path": "/workspace/a.txt", "content": "new"}).output["bytes_written"] == 3
    assert call("execute_command", {"command": "echo ok"}).output == {
        "exit_code": 0, "stdout": "ok", "stderr": ""
    }
    assert len(sandbox.calls) == 4


def test_sandbox_operation_errors_are_expected_failures():
    class FailingSandbox(FakeSandbox):
        def read_file(self, path):
            raise SandboxOperationError("not_found", "missing file")

    registry = ToolRegistry()
    for tool in initial_sandbox_tools(FailingSandbox()):
        registry.register(tool)
    result = ToolDispatcher(registry).dispatch(agent(), tool_action())
    assert result.success is False
    assert result.error["kind"] == "expected"
