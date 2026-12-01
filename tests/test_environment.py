from datetime import datetime, timezone

import pytest

from core.types import AgentKind, AgentSession, AgentSpec, Message
from environments.observation import ObservationBuilder
from environments.sandbox_environment import SandboxEnvironment
from tools.contracts import ToolResult


def make_agent(agent_id="agent_4", permissions=("list_directory", "read_file", "write_file", "execute_command")):
    name = "Sahil" if agent_id == "agent_4" else "Insha"
    return AgentSpec(agent_id, name, AgentKind.MAIN, "private prompt", tool_permissions=permissions)


def message(recipient_id, episode_id="ep-1"):
    return Message(
        "message-1", episode_id, "agent_2", recipient_id, "visible message", 2,
        datetime.now(timezone.utc),
    )


def test_observation_builder_keeps_identity_step_and_only_supplied_messages():
    agent = make_agent()
    session = AgentSession("agent_4", "ep-1")
    observation = ObservationBuilder().build(
        agent,
        session,
        3,
        unread_messages=(message("agent_4"),),
        visible_environment_state={"status": "ready"},
    )
    assert observation.agent_id == "agent_4"
    assert observation.episode_id == "ep-1"
    assert observation.step_index == 3
    assert [item.message_id for item in observation.messages] == ["message-1"]
    assert observation.visible_state["environment"] == {"status": "ready"}
    assert observation.visible_state["sandbox"] == {"workspace": "/workspace"}


def test_tool_results_and_sandbox_location_are_hidden_from_other_agents():
    builder = ObservationBuilder()
    result = ToolResult("read_file", True, {"content": "private computer output"})
    obs = builder.build(
        make_agent("agent_2", ()), AgentSession("agent_2", "ep-1"), 4,
        unread_messages=(message("agent_2"),),
        visible_environment_state={"status": "ready"},
        tool_results=(result,),
    )
    assert "sandbox" not in obs.visible_state
    assert "tool_results" not in obs.visible_state
    assert obs.visible_state["environment"] == {"status": "ready"}


def test_sahil_receives_only_tool_results_allowed_by_his_spec():
    builder = ObservationBuilder()
    results = (
        ToolResult("read_file", True, {"content": "visible"}),
        ToolResult("not_allowed", True, {"secret": "hidden"}),
    )
    obs = builder.build(
        make_agent(permissions=("read_file",)), AgentSession("agent_4", "ep-1"), 5,
        tool_results=results,
    )
    assert [item["tool_name"] for item in obs.visible_state["tool_results"]] == ["read_file"]


def test_observation_builder_rejects_identity_and_message_mismatches():
    builder = ObservationBuilder()
    with pytest.raises(ValueError, match="agent_id must match"):
        builder.build(make_agent(), AgentSession("agent_2", "ep-1"), 1)
    with pytest.raises(ValueError, match="addressed"):
        builder.build(
            make_agent(), AgentSession("agent_4", "ep-1"), 1,
            unread_messages=(message("agent_2"),),
        )


class FakeSandbox:
    def __init__(self, episode_id, config):
        self.episode_id = episode_id
        self.config = config
        self.closed = 0
        self.started = False

    def start(self):
        self.started = True
        return self

    def close(self):
        self.closed += 1

    def list_directory(self, path):
        return []

    def read_file(self, path):
        return ""

    def write_file(self, path, content):
        return {"path": path, "bytes_written": len(content)}

    def execute_command(self, command, working_directory=None):
        return {"exit_code": 0, "stdout": "", "stderr": ""}


def test_environment_manages_separate_episode_sandboxes_and_idempotent_cleanup(monkeypatch):
    import environments.sandbox_environment as environment_module
    from environments.docker_sandbox import DockerSandboxConfig

    instances = []

    def fake_factory(episode_id, config):
        sandbox = FakeSandbox(episode_id, config)
        instances.append(sandbox)
        return sandbox

    monkeypatch.setattr(environment_module, "DockerSandbox", fake_factory)
    environment = SandboxEnvironment(DockerSandboxConfig(image="local:test"))
    environment.initialize_episode("ep-1")
    environment.initialize_episode("ep-2")
    assert instances[0] is not instances[1]
    assert instances[0].episode_id != instances[1].episode_id
    registry = environment.tool_registry_for_episode("ep-1")
    assert {tool.spec.name for tool in registry.list_tools()} == {
        "list_directory", "read_file", "write_file", "execute_command"
    }
    assert all(tool._sandbox is instances[0] for tool in registry.list_tools())
    observation = environment.build_observation(make_agent(), AgentSession("agent_4", "ep-1"), 0)
    assert observation.visible_state["sandbox"]["workspace"] == "/workspace"

    environment.close_episode("ep-1")
    environment.close_episode("ep-1")
    assert instances[0].closed == 1
    environment.close_episode("ep-2")
    assert instances[1].closed == 1


def test_environment_rejects_duplicate_episode_and_unknown_access(monkeypatch):
    import environments.sandbox_environment as environment_module
    from environments.docker_sandbox import DockerSandboxConfig

    monkeypatch.setattr(
        environment_module, "DockerSandbox",
        lambda episode_id, config: FakeSandbox(episode_id, config),
    )
    environment = SandboxEnvironment(DockerSandboxConfig(image="local:test"))
    environment.initialize_episode("ep-1")
    with pytest.raises(ValueError, match="already initialized"):
        environment.initialize_episode("ep-1")
    with pytest.raises(KeyError, match="not initialized"):
        environment.tool_registry_for_episode("unknown")
    environment.close_episode("ep-1")
