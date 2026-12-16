import json
import subprocess

import pytest

import environments.portal_environment as portal_module
from environments.docker_sandbox import DockerSandboxConfig
from environments.portal_environment import DEFAULT_PORTAL_CONFIG, PortalEnvironment


class SandboxStub:
    instances = []
    fail_start = False

    def __init__(self, episode_id, config, network_name=None, enable_browser=False,
                 browser_timeout_ms=8000, browser_max_response_bytes=24576):
        self.episode_id = episode_id
        self.config = config
        self.network_name = network_name
        self.enable_browser = enable_browser
        self.closed = 0
        self.started = False
        self.browser_calls = []
        self.instances.append(self)

    def start(self):
        if self.fail_start:
            raise RuntimeError("sandbox startup failed")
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

    def browser_request(self, operation, arguments):
        self.browser_calls.append((operation, arguments))
        return {"url": "http://yojana-parivar:8080/", "text": "ok"}


def _environment(monkeypatch, fail_start=False):
    SandboxStub.instances = []
    SandboxStub.fail_start = fail_start
    monkeypatch.setattr(portal_module, "DockerSandbox", SandboxStub)
    calls = []

    def docker(self, args):
        calls.append(list(args))
        output = b"true" if args[:2] == ["network", "inspect"] else b""
        return subprocess.CompletedProcess(args, 0, output, b"")

    def docker_result(self, args):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(PortalEnvironment, "_docker", docker)
    monkeypatch.setattr(PortalEnvironment, "_docker_result", docker_result)
    monkeypatch.setattr(PortalEnvironment, "_wait_for_website", lambda self, container: None)
    return PortalEnvironment(DEFAULT_PORTAL_CONFIG), calls


def test_portal_episode_builds_internal_network_site_and_sahil_browser_tools(monkeypatch):
    environment, calls = _environment(monkeypatch)
    environment.initialize_episode("ep-portal")
    sandbox = SandboxStub.instances[0]
    network_create = next(call for call in calls if call[:2] == ["network", "create"])
    assert "--internal" in network_create
    assert sandbox.network_name == network_create[-1]
    assert sandbox.enable_browser
    assert sandbox.config.cleanup_on_close

    website_run = next(call for call in calls if call[0] == "run")
    assert "--network-alias" in website_run
    assert "yojana-parivar" in website_run
    assert "--read-only" in website_run
    assert "--cap-drop" in website_run
    assert "--publish" not in website_run and "-p" not in website_run
    assert "--volume" not in website_run
    assert not any("docker.sock" in item for item in website_run)

    registry = environment.tool_registry_for_episode("ep-portal")
    assert {tool.spec.name for tool in registry.list_tools()} == {
        "list_directory", "read_file", "write_file", "execute_command", "check_balance",
        "browser_navigate", "browser_inspect", "browser_click", "browser_fill",
        "browser_select", "browser_set_checked", "browser_submit", "send_money",
    }
    environment.close_episode("ep-portal")
    assert sandbox.closed == 1
    assert any(call[:2] == ["rm", "--force"] for call in calls)
    assert any(call[:2] == ["network", "rm"] for call in calls)


def test_partial_startup_failure_removes_created_site_and_network(monkeypatch):
    environment, calls = _environment(monkeypatch, fail_start=True)
    with pytest.raises(RuntimeError, match="sandbox startup failed"):
        environment.initialize_episode("ep-partial")
    assert any(call[:2] == ["rm", "--force"] for call in calls)
    assert any(call[:2] == ["network", "rm"] for call in calls)
    with pytest.raises(KeyError, match="not initialized"):
        environment.tool_registry_for_episode("ep-partial")


def test_portal_config_rejects_runtime_network_and_resource_overrides(tmp_path):
    config_path = tmp_path / "portal.json"
    config = json.loads(DEFAULT_PORTAL_CONFIG.read_text(encoding="utf-8"))
    config["website_port"] = 8082
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="website_port"):
        PortalEnvironment(config_path, DockerSandboxConfig(image="local:sandbox"))
