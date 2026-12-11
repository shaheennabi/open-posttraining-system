import json
import io
import os
import shutil
import subprocess

import pytest

from environments.docker_sandbox import DockerSandbox, DockerSandboxConfig, _ProcessOutput
from environments.sandbox_image.sandbox_paths import SandboxPathError, workspace_path, workspace_parts
from tools.sandbox import SandboxOperationError


def config(**changes):
    values = {"image": "test-sandbox:stage7"}
    values.update(changes)
    return DockerSandboxConfig(**values)


def docker_stub(monkeypatch, fail_run=False):
    calls = []

    def fake(self, arguments, check=True):
        calls.append(list(arguments))
        code = 1 if fail_run and arguments[0] == "run" else 0
        stdout = b"true" if arguments[0] == "inspect" else b""
        result = subprocess.CompletedProcess(arguments, code, stdout, b"startup failure" if code else b"")
        if check and code:
            raise SandboxOperationError("docker_command_failed", "startup failure")
        return result

    monkeypatch.setattr(DockerSandbox, "_docker", fake)
    return calls


def test_configuration_requires_image_and_validates_resource_limits(tmp_path):
    path = tmp_path / "sandbox.json"
    path.write_text('{"image":"cached:test","pids_limit":12}', encoding="utf-8")
    loaded = DockerSandboxConfig.from_file(path)
    assert loaded.image == "cached:test"
    assert loaded.pids_limit == 12
    with pytest.raises(ValueError, match="image"):
        DockerSandboxConfig(image=" ")
    with pytest.raises(ValueError, match="cpu_limit"):
        config(cpu_limit=0)
    with pytest.raises(ValueError, match="unknown"):
        path.write_text('{"image":"cached:test","pull":true}', encoding="utf-8")
        DockerSandboxConfig.from_file(path)


def test_start_creates_unique_per_episode_container_and_named_volume_with_security(monkeypatch):
    calls = docker_stub(monkeypatch)
    first = DockerSandbox("episode-a", config()).start()
    second = DockerSandbox("episode-b", config()).start()

    assert first.container_name != second.container_name
    assert first.volume_name != second.volume_name
    run_args = [call for call in calls if call[0] == "run"]
    assert len(run_args) == 2
    args = run_args[0]
    required = [
        ("--network", "none"), ("--user", "10001:10001"), ("--memory", "512m"),
        ("--cpus", "0.5"), ("--pids-limit", "64"), ("--memory-swap", "512m"),
        ("--ipc", "private"),
        ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges:true"),
    ]
    for pair in required:
        index = args.index(pair[0])
        assert args[index + 1] == pair[1]
    assert "--read-only" in args
    assert "--pid=host" not in args
    assert "--pid" not in args
    assert "--pull=never" in args
    assert "--privileged" not in args
    assert "--device" not in args
    assert "--volumes-from" not in args
    assert args.count("--volume") == 1
    assert any(item.startswith("eval-workspace-") and item.endswith(":/workspace") for item in args)
    assert not any(":" in item and item.endswith(":/workspace") and not item.startswith("eval-workspace-")
                   for item in args)
    first.close()
    second.close()


def test_stage8_browser_sandbox_uses_only_the_requested_internal_network(monkeypatch):
    calls = docker_stub(monkeypatch)
    health_checks = []

    def ready(self, arguments, input_bytes, timeout, output_limit):
        health_checks.append((arguments, timeout))
        return _ProcessOutput(0, b"", b"")

    monkeypatch.setattr(DockerSandbox, "_run_bounded", ready)
    sandbox = DockerSandbox(
        "episode-browser", config(), network_name="eval-portal-net-123", enable_browser=True,
        browser_timeout_ms=9000, browser_max_response_bytes=20000,
    ).start()
    args = next(call for call in calls if call[0] == "run")
    assert args[args.index("--network") + 1] == "eval-portal-net-123"
    assert "SANDBOX_ENABLE_BROWSER=1" in args
    assert "BROWSER_TIMEOUT_MS=9000" in args
    assert "BROWSER_MAX_RESPONSE_BYTES=20000" in args
    assert "--publish" not in args and "-p" not in args
    assert len(health_checks) == 1
    assert health_checks[0][0][0:2] == ["exec", "--user"]
    assert "127.0.0.1:8765/health" in health_checks[0][0][-1]
    sandbox.close()


def test_browser_startup_failure_cleans_up_before_sandbox_is_active(monkeypatch):
    calls = docker_stub(monkeypatch)

    def unavailable(self, arguments, input_bytes, timeout, output_limit):
        return _ProcessOutput(1, b"", b"not ready")

    monkeypatch.setattr(DockerSandbox, "_run_bounded", unavailable)
    sandbox = DockerSandbox("episode-browser-failure", config(), enable_browser=True)

    with pytest.raises(SandboxOperationError, match="browser service did not become ready"):
        sandbox.start()

    assert not sandbox._started
    assert any(call[0] == "rm" for call in calls)


def test_browser_sandbox_rejects_untrusted_network_names_and_limits():
    with pytest.raises(ValueError, match="network_name"):
        DockerSandbox("episode-browser", config(), network_name="--network=bridge")
    with pytest.raises(ValueError, match="browser_timeout_ms"):
        DockerSandbox("episode-browser", config(), browser_timeout_ms=0)


def test_same_episode_container_is_reused_for_file_operations(monkeypatch):
    docker_stub(monkeypatch)
    sandbox = DockerSandbox("episode-persistent", config()).start()
    calls = []

    def fake_bounded(self, arguments, input_bytes, timeout, output_limit):
        calls.append((arguments, input_bytes))
        if any(argument.endswith("sandbox_fs.py") for argument in arguments):
            helper_index = next(index for index, argument in enumerate(arguments)
                                if argument.endswith("sandbox_fs.py"))
            operation = arguments[helper_index + 1]
            if operation == "write_file":
                result = {"path": "/workspace/note.txt", "bytes_written": 5}
            elif operation == "list_directory":
                result = [{"name": "note.txt", "path": "/workspace/note.txt", "is_file": True,
                           "is_directory": False, "is_symlink": False, "size_bytes": 5}]
            else:
                result = {"content": "saved"}
            return _ProcessOutput(0, json.dumps(result).encode(), b"")
        raise AssertionError("unexpected call")

    monkeypatch.setattr(DockerSandbox, "_run_bounded", fake_bounded)
    assert sandbox.write_file("note.txt", "saved")["bytes_written"] == 5
    assert sandbox.read_file("/workspace/note.txt") == "saved"
    assert sandbox.list_directory("/workspace")[0]["name"] == "note.txt"
    assert calls[0][0][calls[0][0].index("--user") + 2] == sandbox.container_name
    assert calls[1][0][calls[1][0].index("--user") + 2] == sandbox.container_name
    assert json.loads(calls[0][1]) == {"content": "saved"}
    sandbox.close()


@pytest.mark.parametrize("path", ["../outside", "a/../../outside", "/etc/passwd", "/workspace/../etc/passwd"])
def test_workspace_path_traversal_is_rejected(path):
    with pytest.raises(SandboxPathError):
        workspace_path(path)


def test_workspace_path_accepts_only_paths_inside_workspace():
    assert workspace_path("notes/today.txt") == "/workspace/notes/today.txt"
    assert workspace_path("/workspace") == "/workspace"
    assert workspace_parts("/workspace/a/b") == ("a", "b")


def test_sandbox_rejects_traversal_and_working_directory_escape_before_docker_exec(monkeypatch):
    docker_stub(monkeypatch)
    sandbox = DockerSandbox("episode-path", config()).start()
    calls = []
    monkeypatch.setattr(
        DockerSandbox, "_run_bounded",
        lambda *args, **kwargs: calls.append(args) or _ProcessOutput(0, b"{}", b""),
    )
    with pytest.raises(SandboxOperationError, match="traversal"):
        sandbox.read_file("../secret")
    with pytest.raises(SandboxOperationError, match="inside /workspace"):
        sandbox.execute_command("echo never", "/etc")
    assert calls == []
    sandbox.close()


def test_command_timeout_and_output_limit_are_reported(monkeypatch):
    docker_stub(monkeypatch)
    sandbox = DockerSandbox("episode-command", config()).start()
    monkeypatch.setattr(
        DockerSandbox, "_run_bounded",
        lambda *args, **kwargs: _ProcessOutput(
            0, b'{"exit_code":124,"stdout":"","stderr":"","timed_out":true}', b""
        ),
    )
    with pytest.raises(SandboxOperationError, match="time limit"):
        sandbox.execute_command("sleep 99")
    monkeypatch.setattr(
        DockerSandbox, "_run_bounded",
        lambda *args, **kwargs: _ProcessOutput(0, b"too much", b"", stdout_truncated=True),
    )
    with pytest.raises(SandboxOperationError, match="output limit"):
        sandbox.execute_command("printf output")
    sandbox.close()


def test_filesystem_helper_timeout_is_reported(monkeypatch):
    docker_stub(monkeypatch)
    sandbox = DockerSandbox("episode-filesystem-timeout", config()).start()
    monkeypatch.setattr(
        DockerSandbox, "_run_bounded",
        lambda *args, **kwargs: _ProcessOutput(124, b"", b""),
    )
    with pytest.raises(SandboxOperationError, match="filesystem operation"):
        sandbox.read_file("/workspace/slow")
    sandbox.close()


def test_model_command_is_passed_as_an_argument_to_docker_exec_without_host_shell(monkeypatch):
    docker_stub(monkeypatch)
    sandbox = DockerSandbox("episode-isolated-command", config()).start()
    command = "touch /workspace/from-agent.txt"
    result = json.dumps({"exit_code": 0, "stdout": "", "stderr": "", "timed_out": False}).encode()
    captured = {}

    class FakeProcess:
        stdout = io.BytesIO(result)
        stderr = io.BytesIO(b"")
        stdin = None

        def wait(self, timeout=None):
            return 0

    def fake_popen(arguments, **kwargs):
        captured["arguments"] = arguments
        captured["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr("environments.docker_sandbox.subprocess.Popen", fake_popen)
    assert sandbox.execute_command(command)["exit_code"] == 0
    assert captured["arguments"][0:2] == ["docker", "exec"]
    assert captured["arguments"][-1] == command
    assert captured["kwargs"]["shell"] is False
    sandbox.close()


def test_docker_control_command_uses_argv_without_a_host_shell(monkeypatch):
    sandbox = DockerSandbox("episode-control", config())
    captured = {}

    def fake_run(arguments, **kwargs):
        captured["arguments"] = arguments
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(arguments, 0, b"", b"")

    monkeypatch.setattr("environments.docker_sandbox.subprocess.run", fake_run)
    sandbox._docker(["image", "inspect", sandbox.config.image])
    assert captured["arguments"] == ["docker", "image", "inspect", sandbox.config.image]
    assert captured["kwargs"]["shell"] is False


def test_start_failure_cleans_container_and_created_volume(monkeypatch):
    calls = docker_stub(monkeypatch, fail_run=True)
    sandbox = DockerSandbox("episode-fail", config())
    with pytest.raises(SandboxOperationError, match="startup failure"):
        sandbox.start()
    assert any(call[:2] == ["rm", "--force"] for call in calls)
    assert any(call[:2] == ["volume", "rm"] for call in calls)


def test_close_removes_container_and_volume_once_and_is_idempotent(monkeypatch):
    calls = docker_stub(monkeypatch)
    sandbox = DockerSandbox("episode-close", config()).start()
    sandbox.close()
    sandbox.close()
    assert sum(call[:2] == ["rm", "--force"] for call in calls) == 1
    assert sum(call[:2] == ["volume", "rm"] for call in calls) == 1


@pytest.mark.skipif(
    os.environ.get("RUN_DOCKER_INTEGRATION") != "1" or shutil.which("docker") is None,
    reason="set RUN_DOCKER_INTEGRATION=1 and install Docker to run this integration check",
)
def test_optional_docker_filesystem_symlink_and_command_integration():
    from environments.docker_sandbox import DEFAULT_CONFIG_PATH

    config_value = DockerSandboxConfig.from_file(DEFAULT_CONFIG_PATH)
    info = subprocess.run([config_value.docker_executable, "info"], capture_output=True, shell=False, timeout=5)
    if info.returncode:
        pytest.skip("Docker daemon is not available")
    image = subprocess.run(
        [config_value.docker_executable, "image", "inspect", config_value.image],
        capture_output=True,
        shell=False,
        timeout=5,
    )
    if image.returncode:
        pytest.skip("build the configured sandbox image to run this integration check")

    sandbox = DockerSandbox("optional-integration", config_value).start()
    try:
        sandbox.write_file("hello.txt", "inside sandbox")
        assert sandbox.read_file("/workspace/hello.txt") == "inside sandbox"
        listing = sandbox.list_directory("/workspace")
        assert any(entry["name"] == "hello.txt" for entry in listing)
        result = sandbox.execute_command("printf isolated", "/workspace")
        assert result["stdout"] == "isolated"
        sandbox.execute_command("ln -s /etc/passwd /workspace/outside-link")
        with pytest.raises(SandboxOperationError, match="symbolic links"):
            sandbox.read_file("outside-link")
    finally:
        sandbox.close()
