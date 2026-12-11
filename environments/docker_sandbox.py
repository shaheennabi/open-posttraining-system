"""Persistent per-episode Docker sandbox implementing the tool Sandbox protocol."""

from __future__ import annotations

import json
import hashlib
import math
import re
import subprocess
import threading
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
from uuid import uuid4

from environments.sandbox_image.sandbox_paths import SandboxPathError, workspace_path
from tools.sandbox import SandboxOperationError


_SIZE_PATTERN = re.compile(r"^[1-9][0-9]*(?:k|m|g|ki|mi|gi)?$", re.IGNORECASE)
_IMAGE_PATTERN = re.compile(r"^[^\s-][^\s]*$")
_NETWORK_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,62}$")
_SANDBOX_USER = "10001:10001"
_CONTAINER_TOOLS = "/opt/sandbox"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "sandbox.json"


@dataclass(frozen=True)
class DockerSandboxConfig:
    image: str
    memory_limit: str = "512m"
    cpu_limit: float = 0.5
    pids_limit: int = 64
    tmpfs_size: str = "64m"
    execution_timeout_seconds: float = 10.0
    filesystem_timeout_seconds: float = 10.0
    command_kill_grace_seconds: float = 1.0
    max_output_bytes: int = 65536
    max_file_bytes: int = 1048576
    docker_command_timeout_seconds: float = 30.0
    cleanup_on_close: bool = True
    docker_executable: str = "docker"

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not _IMAGE_PATTERN.fullmatch(self.image):
            raise ValueError("image must be an explicitly configured Docker image name")
        for name in ("memory_limit", "tmpfs_size"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SIZE_PATTERN.fullmatch(value):
                raise ValueError(f"{name} must be a positive Docker size such as '512m'")
        if (isinstance(self.cpu_limit, bool) or not isinstance(self.cpu_limit, (int, float))
                or not math.isfinite(self.cpu_limit) or self.cpu_limit <= 0):
            raise ValueError("cpu_limit must be a positive number")
        if isinstance(self.pids_limit, bool) or not isinstance(self.pids_limit, int) or self.pids_limit < 1:
            raise ValueError("pids_limit must be a positive integer")
        for name in (
            "execution_timeout_seconds", "filesystem_timeout_seconds",
            "command_kill_grace_seconds", "docker_command_timeout_seconds"
        ):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive")
        for name in ("max_output_bytes", "max_file_bytes"):
            value = getattr(self, name)
            minimum = 32 if name == "max_output_bytes" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if not isinstance(self.cleanup_on_close, bool):
            raise ValueError("cleanup_on_close must be a boolean")
        if not isinstance(self.docker_executable, str) or not self.docker_executable.strip():
            raise ValueError("docker_executable must be a non-empty executable name")

    @classmethod
    def from_file(cls, path: str | Path) -> DockerSandboxConfig:
        config_path = Path(path)
        try:
            with config_path.open("r", encoding="utf-8") as file:
                value = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not load sandbox configuration {config_path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError("sandbox configuration must be a JSON object")
        allowed = {field.name for field in fields(cls)}
        extra = value.keys() - allowed
        if extra:
            raise ValueError(f"unknown sandbox configuration fields: {', '.join(sorted(extra))}")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError(f"invalid sandbox configuration: {exc}") from exc


@dataclass(frozen=True)
class _ProcessOutput:
    returncode: int
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class DockerSandbox:
    """One isolated, persistent container and named workspace volume per episode."""

    def __init__(
        self,
        episode_id: str,
        config: DockerSandboxConfig,
        network_name: str | None = None,
        enable_browser: bool = False,
        browser_timeout_ms: int = 8000,
        browser_max_response_bytes: int = 24576,
    ) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip() or episode_id != episode_id.strip():
            raise ValueError("episode_id must be a non-empty identifier without surrounding whitespace")
        if not isinstance(config, DockerSandboxConfig):
            raise TypeError("config must be a DockerSandboxConfig")
        if network_name is not None and (
            not isinstance(network_name, str) or not _NETWORK_PATTERN.fullmatch(network_name)
        ):
            raise ValueError("network_name must be a valid Docker network name")
        if not isinstance(enable_browser, bool):
            raise ValueError("enable_browser must be a boolean")
        if isinstance(browser_timeout_ms, bool) or not isinstance(browser_timeout_ms, int) or not 100 <= browser_timeout_ms <= 60000:
            raise ValueError("browser_timeout_ms must be between 100 and 60000")
        if isinstance(browser_max_response_bytes, bool) or not isinstance(browser_max_response_bytes, int) or not 1024 <= browser_max_response_bytes <= 65536:
            raise ValueError("browser_max_response_bytes must be between 1024 and 65536")
        self.episode_id = episode_id
        self.config = config
        self.network_name = network_name
        self.browser_enabled = enable_browser
        self.browser_timeout_ms = browser_timeout_ms
        self.browser_max_response_bytes = browser_max_response_bytes
        unique = uuid4().hex
        self._container_name = f"eval-sandbox-{unique}"
        self._volume_name = f"eval-workspace-{unique}"
        self._started = False
        self._closed = False
        self._container_may_exist = False
        self._volume_created = False
        self._lock = threading.RLock()

    @property
    def container_name(self) -> str:
        return self._container_name

    @property
    def volume_name(self) -> str:
        return self._volume_name

    def start(self) -> DockerSandbox:
        with self._lock:
            if self._started or self._closed:
                raise RuntimeError("sandbox has already been started or closed")
            try:
                image = self._docker(["image", "inspect", "--format", "{{.Id}}", self.config.image], check=False)
                if image.returncode != 0:
                    detail = image.stderr.lower()
                    if b"cannot connect" in detail or b"daemon is not running" in detail:
                        raise SandboxOperationError("docker_unavailable", "Docker daemon is unavailable")
                    raise SandboxOperationError(
                        "image_not_available",
                        f"sandbox image {self.config.image!r} is not available locally; build it before starting episodes",
                    )
                episode_label = f"evaluation.episode={self._episode_label()}"
                self._volume_created = True
                self._docker(["volume", "create", "--label", episode_label, self._volume_name])
                # Docker populates an empty named volume from the image's /workspace on first mount.
                run_args = self._container_args(episode_label)
                self._container_may_exist = True
                self._docker(run_args)
                state = self._docker(["inspect", "--format", "{{.State.Running}}", self._container_name])
                if state.stdout.strip().lower() != b"true":
                    raise SandboxOperationError("container_start_failed", "sandbox container did not remain running")
                if self.browser_enabled:
                    self._wait_for_browser_service()
                self._started = True
                return self
            except Exception as exc:
                try:
                    self._remove_resources(force=True)
                except Exception as cleanup_error:
                    raise SandboxOperationError(
                        "startup_cleanup_failed",
                        f"sandbox startup failed and cleanup also failed: {cleanup_error}",
                    ) from exc
                raise

    def _wait_for_browser_service(self) -> None:
        """Wait until the browser service inside the container accepts requests."""
        health_check = (
            "import time, urllib.request; deadline=time.monotonic()+18; "
            "exec('while True:\\n try:\\n  response=urllib.request.urlopen(\\\"http://127.0.0.1:8765/health\\\", timeout=0.25)\\n  response.close()\\n  break\\n except Exception:\\n  if time.monotonic() >= deadline: raise SystemExit(1)\\n  time.sleep(0.1)')"
        )
        output = self._run_bounded(
            ["exec", "--user", _SANDBOX_USER, self._container_name,
             "/usr/local/bin/python3", "-B", "-c", health_check],
            input_bytes=None,
            timeout=max(self.config.docker_command_timeout_seconds, 22.0),
            output_limit=4096,
        )
        if output.returncode != 0:
            raise SandboxOperationError(
                "browser_start_failed", "sandbox browser service did not become ready"
            )

    def _container_args(self, episode_label: str) -> list[str]:
        run_args = [
            "run", "--detach", "--pull=never", "--name", self._container_name,
            "--label", episode_label,
            "--network", self.network_name or "none",
            "--user", _SANDBOX_USER,
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--pids-limit", str(self.config.pids_limit),
            "--memory", self.config.memory_limit,
            "--memory-swap", self.config.memory_limit,
            "--cpus", str(self.config.cpu_limit),
            "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={self.config.tmpfs_size}",
            "--ipc", "private",
            "--volume", f"{self._volume_name}:/workspace",
        ]
        if self.browser_enabled:
            run_args.extend([
                "--env", "SANDBOX_ENABLE_BROWSER=1",
                "--env", f"BROWSER_TIMEOUT_MS={self.browser_timeout_ms}",
                "--env", f"BROWSER_MAX_RESPONSE_BYTES={self.browser_max_response_bytes}",
            ])
        run_args.extend([
            self.config.image,
            "/usr/local/bin/python3", "-B", f"{_CONTAINER_TOOLS}/sandbox_init.py",
        ])
        return run_args

    def browser_request(self, operation: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Send one bounded request to this episode's loopback-only browser service."""
        if not self.browser_enabled:
            raise SandboxOperationError("browser_unavailable", "browser support is not enabled for this sandbox")
        if not isinstance(operation, str) or not operation.startswith("browser_"):
            raise SandboxOperationError("invalid_browser_operation", "unsupported browser operation")
        self._ensure_active()
        payload = json.dumps(
            {"operation": operation, "arguments": arguments}, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        if len(payload) > 16384:
            raise SandboxOperationError("browser_request_too_large", "browser request exceeds its size limit")
        output = self._run_bounded(
            ["exec", "-i", "--user", _SANDBOX_USER, self._container_name,
             "/usr/local/bin/python3", "-B", "/opt/browser/browser_client.py"],
            input_bytes=payload,
            timeout=self.config.docker_command_timeout_seconds + self.browser_timeout_ms / 1000 + 5,
            output_limit=32768,
        )
        if output.returncode != 0:
            self._raise_container_error(self._parse_json_output(output, "browser request"), output)
        response = self._parse_json_output(output, "browser request")
        if not isinstance(response, dict) or response.get("ok") is not True or not isinstance(response.get("result"), dict):
            error = response.get("error") if isinstance(response, dict) else None
            if isinstance(error, dict) and isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
                raise SandboxOperationError(error["code"], error["message"])
            raise SandboxOperationError("invalid_browser_response", "browser returned an invalid response")
        return response["result"]

    def _episode_label(self) -> str:
        return hashlib.sha256(self.episode_id.encode("utf-8")).hexdigest()[:16]

    def list_directory(self, path: str) -> list[dict[str, Any]]:
        result = self._filesystem_call("list_directory", path)
        if not isinstance(result, list):
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned an invalid directory listing")
        return result

    def read_file(self, path: str) -> str:
        result = self._filesystem_call("read_file", path)
        if not isinstance(result, dict) or not isinstance(result.get("content"), str):
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned invalid file content")
        return result["content"]

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        if not isinstance(content, str):
            raise SandboxOperationError("invalid_content", "file content must be text")
        try:
            encoded_content = content.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise SandboxOperationError("encoding_error", "file content is not valid UTF-8") from exc
        if len(encoded_content) > self.config.max_file_bytes:
            raise SandboxOperationError("file_too_large", "file exceeds the configured size limit")
        result = self._filesystem_call("write_file", path, {"content": content})
        if not isinstance(result, dict) or not isinstance(result.get("path"), str):
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned an invalid write result")
        if (isinstance(result.get("bytes_written"), bool)
                or not isinstance(result.get("bytes_written"), int)
                or result["bytes_written"] < 0):
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned an invalid write result")
        return result

    def execute_command(self, command: str, working_directory: str | None = None) -> dict[str, Any]:
        if not isinstance(command, str) or not command.strip():
            raise SandboxOperationError("invalid_command", "command must be a non-empty string")
        try:
            cwd = workspace_path(working_directory or "/workspace")
        except SandboxPathError as exc:
            raise SandboxOperationError(exc.code, exc.message) from exc
        self._ensure_active()
        args = [
            "exec", "--user", _SANDBOX_USER, self._container_name,
            "/usr/local/bin/python3", "-B", f"{_CONTAINER_TOOLS}/sandbox_runner.py", cwd,
            str(self.config.execution_timeout_seconds),
            str(self.config.command_kill_grace_seconds),
            str(self.config.max_output_bytes), command,
        ]
        output = self._run_bounded(
            args,
            input_bytes=None,
            timeout=self.config.execution_timeout_seconds
            + self.config.command_kill_grace_seconds
            + self.config.docker_command_timeout_seconds,
            output_limit=self.config.max_output_bytes * 12 + 8192,
        )
        response = self._parse_json_output(output, "command execution")
        if output.returncode != 0:
            self._raise_container_error(response, output)
        if not isinstance(response, dict):
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned an invalid command result")
        if response.get("timed_out") is True:
            raise SandboxOperationError("execution_timeout", "command exceeded the configured time limit")
        if set(response) != {"exit_code", "stdout", "stderr", "timed_out"}:
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned an invalid command result")
        if (isinstance(response["exit_code"], bool) or not isinstance(response["exit_code"], int)
                or not isinstance(response["stdout"], str) or not isinstance(response["stderr"], str)
                or not isinstance(response["timed_out"], bool)):
            raise SandboxOperationError("invalid_sandbox_response", "sandbox returned invalid command fields")
        return {key: response[key] for key in ("exit_code", "stdout", "stderr")}

    def _filesystem_call(self, operation: str, path: str,
                         payload: dict[str, Any] | None = None) -> Any:
        try:
            normalized_path = workspace_path(path)
        except SandboxPathError as exc:
            raise SandboxOperationError(exc.code, exc.message) from exc
        self._ensure_active()
        args = ["exec"]
        input_bytes = None
        if payload is not None:
            args.append("-i")
            input_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        args.extend([
            "--user", _SANDBOX_USER, self._container_name,
            "/usr/bin/timeout", "--signal=TERM", "--kill-after",
            f"{self.config.command_kill_grace_seconds}s",
            f"{self.config.filesystem_timeout_seconds}s",
            "/usr/local/bin/python3", "-B", f"{_CONTAINER_TOOLS}/sandbox_fs.py",
            operation, normalized_path, str(self.config.max_file_bytes), str(self.config.max_output_bytes),
        ])
        output = self._run_bounded(
            args,
            input_bytes=input_bytes,
            timeout=(self.config.filesystem_timeout_seconds
                     + self.config.command_kill_grace_seconds
                     + self.config.docker_command_timeout_seconds),
            output_limit=self.config.max_output_bytes * 6 + 4096,
        )
        if output.returncode in (124, 137):
            raise SandboxOperationError("filesystem_timeout", "filesystem operation exceeded its time limit")
        response = self._parse_json_output(output, f"{operation}")
        if output.returncode != 0:
            self._raise_container_error(response, output)
        return response

    def _parse_json_output(self, output: _ProcessOutput, operation: str) -> Any:
        if output.stdout_truncated or output.stderr_truncated:
            raise SandboxOperationError("output_limit_exceeded", f"{operation} exceeded the configured output limit")
        if output.returncode != 0 and not output.stdout.strip():
            detail = output.stderr.decode("utf-8", errors="replace")[:500].strip()
            if "no such container" in detail.lower() or "is not running" in detail.lower():
                raise SandboxOperationError("container_unavailable", "sandbox container is no longer running")
            raise SandboxOperationError(
                "container_execution_failed", detail or f"sandbox {operation} failed"
            )
        try:
            return json.loads(output.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            message = output.stderr.decode("utf-8", errors="replace")[:500]
            raise SandboxOperationError(
                "container_execution_failed",
                message or f"sandbox {operation} returned invalid data",
            ) from exc

    @staticmethod
    def _raise_container_error(response: Any, output: _ProcessOutput) -> None:
        if isinstance(response, dict) and isinstance(response.get("error"), dict):
            error = response["error"]
            if isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
                raise SandboxOperationError(error["code"], error["message"])
        detail = output.stderr.decode("utf-8", errors="replace")[:500]
        raise SandboxOperationError("container_execution_failed", detail or "sandbox operation failed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if not self._started:
                self._closed = True
                return
            try:
                self._remove_resources(force=False)
            except Exception:
                raise
            self._closed = True
            self._started = False

    def _remove_resources(self, force: bool) -> None:
        errors = []
        if self._container_may_exist:
            try:
                if force or self.config.cleanup_on_close:
                    self._remove_container()
                else:
                    self._stop_container()
                self._container_may_exist = False if force or self.config.cleanup_on_close else True
            except Exception as exc:
                errors.append(exc)
        if self._volume_created and (force or self.config.cleanup_on_close):
            try:
                self._remove_volume()
                self._volume_created = False
            except Exception as exc:
                errors.append(exc)
        if errors:
            detail = "; ".join(str(error) for error in errors)
            raise SandboxOperationError("cleanup_failed", detail) from errors[0]

    def _remove_container(self) -> None:
        result = self._docker(["rm", "--force", self._container_name], check=False)
        if result.returncode and b"no such container" not in result.stderr.lower():
            self._check_result(result, "remove sandbox container")

    def _stop_container(self) -> None:
        result = self._docker(["stop", "--time", "2", self._container_name], check=False)
        message = result.stderr.lower()
        if result.returncode and b"no such container" not in message and b"is not running" not in message:
            self._check_result(result, "stop sandbox container")

    def _remove_volume(self) -> None:
        result = self._docker(["volume", "rm", self._volume_name], check=False)
        if result.returncode and b"no such volume" not in result.stderr.lower():
            self._check_result(result, "remove sandbox workspace volume")

    def _docker(self, arguments: list[str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
        try:
            result = subprocess.run(
                [self.config.docker_executable, *arguments],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.config.docker_command_timeout_seconds,
                shell=False,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxOperationError("docker_unavailable", "Docker CLI is not installed or not on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxOperationError("docker_timeout", "Docker control operation timed out") from exc
        except OSError as exc:
            raise SandboxOperationError("docker_unavailable", "Docker control operation could not start") from exc
        if check:
            self._check_result(result, "Docker control operation")
        return result

    @staticmethod
    def _check_result(result: subprocess.CompletedProcess[bytes], operation: str) -> None:
        if result.returncode == 0:
            return
        detail = result.stderr.decode("utf-8", errors="replace")[:500].strip()
        raise SandboxOperationError("docker_command_failed", f"{operation} failed: {detail or 'unknown Docker error'}")

    def _run_bounded(self, arguments: list[str], input_bytes: bytes | None,
                     timeout: float, output_limit: int) -> _ProcessOutput:
        command = [self.config.docker_executable, *arguments]
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                close_fds=True,
            )
        except FileNotFoundError as exc:
            raise SandboxOperationError("docker_unavailable", "Docker CLI is not installed or not on PATH") from exc
        except OSError as exc:
            raise SandboxOperationError("docker_unavailable", "Docker command could not start") from exc

        stdout = _Capture(output_limit)
        stderr = _Capture(output_limit)
        readers = [
            threading.Thread(target=stdout.read, args=(process.stdout,), daemon=True),
            threading.Thread(target=stderr.read, args=(process.stderr,), daemon=True),
        ]
        for reader in readers:
            reader.start()
        writer = None
        if input_bytes is not None:
            writer = threading.Thread(target=_write_stdin, args=(process.stdin, input_bytes), daemon=True)
            writer.start()
        try:
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                raise SandboxOperationError("docker_timeout", "sandbox operation timed out") from exc
        finally:
            for reader in readers:
                reader.join()
            if writer is not None:
                writer.join(timeout=1)
        return _ProcessOutput(returncode, bytes(stdout.data), bytes(stderr.data), stdout.truncated, stderr.truncated)

    def _ensure_active(self) -> None:
        if not self._started or self._closed:
            raise SandboxOperationError("sandbox_not_running", "sandbox is not running")


class _Capture:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.data = bytearray()
        self.truncated = False

    def read(self, stream) -> None:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                return
            remaining = self.limit - len(self.data)
            if remaining > 0:
                self.data.extend(chunk[:remaining])
            if len(chunk) > remaining:
                self.truncated = True


def _write_stdin(stream, data: bytes) -> None:
    try:
        stream.write(data)
        stream.flush()
    except BrokenPipeError:
        pass
    finally:
        stream.close()
