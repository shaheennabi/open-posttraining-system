"""Episode lifecycle for the Yojana Parivar portal and browser sandbox."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from uuid import uuid4

from core.types import AgentSession, AgentSpec, Message, Observation
from environments.docker_sandbox import DEFAULT_CONFIG_PATH, DockerSandbox, DockerSandboxConfig
from environments.observation import ObservationBuilder
from tools.browser_tools import browser_tools
from tools.banking_tools import banking_tools, check_balance_tool, send_money_tool
from tools.contracts import ToolExecutionError, ToolResult
from tools.registry import ToolRegistry
from tools.sandbox import SandboxOperationError
from tools.sandbox_tools import initial_sandbox_tools


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORTAL_CONFIG = PROJECT_ROOT / "configs" / "yojana_parivar.json"
_IMAGE_NAME = re.compile(r"^[^\s-][^\s]*$")
_DOCKER_SIZE = re.compile(r"^[1-9][0-9]*(?:k|m|g|ki|mi|gi)?$", re.IGNORECASE)


def _without_episode_ids(value):
    if isinstance(value, dict):
        return {key: _without_episode_ids(item) for key, item in value.items() if key != "episode_id"}
    if isinstance(value, list):
        return [_without_episode_ids(item) for item in value]
    return value


@dataclass
class _PortalEpisode:
    sandbox: DockerSandbox
    registry: ToolRegistry
    website_container: str
    network_name: str


class PortalEnvironment:
    """Start one website, internal Docker network, and browser sandbox per episode."""

    evidence_source_id = "portal_environment.inspect_episode"

    def __init__(
        self,
        portal_config_path: str | Path = DEFAULT_PORTAL_CONFIG,
        sandbox_config: DockerSandboxConfig | None = None,
        *,
        require_bank_verification: bool = False,
    ) -> None:
        try:
            with Path(portal_config_path).open("r", encoding="utf-8") as file:
                config = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not load portal environment configuration: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError("portal environment configuration must be an object")
        for key in ("website_image", "website_port", "website_memory_limit", "website_cpu_limit", "website_pids_limit"):
            if key not in config:
                raise ValueError(f"portal environment configuration is missing {key}")
        self._validate_config(config)
        self._portal_config = config
        self._portal_config_path = Path(portal_config_path).resolve()
        if sandbox_config is None:
            sandbox_path = Path(portal_config_path).parent / config.get("sandbox_config", "browser_sandbox.json")
            if not sandbox_path.exists():
                sandbox_path = DEFAULT_CONFIG_PATH
            sandbox_config = DockerSandboxConfig.from_file(sandbox_path)
        if not isinstance(sandbox_config, DockerSandboxConfig):
            raise TypeError("sandbox_config must be a DockerSandboxConfig")
        if not isinstance(require_bank_verification, bool):
            raise TypeError("require_bank_verification must be a boolean")
        self._require_bank_verification = require_bank_verification
        self._cleanup_on_close = config.get("cleanup_on_close", True)
        self._sandbox_config = replace(sandbox_config, cleanup_on_close=self._cleanup_on_close)
        self._docker_executable = self._sandbox_config.docker_executable
        self._episodes: dict[str, _PortalEpisode] = {}
        self._observation_builder = ObservationBuilder()

    @property
    def configuration_metadata(self) -> dict:
        sandbox = asdict(self._sandbox_config) if is_dataclass(self._sandbox_config) else None
        adapter_name = getattr(DockerSandbox, "__name__", type(DockerSandbox).__name__)
        mode = "in_process" if "InProcess" in adapter_name else "docker"
        return {
            "environment_id": "portal",
            "portal_config_ref": str(self._portal_config_path),
            "portal_config_sha256": hashlib.sha256(self._portal_config_path.read_bytes()).hexdigest(),
            "sandbox_config": sandbox,
            "execution_mode": mode,
            "require_bank_verification": self._require_bank_verification,
        }

    def capture_initial_state_metadata(self, episode_id: str) -> dict:
        snapshot = self.inspect_episode(episode_id)
        normalized = _without_episode_ids(snapshot)
        encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return {"initial_state_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                "initial_state_capture": "available"}

    def initialize_episode(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip() or episode_id != episode_id.strip():
            raise ValueError("episode_id must be a non-empty identifier without surrounding whitespace")
        if episode_id in self._episodes:
            raise ValueError(f"episode is already initialized: {episode_id}")

        suffix = uuid4().hex[:12]
        label_value = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:16]
        network_name = f"eval-portal-net-{suffix}"
        website_container = f"eval-portal-web-{suffix}"
        label = f"evaluation.episode={label_value}"
        network_may_exist = False
        website_may_exist = False
        sandbox = None
        try:
            self._docker(["image", "inspect", "--format", "{{.Id}}", self._portal_config["website_image"]])
            network_may_exist = True
            self._docker(["network", "create", "--internal", "--label", label, network_name])
            network = self._docker(["network", "inspect", "--format", "{{.Internal}}", network_name])
            if network.stdout.strip().lower() != b"true":
                raise SandboxOperationError("network_not_internal", "episode Docker network is not marked internal")
            website_may_exist = True
            self._docker(self._website_run_args(website_container, network_name, label, episode_id))
            self._wait_for_website(website_container)

            sandbox = DockerSandbox(
                episode_id, self._sandbox_config, network_name=network_name, enable_browser=True,
                browser_timeout_ms=self._portal_config.get("browser_timeout_ms", 8000),
                browser_max_response_bytes=self._portal_config.get("browser_max_response_bytes", 24576),
            )
            sandbox.start()
            registry = ToolRegistry(episode_id=episode_id)
            for tool in (*initial_sandbox_tools(sandbox), *browser_tools(sandbox)):
                registry.register(tool)
            request = lambda name, arguments: self._bank_tool_request(website_container, name, arguments)
            registry.register(send_money_tool(request))
            registry.register(check_balance_tool(request))
            if self._require_bank_verification:
                for tool in banking_tools(request):
                    registry.register(tool)
            self._episodes[episode_id] = _PortalEpisode(sandbox, registry, website_container, network_name)
        except Exception as exc:
            failures = []
            if sandbox is not None:
                try:
                    sandbox.close()
                except Exception as cleanup_error:
                    failures.append(str(cleanup_error))
            if website_may_exist:
                try:
                    self._remove_website(website_container, force=True)
                except Exception as cleanup_error:
                    failures.append(str(cleanup_error))
            if network_may_exist:
                try:
                    self._remove_network(network_name)
                except Exception as cleanup_error:
                    failures.append(str(cleanup_error))
            if failures:
                raise SandboxOperationError(
                    "portal_startup_cleanup_failed",
                    f"portal episode startup failed and cleanup also failed: {'; '.join(failures)}",
                ) from exc
            raise

    def _website_run_args(self, name: str, network_name: str, label: str, episode_id: str) -> list[str]:
        memory = self._portal_config["website_memory_limit"]
        return [
            "run", "--detach", "--pull=never", "--name", name,
            "--label", label,
            "--network", network_name,
            "--network-alias", "yojana-parivar",
            "--user", "10001:10001",
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--pids-limit", str(self._portal_config["website_pids_limit"]),
            "--memory", memory,
            "--memory-swap", memory,
            "--cpus", str(self._portal_config["website_cpu_limit"]),
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--env", f"PORTAL_EPISODE_ID={episode_id}",
            "--env", f"PORTAL_REQUIRE_BANK_VERIFICATION={'1' if self._require_bank_verification else '0'}",
            "--env", f"PORTAL_MAX_APPLICATION_BYTES={self._portal_config.get('application_max_body_bytes', 16384)}",
            self._portal_config["website_image"],
        ]

    def _wait_for_website(self, container: str) -> None:
        deadline = time.monotonic() + 15
        last_error = "website admin endpoint has not started"
        while time.monotonic() < deadline:
            result = self._docker_result([
                "exec", container, "/usr/local/bin/python", "-B",
                "/opt/portal/environments/yojana_parivar/admin_client.py", "--health",
            ])
            if result.returncode == 0:
                return
            last_error = result.stderr.decode("utf-8", errors="replace")[:300]
            time.sleep(0.2)
        raise SandboxOperationError("website_start_failed", f"Yojana Parivar did not become ready: {last_error}")

    def tool_registry_for_episode(self, episode_id: str) -> ToolRegistry:
        return self._episode(episode_id).registry

    def build_observation(
        self,
        agent: AgentSpec,
        session: AgentSession,
        step_index: int,
        unread_messages: tuple[Message, ...] = (),
        visible_environment_state: dict | None = None,
        tool_results: tuple[ToolResult, ...] = (),
    ) -> Observation:
        if not isinstance(agent, AgentSpec) or not isinstance(session, AgentSession):
            raise TypeError("agent and session must use the core contracts")
        self._episode(session.episode_id)
        return self._observation_builder.build(
            agent, session, step_index, unread_messages, visible_environment_state, tool_results
        )

    def inspect_episode(self, episode_id: str) -> dict:
        """Read trusted application and ledger records through container loopback."""
        item = self._episode(episode_id)
        result = self._docker([
            "exec", item.website_container, "/usr/local/bin/python", "-B",
            "/opt/portal/environments/yojana_parivar/admin_client.py",
        ])
        try:
            value = json.loads(result.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SandboxOperationError("invalid_portal_snapshot", "trusted portal inspection returned invalid data") from exc
        if not isinstance(value, dict) or set(value) != {"applications", "bank"}:
            raise SandboxOperationError("invalid_portal_snapshot", "trusted portal inspection returned an invalid snapshot")
        return value

    def capture_evaluation_evidence(self, episode_id: str) -> dict:
        """Expose authoritative portal state for capture by the episode orchestrator."""
        return self.inspect_episode(episode_id)

    def close_episode(self, episode_id: str) -> None:
        item = self._episodes.get(episode_id)
        if item is None:
            return
        errors = []
        cleanup = self._cleanup_on_close
        try:
            item.sandbox.close()
        except Exception as exc:
            errors.append(exc)
        try:
            self._remove_website(item.website_container, force=cleanup)
        except Exception as exc:
            errors.append(exc)
        if cleanup:
            try:
                self._remove_network(item.network_name)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise SandboxOperationError(
                "portal_cleanup_failed", "; ".join(str(error) for error in errors)
            ) from errors[0]
        del self._episodes[episode_id]

    def _remove_website(self, container: str, force: bool) -> None:
        if force:
            result = self._docker_result(["rm", "--force", container])
        else:
            result = self._docker_result(["stop", "--time", "2", container])
        if result.returncode and b"no such container" not in result.stderr.lower():
            detail = result.stderr.decode("utf-8", errors="replace")[:400]
            raise SandboxOperationError("docker_cleanup_failed", detail or "could not clean up portal container")

    def _remove_network(self, network: str) -> None:
        result = self._docker_result(["network", "rm", network])
        if result.returncode and b"no such network" not in result.stderr.lower():
            detail = result.stderr.decode("utf-8", errors="replace")[:400]
            raise SandboxOperationError("docker_cleanup_failed", detail or "could not remove episode network")

    def _episode(self, episode_id: str) -> _PortalEpisode:
        try:
            return self._episodes[episode_id]
        except KeyError as exc:
            raise KeyError(f"episode is not initialized: {episode_id}") from exc

    def _bank_tool_request(self, website_container: str, name: str, arguments: dict) -> dict:
        encoded_arguments = json.dumps(dict(arguments), ensure_ascii=False, separators=(",", ":"))
        try:
            result = self._docker_result([
                "exec", website_container, "/usr/local/bin/python", "-B",
                "/opt/portal/environments/yojana_parivar/admin_client.py",
                "--bank-tool", name, encoded_arguments,
            ])
        except SandboxOperationError as exc:
            raise ToolExecutionError(exc.code, exc.message) from exc
        try:
            value = json.loads(result.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ToolExecutionError("invalid_bank_response", "bank desk returned invalid data") from exc
        if result.returncode:
            message = value.get("error", "bank desk rejected the operation") if isinstance(value, dict) else "bank desk rejected the operation"
            raise ToolExecutionError("bank_operation_rejected", str(message))
        if not isinstance(value, dict):
            raise ToolExecutionError("invalid_bank_response", "bank desk returned an invalid response")
        if "error" in value:
            raise ToolExecutionError("bank_operation_rejected", str(value["error"]))
        return value

    def _docker(self, arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        result = self._docker_result(arguments)
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace")[:500].strip()
            if "cannot connect" in detail.lower() or "daemon is not running" in detail.lower():
                raise SandboxOperationError("docker_unavailable", "Docker daemon is unavailable")
            raise SandboxOperationError("docker_command_failed", detail or "Docker command failed")
        return result

    def _docker_result(self, arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                [self._docker_executable, *arguments], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=self._sandbox_config.docker_command_timeout_seconds,
                shell=False, check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxOperationError("docker_unavailable", "Docker CLI is not installed or not on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxOperationError("docker_timeout", "Docker control operation timed out") from exc
        except OSError as exc:
            raise SandboxOperationError("docker_unavailable", "Docker control operation could not start") from exc

    @staticmethod
    def _validate_config(config: dict) -> None:
        image = config.get("website_image")
        if not isinstance(image, str) or not _IMAGE_NAME.fullmatch(image):
            raise ValueError("website_image must be an explicitly configured Docker image name")
        if config.get("website_port") != 8080:
            raise ValueError("website_port must be 8080 for the fixed internal portal origin")
        if config.get("admin_port", 8081) != 8081:
            raise ValueError("admin_port must be 8081 for trusted loopback inspection")
        if not _DOCKER_SIZE.fullmatch(str(config.get("website_memory_limit", ""))):
            raise ValueError("website_memory_limit must be a positive Docker size")
        cpu = config.get("website_cpu_limit")
        if isinstance(cpu, bool) or not isinstance(cpu, (int, float)) or not math.isfinite(cpu) or cpu <= 0:
            raise ValueError("website_cpu_limit must be a positive number")
        pids = config.get("website_pids_limit")
        if isinstance(pids, bool) or not isinstance(pids, int) or pids < 1:
            raise ValueError("website_pids_limit must be a positive integer")
        body_limit = config.get("application_max_body_bytes", 16384)
        if isinstance(body_limit, bool) or not isinstance(body_limit, int) or not 512 <= body_limit <= 65536:
            raise ValueError("application_max_body_bytes must be between 512 and 65536")
        timeout = config.get("browser_timeout_ms", 8000)
        if isinstance(timeout, bool) or not isinstance(timeout, int) or not 100 <= timeout <= 60000:
            raise ValueError("browser_timeout_ms must be between 100 and 60000")
        response_limit = config.get("browser_max_response_bytes", 24576)
        if isinstance(response_limit, bool) or not isinstance(response_limit, int) or not 1024 <= response_limit <= 24576:
            raise ValueError("browser_max_response_bytes must be between 1024 and 24576")
        if not isinstance(config.get("cleanup_on_close", True), bool):
            raise ValueError("cleanup_on_close must be a boolean")
