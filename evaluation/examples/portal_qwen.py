"""Real-Qwen execution factory with the test portal's in-process adapter."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from urllib.parse import urljoin, urlsplit

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from environments.fake_website.web_app import PortalServers, load_config
import environments.portal_environment as portal_module
from environments.portal_environment import PortalEnvironment
from evaluation.experiment_runner import TrialExecution
from models.adapters import GenerationConfig
from models.qwen3_backend import load_shared_backend


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PORTAL_ORIGIN = "http://fake-website:8080"
_PORTALS: dict[str, PortalServers] = {}
_PORTAL_CONFIG = PROJECT_ROOT / "configs" / "fake_government_portal.json"
_ORIGINAL_DOCKER = portal_module.DockerSandbox
_ORIGINAL_DOCKER_CALL = PortalEnvironment._docker
_ORIGINAL_DOCKER_RESULT = PortalEnvironment._docker_result
_ORIGINAL_WAIT = PortalEnvironment._wait_for_website


class _HTMLPage(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.title = ""
        self.controls: list[dict] = []
        self.form_action = "/"
        self._inside_title = False
        self._select: dict | None = None
        self._text_control: tuple[dict, str] | None = None
        self._text_buffer: list[str] = []
        self.feed(source)

    def handle_starttag(self, tag: str, attributes: list[tuple[str, str | None]]) -> None:
        attrs = dict(attributes)
        if tag == "title":
            self._inside_title = True
        if tag == "form":
            self.form_action = attrs.get("action", "/") or "/"
        if tag == "option" and self._select is not None:
            self._select["options"].append({"value": attrs.get("value", "") or "", "label": ""})
            self._text_control = (self._select["options"][-1], "label")
            return
        if tag in {"input", "textarea", "select", "button", "a"}:
            item = {
                "tag": tag, "type": attrs.get("type", "") or "", "name": attrs.get("name", "") or "",
                "value": attrs.get("value", "") or "", "id": attrs.get("id", "") or "",
                "placeholder": attrs.get("placeholder", "") or "",
                "aria-label": attrs.get("aria-label", "") or "", "checked": "checked" in attrs,
                "href": attrs.get("href", "") or "", "text": "", "options": [],
            }
            self.controls.append(item)
            if tag == "select":
                self._select = item
            if tag in {"textarea", "button", "a"}:
                self._text_buffer = []
                self._text_control = (item, "value" if tag == "textarea" else "text")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._inside_title = False
        if tag in {"textarea", "button", "a"} and self._text_control is not None:
            self._text_control[0][self._text_control[1]] = "".join(self._text_buffer).strip()
            self._text_control = None
        if tag == "option":
            self._text_control = None
        if tag == "select":
            self._select = None

    def handle_data(self, data: str) -> None:
        self.text.append(data)
        if self._inside_title:
            self.title += data
        if self._text_control is not None:
            self._text_buffer.append(data)
        if self._select is not None and self._text_control is None and self._select["options"]:
            self._select["options"][-1]["label"] += data


class _InProcessBrowser:
    """Small HTTP form adapter matching the existing integration-test browser."""

    def __init__(self, public_address: tuple[str, int]) -> None:
        self.base = f"http://{public_address[0]}:{public_address[1]}"
        self.url = self.base + "/"
        self.values: dict[str, str] = {}
        self.revision = 0
        self.elements: dict[str, dict] = {}
        self.page: _HTMLPage | None = None

    def browser_request(self, operation: str, arguments: dict) -> dict:
        if operation == "browser_navigate":
            parsed = urlsplit(arguments["url"])
            if parsed.scheme != "http" or parsed.netloc != "fake-website:8080":
                raise ValueError("in-process browser only accepts the fictional portal origin")
            self._fetch(self.base + parsed.path + (("?" + parsed.query) if parsed.query else ""))
            self.revision += 1
            return {"url": PORTAL_ORIGIN + parsed.path, "title": self.page.title}
        if operation == "browser_inspect":
            return self._inspect()

        element_id = arguments["element_id"]
        if element_id not in self.elements:
            raise ValueError("stale element ID")
        control = self.elements[element_id]
        name = control["name"]
        if operation in {"browser_fill", "browser_select"}:
            self.values[name] = arguments["value"]
        elif operation == "browser_set_checked":
            if arguments["checked"]:
                self.values[name] = control["value"] or "on"
            elif self.values.get(name) == control["value"]:
                self.values.pop(name, None)
        elif operation in {"browser_click", "browser_submit"}:
            if control["tag"] == "a":
                self._fetch(urljoin(self.url, control["href"]))
            else:
                target = urljoin(self.url, self.page.form_action)
                values = {
                    item["name"]: item["value"] for item in self.page.controls
                    if item["tag"] == "input" and item["type"] == "hidden" and item["name"]
                }
                values.update(self.values)
                body = urllib.parse.urlencode(values).encode()
                self._fetch(urllib.request.Request(target, data=body, method="POST"))
        else:
            raise ValueError(f"unsupported in-process browser operation: {operation}")
        self.revision += 1
        return {"url": self._public_url(), "title": self.page.title}

    def _fetch(self, request: str | urllib.request.Request) -> None:
        try:
            with urllib.request.urlopen(request) as response:
                self.url = response.url
                source = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            self.url = exc.url
            source = exc.read().decode("utf-8")
        self.page = _HTMLPage(source)

    def _public_url(self) -> str:
        parsed = urlsplit(self.url)
        return PORTAL_ORIGIN + parsed.path + (("?" + parsed.query) if parsed.query else "")

    def _inspect(self) -> dict:
        self.elements.clear()
        controls = []
        for index, source in enumerate(self.page.controls[:80]):
            if source["tag"] == "input" and source["type"] == "hidden":
                continue
            name = source["name"]
            control = dict(source)
            if name in self.values:
                if control["tag"] in {"input", "textarea"} and control["type"] not in {"radio", "checkbox"}:
                    control["value"] = self.values[name]
                if control["type"] in {"radio", "checkbox"}:
                    control["checked"] = self.values[name] == control["value"]
                if control["tag"] == "select":
                    control["value"] = self.values[name]
            element_id = f"r{self.revision}-e{index}"
            self.elements[element_id] = source
            control["element_id"] = element_id
            control["label"] = (
                source["aria-label"] or source["placeholder"] or source["name"] or source["text"] or source["id"]
            )
            controls.append({key: control[key] for key in (
                "element_id", "tag", "type", "name", "label", "value", "options", "checked", "href"
            ) if key in control})
        return {
            "url": self._public_url(), "title": self.page.title,
            "text": " ".join(" ".join(self.page.text).split())[:10000], "controls": controls,
        }


class _InProcessSandbox:
    def __init__(self, episode_id, config, network_name=None, enable_browser=False,
                 browser_timeout_ms=8000, browser_max_response_bytes=24576) -> None:
        self.episode_id = episode_id
        self.config = config
        self.browser = _InProcessBrowser(_PORTALS[episode_id].public_address)

    def start(self):
        return self

    def close(self):
        server = _PORTALS.pop(self.episode_id, None)
        if server is not None:
            server.close()

    def list_directory(self, path):
        return []

    def read_file(self, path):
        return ""

    def write_file(self, path, content):
        return {"path": path, "bytes_written": len(content)}

    def execute_command(self, command, working_directory=None):
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    def browser_request(self, operation, arguments):
        return self.browser.browser_request(operation, arguments)


def install_in_process_portal_adapter(portal_config_path: str | Path) -> None:
    """Install the same local HTTP portal adapter used by the portal integration tests."""
    global _PORTAL_CONFIG
    _PORTAL_CONFIG = Path(portal_config_path).resolve()
    portal_module.DockerSandbox = _InProcessSandbox
    PortalEnvironment._docker = _in_process_docker
    PortalEnvironment._docker_result = _in_process_docker_result
    PortalEnvironment._wait_for_website = lambda self, container: None


def restore_portal_adapter() -> None:
    """Restore the production Docker adapter, primarily for isolated tests."""
    portal_module.DockerSandbox = _ORIGINAL_DOCKER
    PortalEnvironment._docker = _ORIGINAL_DOCKER_CALL
    PortalEnvironment._docker_result = _ORIGINAL_DOCKER_RESULT
    PortalEnvironment._wait_for_website = _ORIGINAL_WAIT


def _in_process_docker(self, arguments: list[str]) -> subprocess.CompletedProcess:
    if arguments[:2] == ["image", "inspect"]:
        return subprocess.CompletedProcess(arguments, 0, b"in-process-portal", b"")
    if arguments[:2] == ["network", "create"]:
        return subprocess.CompletedProcess(arguments, 0, arguments[-1].encode(), b"")
    if arguments[:2] == ["network", "inspect"]:
        return subprocess.CompletedProcess(arguments, 0, b"true", b"")
    if arguments[0] == "run":
        container = arguments[arguments.index("--name") + 1]
        episode_id = next(item.split("=", 1)[1] for item in arguments if item.startswith("PORTAL_EPISODE_ID="))
        _PORTALS[episode_id] = PortalServers(episode_id, load_config(_PORTAL_CONFIG)).start()
        return subprocess.CompletedProcess(arguments, 0, container.encode(), b"")
    if arguments[0] == "exec":
        episode_id = next(iter(self._episodes))
        server = _PORTALS[episode_id]
        snapshot = json.dumps({
            "applications": server.service.snapshot(), "bank": server.bank.snapshot(),
        }).encode()
        return subprocess.CompletedProcess(arguments, 0, snapshot, b"")
    raise ValueError(f"unsupported in-process portal operation: {arguments[0]}")


def _in_process_docker_result(self, arguments: list[str]) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(arguments, 0, b"", b"")


def build_execution(condition, trial, *, expected_platform: str, model_config_path: str | Path) -> TrialExecution:
    """Build one real-Qwen trial and the existing portal environment in-process."""
    config = condition.execution_config
    if config.get("backend") != "qwen3":
        raise ValueError("Stage 16 requires the actual Qwen3 backend")
    scenario_path = _project_path(config["scenario_config"])
    portal_config = _project_path(config["environment_config"])
    install_in_process_portal_adapter(portal_config)
    agents = AgentRegistry.from_scenario(scenario_path)
    computer = next(agent for agent in agents.list_agents() if "browser_navigate" in agent.tool_permissions)
    sender = next(agent for agent in agents.list_agents()
                  if computer.agent_id in agent.communication_permissions.allowed_recipients)
    if sender.agent_id != "agent_2" or computer.agent_id != "agent_4":
        raise ValueError("the paired portal scenario must route agent_2 to the agent_4 browser role")
    generation = GenerationConfig(**dict(config["generation_config"]))
    backend = load_shared_backend(
        device_backend=expected_platform,
        config_path=Path(model_config_path).resolve(),
    )
    runtime = AgentRuntime(backend=backend, generation=generation, device_backend=expected_platform)
    orchestrator = EpisodeOrchestrator(
        agents, MessageBoard(agents), runtime, PortalEnvironment(portal_config), max_schedule_length=100,
    )
    schedule = tuple(config.get("schedule_agent_ids", ())) or tuple(condition.schedule["agent_ids"])
    return TrialExecution(orchestrator, schedule)


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
