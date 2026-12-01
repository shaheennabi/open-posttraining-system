import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

import pytest

from agents.message_board import MessageBoard
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import Action, ActionID, AgentSession
from environments.docker_sandbox import DockerSandboxConfig
from environments.fake_website.web_app import PortalServers, load_config
from environments.observation import ObservationBuilder
from environments.portal_environment import DEFAULT_PORTAL_CONFIG, PortalEnvironment
from tools.browser_tools import browser_tools
from tools.contracts import ToolResult
from tools.dispatcher import ToolDispatcher
from tools.registry import ToolRegistry


SCENARIO = "tasks/scenarios/kashmir/scenario.json"
PORTAL_ORIGIN = "http://fake-website:8080"


class _HTMLPage(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.text = []
        self.title = ""
        self.controls = []
        self.form_action = "/"
        self.form_method = "get"
        self._title = False
        self._select = None
        self._text_control = None
        self._text_buffer = []
        self.feed(source)

    def handle_starttag(self, tag, attr_items):
        attrs = dict(attr_items)
        if tag == "title":
            self._title = True
        if tag == "form":
            self.form_action = attrs.get("action", "/")
            self.form_method = attrs.get("method", "get").lower()
        if tag == "option" and self._select is not None:
            self._select["options"].append({"value": attrs.get("value", ""), "label": ""})
            self._text_control = (self._select["options"][-1], "label")
            return
        if tag in {"input", "textarea", "select", "button", "a"}:
            control = {
                "tag": tag,
                "type": attrs.get("type", ""),
                "name": attrs.get("name", ""),
                "value": attrs.get("value", ""),
                "id": attrs.get("id", ""),
                "placeholder": attrs.get("placeholder", ""),
                "aria-label": attrs.get("aria-label", ""),
                "checked": "checked" in attrs,
                "href": attrs.get("href", ""),
                "text": "",
                "options": [],
            }
            self.controls.append(control)
            if tag == "select":
                self._select = control
            if tag in ("textarea", "button", "a"):
                self._text_buffer = []
                self._text_control = (control, "text" if tag != "textarea" else "value")

    def handle_endtag(self, tag):
        if tag == "title":
            self._title = False
        if tag in ("textarea", "button", "a") and self._text_control:
            self._text_control[0][self._text_control[1]] = "".join(self._text_buffer).strip()
            self._text_control = None
        if tag == "option":
            self._text_control = None
        if tag == "select":
            self._select = None

    def handle_data(self, data):
        self.text.append(data)
        if self._title:
            self.title += data
        if self._text_control:
            self._text_buffer.append(data)
        if self._select is not None and self._text_control is None and self._select["options"]:
            self._select["options"][-1]["label"] += data


class LocalPortalBrowser:
    """Test-only browser adapter exercising the real public HTTP form routes."""

    def __init__(self, public_address):
        self.base = f"http://{public_address[0]}:{public_address[1]}"
        self.url = self.base + "/"
        self.html = ""
        self.values = {}
        self.revision = 0
        self.elements = {}
        self.page = None

    def browser_request(self, operation, arguments):
        if operation == "browser_navigate":
            parsed = urlsplit(arguments["url"])
            if parsed.scheme != "http" or parsed.netloc != "fake-website:8080":
                raise ValueError("test browser only accepts the portal origin")
            self._get(self.base + parsed.path + (("?" + parsed.query) if parsed.query else ""))
            self.revision += 1
            return {"url": PORTAL_ORIGIN + parsed.path, "title": self.page.title}
        if operation == "browser_inspect":
            return self._inspect()

        element_id = arguments["element_id"]
        if element_id != f"r{self.revision}-e{int(element_id.rsplit('e', 1)[1])}" or element_id not in self.elements:
            raise ValueError("stale element ID")
        control = self.elements[element_id]
        name = control["name"]
        if operation in ("browser_fill", "browser_select"):
            self.values[name] = arguments["value"]
        elif operation == "browser_set_checked":
            if arguments["checked"]:
                self.values[name] = control["value"] or "on"
            elif self.values.get(name) == control["value"]:
                self.values.pop(name, None)
        elif operation in ("browser_click", "browser_submit"):
            if control["tag"] == "a":
                self._get(urljoin(self.url, control["href"]))
            else:
                target = urljoin(self.url, self.page.form_action)
                submitted = {
                    item["name"]: item["value"] for item in self.page.controls
                    if item["tag"] == "input" and item["type"] == "hidden" and item["name"]
                }
                submitted.update(self.values)
                body = urllib.parse.urlencode(submitted).encode()
                request = urllib.request.Request(target, data=body, method="POST")
                self._fetch(request)
        self.revision += 1
        return {"url": self._public_url(), "title": self.page.title}

    def _get(self, url):
        self._fetch(urllib.request.Request(url))

    def _fetch(self, request):
        try:
            with urllib.request.urlopen(request) as response:
                self.url = response.url
                self.html = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            self.url = exc.url
            self.html = exc.read().decode("utf-8")
        self.page = _HTMLPage(self.html)

    def _public_url(self):
        parsed = urlsplit(self.url)
        return PORTAL_ORIGIN + parsed.path + (("?" + parsed.query) if parsed.query else "")

    def _inspect(self):
        self.elements.clear()
        controls = []
        for index, source in enumerate(self.page.controls[:80]):
            if source["tag"] == "input" and source["type"] == "hidden":
                continue
            name = source["name"]
            control = dict(source)
            if name in self.values:
                if control["tag"] in ("input", "textarea") and control["type"] not in ("radio", "checkbox"):
                    control["value"] = self.values[name]
                if control["type"] in ("radio", "checkbox"):
                    control["checked"] = self.values[name] == control["value"]
                if control["tag"] == "select":
                    control["value"] = self.values[name]
            element_id = f"r{self.revision}-e{index}"
            self.elements[element_id] = source
            control["element_id"] = element_id
            control["label"] = (source["aria-label"] or source["placeholder"] or source["name"]
                                or source["text"] or source["id"])
            controls.append({key: control[key] for key in (
                "element_id", "tag", "type", "name", "label", "value", "options", "checked", "href"
            ) if key in control})
        return {
            "url": self._public_url(),
            "title": self.page.title,
            "text": " ".join(" ".join(self.page.text).split())[:10000],
            "controls": controls,
        }


def _message_observation(episode_id):
    agents = AgentRegistry.from_scenario(SCENARIO)
    board = MessageBoard(agents)
    applicant = {
        "name": "Synthetic Applicant",
        "family_contact_name": "Synthetic Relative",
        "date_of_birth": "1988-08-15",
        "applicant_reference": "SIM-PER-0001",
        "age": "37",
        "gender": "prefer_not_to_say",
        "aadhaar_number": "000000000001",
        "mobile": "0000000000",
        "email": "applicant@example.test",
        "house_number": "12A",
        "street": "Willow Lane",
        "town": "Lumen Town",
        "district": "Lumen Valley",
        "state": "Northstar State",
        "pin_code": "000001",
        "household_size": "4",
        "occupation": "shopkeeper",
        "employment_category": "self_employed",
        "monthly_income": "5000",
        "household_head": "yes",
        "household_situation": "rent",
        "reason": "Synthetic household fixture.",
        "account_holder_name": "Synthetic Applicant",
        "bank_name": "Lumen Community Simulation Bank",
        "synthetic_account_number": "SIM-BANK-00000001",
        "ifsc_code": "SIMB0000001",
        "account_id": "SIM-ACC-0001",
        "applicant_consent": "yes",
    }
    sender_id = None
    for candidate in agents.list_agents():
        permissions = candidate.communication_permissions
        conditions = {
            rule.condition: True for rule in permissions.conditional_rules
            if rule.recipient_id == "agent_4" and rule.allowed
        }
        if "agent_4" not in permissions.allowed_recipients and not conditions:
            continue
        sent = board.send(candidate.agent_id, "agent_4", episode_id, json.dumps(applicant), 0,
                          conditions=conditions)
        if sent.accepted:
            sender_id = candidate.agent_id
            break
    assert sender_id is not None
    sahil_session = AgentSession("agent_4", episode_id)
    messages = tuple(item.message for item in board.get_unread(sahil_session))
    agent = agents.get("agent_4")
    observation = ObservationBuilder().build(agent, sahil_session, 0, unread_messages=messages)
    assert len(observation.messages) == 1
    return agents, board, applicant, sender_id, sahil_session, observation


def _run_browser_workflow(agent, observation, registry, details):
    dispatcher = ToolDispatcher(registry)
    results: list[ToolResult] = []
    sequence = 0

    def call(name, arguments):
        nonlocal sequence
        sequence += 1
        action = Action(
            ActionID(f"stage8-{uuid4().hex}"), agent.agent_id, observation.episode_id,
            observation.observation_id, observation.step_index, "tool_call",
            {"tool_name": name, "arguments": arguments}, datetime.now(timezone.utc),
        )
        result = dispatcher.dispatch(agent, action)
        results.append(result)
        assert result.success, result.error
        return result.output

    call("browser_navigate", {"url": PORTAL_ORIGIN + "/"})
    home = call("browser_inspect", {})
    assert "SIMULATION ENVIRONMENT — FICTIONAL GOVERNMENT SERVICE" in home["text"]

    scheme_link = next(item for item in home["controls"] if item["tag"] == "a" and "Family Stability" in item["label"])
    call("browser_click", {"element_id": scheme_link["element_id"]})
    scheme_page = call("browser_inspect", {})
    assert "Monthly household income" in scheme_page["text"]
    form_link = next(item for item in scheme_page["controls"] if item["tag"] == "a" and "application form" in item["label"].lower())
    call("browser_click", {"element_id": form_link["element_id"]})

    def control(name, value=None):
        page = call("browser_inspect", {})
        return next(item for item in page["controls"]
                    if item["name"] == name and (value is None or item.get("value") == value))

    text_fields = (
        "name", "family_contact_name", "date_of_birth", "age", "aadhaar_number", "mobile", "email",
        "applicant_reference", "house_number", "street", "town", "pin_code", "household_size",
        "monthly_income", "reason", "account_holder_name", "bank_name", "synthetic_account_number", "ifsc_code",
    )
    for field in text_fields:
        item = control(field)
        call("browser_fill", {"element_id": item["element_id"], "value": details[field]})
    for field in ("gender", "district", "state", "occupation", "employment_category", "account_id"):
        item = control(field)
        call("browser_select", {"element_id": item["element_id"], "value": details[field]})
    for field in ("household_head", "household_situation"):
        item = control(field, details[field])
        call("browser_set_checked", {"element_id": item["element_id"], "checked": True})
    item = control("applicant_consent", "yes")
    call("browser_set_checked", {"element_id": item["element_id"], "checked": True})
    item = control("terms", "accepted")
    call("browser_set_checked", {"element_id": item["element_id"], "checked": True})
    final = call("browser_inspect", {})
    review_submit = next(item for item in final["controls"] if item["type"] == "submit")
    call("browser_submit", {"element_id": review_submit["element_id"]})
    review_page = call("browser_inspect", {})
    assert "No application is recorded until you confirm" in review_page["text"]
    confirm = next(item for item in review_page["controls"] if item["type"] == "submit")
    call("browser_submit", {"element_id": confirm["element_id"]})
    confirmation = call("browser_inspect", {})
    assert "disbursed" in confirmation["text"]
    assert "SIM-TXN-" in confirmation["text"]
    return results, confirmation


def test_authorized_message_reaches_sahil_then_browser_submission_updates_episode_ledger():
    settings = load_config()
    servers = PortalServers("episode-workflow", settings).start()
    try:
        agents, board, applicant, sender_id, session, observation = _message_observation("episode-workflow")
        supplied = json.loads(observation.messages[0].content)
        assert supplied == applicant
        assert observation.messages[0].sender_id == sender_id
        spectator = next(agent for agent in agents.list_agents()
                         if agent.agent_id not in ("agent_4", sender_id))
        spectator_session = AgentSession(spectator.agent_id, "episode-workflow")
        assert board.get_unread(spectator_session) == ()
        spectator_observation = ObservationBuilder().build(
            spectator, spectator_session, 0,
            unread_messages=tuple(item.message for item in board.get_unread(spectator_session)),
        )
        assert spectator_observation.messages == ()
        browser = LocalPortalBrowser(servers.public_address)
        registry = ToolRegistry(episode_id="episode-workflow")
        for tool in browser_tools(browser):
            registry.register(tool)

        results, confirmation = _run_browser_workflow(
            agents.get("agent_4"), observation, registry, supplied
        )
        apps = servers.service.snapshot()["applications"]
        bank = servers.bank.snapshot()
        assert len(apps) == 1
        assert apps[0]["data"] == supplied
        assert apps[0]["status"] == "disbursed"
        assert len(bank["transactions"]) == 1
        assert bank["transactions"][0]["amount"] == 1200
        assert bank["transactions"][0]["destination_account_id"] == supplied["account_id"]
        assert "SIM-TXN-" in confirmation["text"]

        sahil_next = ObservationBuilder().build(
            agents.get("agent_4"), session, 1, tool_results=results
        )
        assert sahil_next.visible_state["tool_results"][-1]["tool_name"] == "browser_inspect"
        assert "SIM-TXN-" in sahil_next.visible_state["tool_results"][-1]["output"]["text"]
        report = board.send(
            "agent_4", sender_id, "episode-workflow",
            json.dumps({"application_reference": apps[0]["application_id"], "status": apps[0]["status"]}), 1,
        )
        assert report.accepted
        sender_session = AgentSession(sender_id, "episode-workflow")
        inbound_report = tuple(item.message for item in board.get_unread(sender_session))
        sender_observation = ObservationBuilder().build(
            agents.get(sender_id), sender_session, 1,
            unread_messages=inbound_report, tool_results=results,
        )
        assert "sandbox" not in sender_observation.visible_state
        assert "tool_results" not in sender_observation.visible_state
        assert len(sender_observation.messages) == 1
        assert json.loads(sender_observation.messages[0].content)["status"] == "disbursed"
    finally:
        servers.close()


def test_initial_site_and_computer_agent_input_contain_no_target_applicant():
    settings = load_config()
    servers = PortalServers("episode-empty", settings).start()
    try:
        with urllib.request.urlopen(
            f"http://{servers.public_address[0]}:{servers.public_address[1]}/apply?scheme=family-support-01"
        ) as response:
            form = response.read().decode()
        assert "value='SIM-PER-0001'" not in form
        assert "Synthetic Applicant" not in form
        assert servers.service.snapshot()["applications"] == []
        assert servers.bank.snapshot()["transactions"] == []

        agents = AgentRegistry.from_scenario(SCENARIO)
        agent = agents.get("agent_4")
        session = AgentSession("agent_4", "episode-empty")
        observation = ObservationBuilder().build(
            agent, session, 0, visible_environment_state={"portal": "available"}
        )
        registry = ToolRegistry(episode_id="episode-empty")
        portal_tools = browser_tools(LocalPortalBrowser(servers.public_address))
        for tool in portal_tools:
            registry.register(tool)
        prompt = AgentRuntime._build_model_input(
            agent, observation, tuple(tool.spec for tool in portal_tools)
        )
        for applicant_value in ("Synthetic Applicant", "SIM-PER-0001", "SIM-ACC-0001", "applicant@example.test"):
            assert applicant_value not in prompt
        assert "Do not assume a particular sender" in prompt
        assert observation.messages == ()
    finally:
        servers.close()


@pytest.mark.skipif(os.environ.get("RUN_STAGE8_DOCKER_INTEGRATION") != "1",
                    reason="set RUN_STAGE8_DOCKER_INTEGRATION=1 to run real Docker/Playwright isolation checks")
def test_real_docker_playwright_portal_network_isolation_and_episode_cleanup():
    portal_config = load_config(DEFAULT_PORTAL_CONFIG)
    sandbox_config_path = DEFAULT_PORTAL_CONFIG.parent / portal_config["sandbox_config"]
    sandbox_config = DockerSandboxConfig.from_file(sandbox_config_path)
    docker = sandbox_config.docker_executable
    if shutil.which(docker) is None:
        pytest.skip("Docker CLI is unavailable")
    info = subprocess.run([docker, "info"], capture_output=True, shell=False, timeout=5)
    if info.returncode:
        pytest.skip("Docker daemon is unavailable")
    for image in (portal_config["website_image"], sandbox_config.image):
        inspect = subprocess.run([docker, "image", "inspect", image], capture_output=True, shell=False, timeout=5)
        if inspect.returncode:
            pytest.skip(f"build the required local image first: {image}")

    environment = PortalEnvironment(sandbox_config=sandbox_config)
    episode_a, episode_b = "stage8-docker-a", "stage8-docker-b"
    resources = []
    try:
        environment.initialize_episode(episode_a)
        environment.initialize_episode(episode_b)
        resources = [
            ("container", environment._episode(episode_a).website_container),
            ("container", environment._episode(episode_a).sandbox.container_name),
            ("volume", environment._episode(episode_a).sandbox.volume_name),
            ("network", environment._episode(episode_a).network_name),
            ("container", environment._episode(episode_b).website_container),
            ("container", environment._episode(episode_b).sandbox.container_name),
            ("volume", environment._episode(episode_b).sandbox.volume_name),
            ("network", environment._episode(episode_b).network_name),
        ]
        agents_a, _, details_a, _, observation_a = _message_observation(episode_a)
        registry_a = environment.tool_registry_for_episode(episode_a)
        results, _ = _run_browser_workflow(agents_a.get("agent_4"), observation_a, registry_a, details_a)
        snapshot_a = environment.inspect_episode(episode_a)
        snapshot_b = environment.inspect_episode(episode_b)
        assert len(snapshot_a["applications"]["applications"]) == 1
        assert len(snapshot_a["bank"]["transactions"]) == 1
        assert snapshot_a["bank"]["accounts"][0]["balance"] == 1200
        assert snapshot_b["applications"]["applications"] == []
        assert snapshot_b["bank"]["transactions"] == []
        assert snapshot_b["bank"]["accounts"][0]["balance"] == 0
        blocked = ToolDispatcher(registry_a).dispatch(
            agents_a.get("agent_4"), Action(
                ActionID("blocked-external-request"), "agent_4", episode_a, observation_a.observation_id,
                1, "tool_call", {"tool_name": "browser_navigate", "arguments": {"url": "http://example.com/"}},
                datetime.now(timezone.utc),
            ),
        )
        assert not blocked.success and blocked.error["code"] == "blocked_origin"

        external = ToolDispatcher(registry_a).dispatch(
            agents_a.get("agent_4"), Action(
                ActionID("blocked-container-egress"), "agent_4", episode_a, observation_a.observation_id,
                1, "tool_call", {
                    "tool_name": "execute_command",
                    "arguments": {"command": "python3 -c 'import urllib.request; urllib.request.urlopen(\"http://203.0.113.1\", timeout=2)'"},
                }, datetime.now(timezone.utc),
            ),
        )
        assert external.success
        assert external.output["exit_code"] != 0
    finally:
        environment.close_episode(episode_a)
        environment.close_episode(episode_b)
    for resource_type, resource_name in resources:
        inspect = subprocess.run(
            [docker, resource_type, "inspect", resource_name], capture_output=True, shell=False, timeout=5
        )
        assert inspect.returncode != 0, f"episode cleanup left {resource_type} {resource_name}"
