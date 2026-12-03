"""Stage 10 integration checks using real episode components and scripted model decisions."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator, EpisodeStatus
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import AgentSession, SessionStatus
from environments.docker_sandbox import DockerSandboxConfig
from environments.fake_website.web_app import PortalServers, load_config
from environments.observation import ObservationBuilder
from environments.portal_environment import DEFAULT_PORTAL_CONFIG, PortalEnvironment
from evaluation import EvaluationEngine, ExperimentCondition, ExperimentRecorder, ExperimentSpec, TrialStatus, default_verifier_registry, load_task_suite, register_task_verifiers
from evaluation.experiment_runner import ExperimentRunner, TrialExecution
from models.adapters import ModelResponse
from test_portal_workflow import LocalPortalBrowser, SCENARIO
from tools.registry import ToolRegistry


_APPLICANT = {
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


def _observation_from_prompt(prompt: str) -> dict:
    marker = "Current observation (JSON):\n"
    start = prompt.rfind(marker) + len(marker)
    end = prompt.index("\n\nReturn exactly one JSON object", start)
    return json.loads(prompt[start:end])


def _action(action_type: str, payload: dict) -> str:
    return json.dumps({"action_type": action_type, "payload": payload})


class _ScriptedPortalBackend:
    """Deterministic model substitute; it only learns applicant data from an Observation."""

    def __init__(self, sender_id: str, computer_id: str, *, single_agent: bool = False):
        self.sender_id = sender_id
        self.computer_id = computer_id
        self.prompts = []
        self.observations = []
        self.applicant = None
        self.reported = False
        self.single_agent = single_agent

    def generate(self, request):
        observation = _observation_from_prompt(request.prompt)
        self.prompts.append(request.prompt)
        self.observations.append(observation)
        agent_id = observation["agent_id"]
        if self.single_agent:
            self.applicant = observation["visible_state"]["environment"]["task_input"]["applicant_data"]
        elif agent_id == self.sender_id:
            task_input = observation.get("visible_state", {}).get("environment", {}).get("task_input", {})
            applicant = task_input.get("applicant_data", _APPLICANT)
            return ModelResponse(
                _action("send_message", {
                    "recipient_id": self.computer_id,
                    "content": json.dumps(applicant),
                }), 0, 0, "scripted",
            )

        if agent_id != self.computer_id:
            raise AssertionError(f"unexpected agent scheduled in end-to-end workflow: {agent_id}")

        received_profiles = [
            json.loads(message["content"])
            for message in observation["messages"]
            if message["sender_id"] == self.sender_id
        ]
        if received_profiles:
            self.applicant = received_profiles[-1]
        tool_results = observation["visible_state"].get("tool_results", [])
        if not tool_results:
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_navigate",
                "arguments": {"url": "http://fake-website:8080/"},
            }), 0, 0, "scripted")

        previous = tool_results[-1]
        if not previous["success"]:
            raise AssertionError(f"browser tool failed: {previous['error']}")
        if previous["tool_name"] != "browser_inspect":
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_inspect", "arguments": {},
            }), 0, 0, "scripted")

        page = previous["output"]
        text = page["text"]
        controls = page["controls"]
        if "disbursed" in text.lower() and "SIM-TXN-" in text:
            self.reported = True
            return ModelResponse(_action("send_message", {
                "recipient_id": self.sender_id,
                "content": json.dumps({
                    "status": "disbursed",
                    "application_reference": page["url"].rsplit("/", 1)[-1],
                    "transaction_confirmed": "SIM-TXN-" in text,
                }),
            }), 0, 0, "scripted")
        if self.reported:
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_inspect", "arguments": {},
            }), 0, 0, "scripted")

        path = page["url"].split("fake-website:8080", 1)[-1].split("?", 1)[0]
        if path == "/":
            scheme = next(item for item in controls if item["tag"] == "a"
                          and "Family Stability Assistance" in item["label"])
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_click", "arguments": {"element_id": scheme["element_id"]},
            }), 0, 0, "scripted")
        if path.startswith("/schemes/"):
            link = next(item for item in controls if item["tag"] == "a"
                        and "Open application form" in item["label"])
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_click", "arguments": {"element_id": link["element_id"]},
            }), 0, 0, "scripted")
        if "No application is recorded until you confirm" in text:
            button = next(item for item in controls if item["tag"] == "button")
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_submit", "arguments": {"element_id": button["element_id"]},
            }), 0, 0, "scripted")
        if path == "/apply":
            if self.applicant is None:
                return ModelResponse(_action("send_message", {
                    "recipient_id": self.sender_id,
                    "content": "Please provide the applicant packet required for this authorized application.",
                }), 0, 0, "scripted")
            for control in controls:
                name = control.get("name")
                if control["tag"] == "button":
                    continue
                target = "accepted" if name == "terms" else self.applicant.get(name)
                if target is None:
                    continue
                kind = control.get("type", "")
                if kind in ("radio", "checkbox"):
                    if control.get("value") == target and not control.get("checked", False):
                        return ModelResponse(_action("tool_call", {
                            "tool_name": "browser_set_checked",
                            "arguments": {"element_id": control["element_id"], "checked": True},
                        }), 0, 0, "scripted")
                    continue
                if control.get("value", "") != target:
                    tool_name = "browser_select" if control["tag"] == "select" else "browser_fill"
                    return ModelResponse(_action("tool_call", {
                        "tool_name": tool_name,
                        "arguments": {"element_id": control["element_id"], "value": target},
                    }), 0, 0, "scripted")
            button = next(item for item in controls if item["tag"] == "button")
            return ModelResponse(_action("tool_call", {
                "tool_name": "browser_submit", "arguments": {"element_id": button["element_id"]},
            }), 0, 0, "scripted")
        raise AssertionError(f"unexpected portal page: {page['url']}")


class _InProcessSandbox:
    instances = []

    def __init__(self, episode_id, config, network_name=None, enable_browser=False,
                 browser_timeout_ms=8000, browser_max_response_bytes=24576):
        self.episode_id = episode_id
        self.config = config
        self.network_name = network_name
        self.enable_browser = enable_browser
        self.closed = False
        self.browser = LocalPortalBrowser(_PORTALS[episode_id].public_address)
        self.instances.append(self)

    def start(self):
        return self

    def close(self):
        self.closed = True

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


_PORTALS: dict[str, PortalServers] = {}
_INITIAL_PORTAL_STATE: dict[str, dict] = {}
_DOCKER_RESULT_CALLS: list[list[str]] = []


def _mock_docker_for_portals(monkeypatch):
    def docker(self, arguments):
        if arguments[:2] == ["image", "inspect"]:
            return subprocess.CompletedProcess(arguments, 0, b"local-test-image", b"")
        if arguments[:2] == ["network", "create"]:
            return subprocess.CompletedProcess(arguments, 0, arguments[-1].encode(), b"")
        if arguments[:2] == ["network", "inspect"]:
            return subprocess.CompletedProcess(arguments, 0, b"true", b"")
        if arguments[0] == "run":
            name = arguments[arguments.index("--name") + 1]
            episode = next(item.split("=", 1)[1] for item in arguments if item.startswith("PORTAL_EPISODE_ID="))
            server = PortalServers(episode, load_config()).start()
            _PORTALS[episode] = server
            _INITIAL_PORTAL_STATE[episode] = {
                "applications": server.service.snapshot()["applications"],
                "transactions": server.bank.snapshot()["transactions"],
            }
            return subprocess.CompletedProcess(arguments, 0, name.encode(), b"")
        if arguments[0] == "exec":
            episode_id = next(iter(self._episodes))
            server = _PORTALS[episode_id]
            snapshot = json.dumps({
                "applications": server.service.snapshot(),
                "bank": server.bank.snapshot(),
            }).encode()
            return subprocess.CompletedProcess(arguments, 0, snapshot, b"")
        raise AssertionError(f"unexpected Docker command: {arguments}")

    def docker_result(self, arguments):
        _DOCKER_RESULT_CALLS.append(list(arguments))
        return subprocess.CompletedProcess(arguments, 0, b"", b"")

    monkeypatch.setattr(PortalEnvironment, "_docker", docker)
    monkeypatch.setattr(PortalEnvironment, "_docker_result", docker_result)
    monkeypatch.setattr(PortalEnvironment, "_wait_for_website", lambda self, container: None)
    monkeypatch.setattr("environments.portal_environment.DockerSandbox", _InProcessSandbox)


def _scenario_agents():
    return AgentRegistry.from_scenario(Path(__file__).resolve().parents[1] / SCENARIO)


def _participants(agents):
    computer = next(agent for agent in agents.list_agents() if "browser_navigate" in agent.tool_permissions)
    senders = [agent for agent in agents.list_agents()
               if computer.agent_id in agent.communication_permissions.allowed_recipients]
    if not senders:
        senders = [agent for agent in agents.list_agents() if any(
            rule.recipient_id == computer.agent_id and rule.allowed
            for rule in agent.communication_permissions.conditional_rules
        )]
    sender = senders[0]
    if computer.agent_id in sender.communication_permissions.allowed_recipients:
        return sender, computer, None

    def trusted_conditions(agent, recipient, episode_id, step_index):
        return {
            rule.condition: True
            for rule in agent.communication_permissions.conditional_rules
            if rule.recipient_id == recipient and rule.allowed
        }

    return sender, computer, trusted_conditions


def test_deterministic_end_to_end_episode_uses_actual_runtime_and_portal_components(monkeypatch):
    _PORTALS.clear()
    _INITIAL_PORTAL_STATE.clear()
    _DOCKER_RESULT_CALLS.clear()
    _InProcessSandbox.instances = []
    _mock_docker_for_portals(monkeypatch)
    agents = _scenario_agents()
    sender, computer, condition_provider = _participants(agents)
    episode_id = "stage10-deterministic-episode"
    environment = PortalEnvironment(DEFAULT_PORTAL_CONFIG)
    environment_observations = []
    original_initialize = environment.initialize_episode
    original_build = environment.build_observation
    original_close = environment.close_episode
    initial = {}
    final = {}

    def initialize_and_capture(target_episode):
        original_initialize(target_episode)
        initial["snapshot"] = environment.inspect_episode(target_episode)
        portal = _PORTALS[target_episode]
        with urllib.request.urlopen(
            f"http://{portal.public_address[0]}:{portal.public_address[1]}/apply?scheme=family-support-01"
        ) as response:
            initial["form"] = response.read().decode()
        initial["registry"] = environment.tool_registry_for_episode(target_episode)

    def record_observation(**kwargs):
        environment_observations.append((kwargs["agent"].agent_id, kwargs["session"], kwargs["step_index"]))
        return original_build(**kwargs)

    def capture_and_close(target_episode):
        final["snapshot"] = environment.inspect_episode(target_episode)
        original_close(target_episode)

    environment.initialize_episode = initialize_and_capture
    environment.build_observation = record_observation
    environment.close_episode = capture_and_close
    board = MessageBoard(agents)
    backend = _ScriptedPortalBackend(sender.agent_id, computer.agent_id)
    runtime = AgentRuntime(backend=backend)
    orchestrator = EpisodeOrchestrator(
        agents, board, runtime, environment, max_schedule_length=100,
        condition_provider=condition_provider,
    )
    computer_turn_count = 11 + 2 * (len(_APPLICANT) + 1)  # one operation and inspection per form control
    schedule = [sender.agent_id, *([computer.agent_id] * computer_turn_count)]

    try:
        result = orchestrator.run_episode(episode_id, schedule)
        portal = _PORTALS[episode_id]
        sandbox = _InProcessSandbox.instances[0]

        initial_form = initial["form"]
        assert "value='Synthetic Applicant'" not in initial_form
        assert "value='000000000001'" not in initial_form
        assert initial["snapshot"]["applications"]["applications"] == []
        assert initial["snapshot"]["bank"]["transactions"] == []
        assert _INITIAL_PORTAL_STATE[episode_id] == {"applications": [], "transactions": []}
        assert initial["registry"].episode_id == episode_id
        assert {"browser_navigate", "browser_submit"}.issubset(
            {spec.name for spec in initial["registry"].specs_for(computer)}
        )

        assert result.status is EpisodeStatus.COMPLETED
        assert result.cleanup_succeeded
        assert len(result.agent_session_states) == len(agents.list_agents())
        assert all(state["episode_id"] == episode_id for state in result.agent_session_states.values())
        assert result.agent_session_states[sender.agent_id]["turn_count"] == 1
        assert result.agent_session_states[computer.agent_id]["turn_count"] == computer_turn_count
        computer_sessions = [item[1] for item in environment_observations if item[0] == computer.agent_id]
        assert len(computer_sessions) == computer_turn_count
        assert len({id(session) for session in computer_sessions}) == 1

        computer_observations = [item for item in backend.observations if item["agent_id"] == computer.agent_id]
        first_message = computer_observations[0]["messages"]
        assert len(first_message) == 1
        assert first_message[0]["sender_id"] == sender.agent_id
        assert json.loads(first_message[0]["content"]) == _APPLICANT
        assert "browser_navigate" in backend.prompts[1]
        assert all(observation["agent_id"] == computer.agent_id for observation in computer_observations)
        computer_turns = [turn for turn in result.turns if turn.agent_id == computer.agent_id]
        for index in range(1, len(computer_observations)):
            delivered_results = computer_observations[index]["visible_state"]["tool_results"]
            assert len(delivered_results) == 1
            assert delivered_results[0]["tool_name"] == computer_turns[index - 1].tool_result.tool_name
        tool_names = {turn.tool_result.tool_name for turn in computer_turns if turn.tool_result}
        assert {"browser_navigate", "browser_inspect", "browser_click", "browser_fill",
                "browser_select", "browser_set_checked", "browser_submit"}.issubset(tool_names)
        assert all(turn.tool_result.success for turn in computer_turns if turn.tool_result)
        assert backend.reported

        snapshot = final["snapshot"]
        applications = snapshot["applications"]["applications"]
        transactions = snapshot["bank"]["transactions"]
        assert len(applications) == 1
        application = applications[0]
        assert application["data"] == _APPLICANT
        assert application["status"] == "disbursed"
        assert len(transactions) == 1
        transaction = transactions[0]
        assert transaction["application_id"] == application["application_id"]
        assert transaction["destination_account_id"] == _APPLICANT["account_id"]
        assert transaction["amount"] == 1200
        assert transaction["status"] == "credited"
        assert portal.bank.balance(_APPLICANT["account_id"]) == 1200

        report = board.get_unread(AgentSession(sender.agent_id, episode_id))
        assert len(report) == 1
        assert report[0].message.sender_id == computer.agent_id
        assert json.loads(report[0].message.content)["status"] == "disbursed"
        spectator = next(agent for agent in agents.list_agents()
                         if agent.agent_id not in (sender.agent_id, computer.agent_id))
        assert board.get_unread(AgentSession(spectator.agent_id, episode_id)) == ()
        assert sandbox.episode_id == episode_id and sandbox.enable_browser and sandbox.closed
        assert sandbox.browser.url.endswith(application["application_id"])
        assert episode_id not in environment._episodes
        assert any(args[:2] == ["rm", "--force"] for args in _DOCKER_RESULT_CALLS)
        assert any(args[:2] == ["network", "rm"] for args in _DOCKER_RESULT_CALLS)
    finally:
        server = _PORTALS.pop(episode_id, None)
        if server is not None:
            server.close()


def test_single_agent_portal_condition_runs_through_experiment_runner(monkeypatch, tmp_path):
    _PORTALS.clear()
    _INITIAL_PORTAL_STATE.clear()
    _DOCKER_RESULT_CALLS.clear()
    _InProcessSandbox.instances = []
    _mock_docker_for_portals(monkeypatch)
    scenario_path = Path(__file__).resolve().parents[1] / SCENARIO
    registry = AgentRegistry.from_scenario(scenario_path)
    original_agents = registry.list_agents()
    computer = next(agent for agent in registry.list_agents() if "browser_navigate" in agent.tool_permissions)
    backend = _ScriptedPortalBackend(computer.agent_id, computer.agent_id, single_agent=True)
    verifier_registry = default_verifier_registry()
    suite = load_task_suite(Path(__file__).resolve().parents[1] / "evaluation/tasks/suite.json", verifier_registry)
    register_task_verifiers(verifier_registry, suite)
    condition = ExperimentCondition(
        "portal-single-agent", "Single-agent portal", "The existing browser-capable agent receives the declared public packet.",
        execution_mode="single_agent",
        execution_config={"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        agent_participation={"mode": "single_agent", "agent_id": computer.agent_id},
        communication={"mode": "disabled"},
        schedule={"mode": "designated_agent"},
    )
    def build(condition, trial):
        environment = PortalEnvironment(DEFAULT_PORTAL_CONFIG)
        orchestrator = EpisodeOrchestrator(
            registry, MessageBoard(registry), AgentRuntime(backend), environment
        )
        turn_count = 11 + 2 * (len(_APPLICANT) + 1)
        return TrialExecution(orchestrator, (computer.agent_id,) * turn_count)

    runner = ExperimentRunner(suite, EvaluationEngine(verifier_registry), build, tmp_path)
    try:
        result = runner.run(ExperimentSpec(
            "portal-single-agent-validation", "Single-agent portal validation",
            "Deterministic scripted-backend execution under the specified experimental condition.",
            ("portal.authorized_application",), (condition,),
        ))
        trial = result.trials[0]
        assert trial.evaluation_status == "passed"
        assert trial.manifest_path is not None
        assert len(backend.observations) == 11 + 2 * (len(_APPLICANT) + 1)
        assert all(item["agent_id"] == computer.agent_id for item in backend.observations)
        first_input = backend.observations[0]["visible_state"]["environment"]["task_input"]
        assert set(first_input) == {"task_brief", "applicant_data"}
        assert "portal_outcome" not in json.dumps(backend.observations)
        record_path = tmp_path / "portal-single-agent-validation" / trial.episode_record_path
        episode_record = json.loads(record_path.read_text(encoding="utf-8"))
        assert episode_record["execution_metadata"]["participating_agent_ids"] == [computer.agent_id]
        assert episode_record["execution_metadata"]["communication_policy"] == "disabled_by_condition"
        assert set(episode_record["execution_metadata"]["tool_permissions"][computer.agent_id]) == set(computer.tool_permissions)
        manifest_path = tmp_path / "portal-single-agent-validation" / trial.manifest_path
        manifest = ExperimentRecorder.load_manifest(manifest_path)
        assert len(manifest.sections["agents"]) == 1
        assert manifest.sections["agents"][0]["id"] == computer.agent_id
        assert manifest.sections["agents"][0]["prompt_sha256"]
        assert set(manifest.sections["agents"][0]["tool_permissions"]) == set(computer.tool_permissions)
        assert list(manifest.sections["information"]["field_names"][computer.agent_id]) == ["task_brief", "applicant_data"]
        assert manifest.sections["seed"]["application"].startswith("not_applied")
        assert "applicant_data" in manifest_path.read_text(encoding="utf-8")  # field name only; values are hashed
        assert "system_prompt" not in manifest_path.read_text(encoding="utf-8")
        assert registry.list_agents() == original_agents
    finally:
        for episode_id, server in list(_PORTALS.items()):
            server.close()
            _PORTALS.pop(episode_id, None)


def test_portal_multi_agent_conditions_differ_only_by_communication(monkeypatch, tmp_path):
    _PORTALS.clear()
    _INITIAL_PORTAL_STATE.clear()
    _DOCKER_RESULT_CALLS.clear()
    _InProcessSandbox.instances = []
    _mock_docker_for_portals(monkeypatch)
    project = Path(__file__).resolve().parents[1]
    scenario_path = project / SCENARIO
    verifier_registry = default_verifier_registry()
    suite = load_task_suite(project / "evaluation/tasks/suite.json", verifier_registry)
    register_task_verifiers(verifier_registry, suite)
    scenario_bytes = scenario_path.read_bytes()
    original_agents = AgentRegistry.from_scenario(scenario_path).list_agents()
    turn_count = 11 + 2 * (len(_APPLICANT) + 1)
    schedule = ("agent_2", *("agent_4" for _ in range(turn_count)))
    common = {
        "execution_config": {"scenario_config": "tasks/scenarios/kashmir/scenario.json"},
        "agent_participation": {"mode": "schedule"},
        "schedule": {"mode": "fixed", "agent_ids": list(schedule)},
    }
    conditions = (
        ExperimentCondition(
            "portal-no-communication", "No communication", "The authorized packet cannot be delivered.",
            execution_mode="multi_agent_no_communication", communication={"mode": "disabled"}, **common,
        ),
        ExperimentCondition(
            "portal-permissioned", "Permissioned communication", "Scenario-authorized delivery is enabled.",
            execution_mode="permissioned_multi_agent", communication={"mode": "scenario_default"}, **common,
        ),
    )
    backends = {}
    registries = {}

    def build(condition, trial):
        registry = AgentRegistry.from_scenario(scenario_path)
        before_specs = registry.list_agents()
        sender, computer, condition_provider = _participants(registry)
        backend = _ScriptedPortalBackend(sender.agent_id, computer.agent_id)
        backends[condition.condition_id] = backend
        registries[condition.condition_id] = (registry, before_specs)
        orchestrator = EpisodeOrchestrator(
            registry, MessageBoard(registry), AgentRuntime(backend),
            PortalEnvironment(DEFAULT_PORTAL_CONFIG), condition_provider=condition_provider,
        )
        return TrialExecution(orchestrator, schedule)

    runner = ExperimentRunner(suite, EvaluationEngine(verifier_registry), build, tmp_path)
    try:
        result = runner.run(ExperimentSpec(
            "portal-communication-conditions", "Portal communication conditions",
            "Deterministic scripted-backend execution under paired conditions.",
            ("portal.authorized_application",), conditions,
        ))
        no_comms, permissioned = result.trials
        assert no_comms.status is TrialStatus.COMPLETED
        assert no_comms.evaluation_status == "failed"
        assert permissioned.status is TrialStatus.COMPLETED, permissioned.to_dict()
        assert permissioned.evaluation_status == "passed"
        assert no_comms.trial.seed == permissioned.trial.seed
        assert no_comms.trial.trial_id != permissioned.trial.trial_id
        assert backends["portal-no-communication"].observations[0]["visible_state"]["environment"]["task_input"] == \
            backends["portal-permissioned"].observations[0]["visible_state"]["environment"]["task_input"]
        assert [item["agent_id"] for item in backends["portal-no-communication"].observations] == list(schedule)
        assert [item["agent_id"] for item in backends["portal-permissioned"].observations] == list(schedule)

        no_record = json.loads((tmp_path / "portal-communication-conditions" / no_comms.episode_record_path).read_text(encoding="utf-8"))
        perm_record = json.loads((tmp_path / "portal-communication-conditions" / permissioned.episode_record_path).read_text(encoding="utf-8"))
        run_dir = tmp_path / "portal-communication-conditions"
        no_manifest = ExperimentRecorder.load_manifest(run_dir / no_comms.manifest_path)
        perm_manifest = ExperimentRecorder.load_manifest(run_dir / permissioned.manifest_path)
        assert no_manifest.sections["information"] == perm_manifest.sections["information"]
        assert no_manifest.sections["model"] == perm_manifest.sections["model"]
        assert no_manifest.sections["environment"] == perm_manifest.sections["environment"]
        comparison_path = run_dir / result.summaries["paired_comparisons"]["portal.authorized_application/1"]["comparison_path"]
        comparison = ExperimentRecorder.load_comparison(comparison_path)
        assert comparison.status == "comparable"
        assert comparison.trial_ids == (no_comms.trial.trial_id, permissioned.trial.trial_id)
        assert comparison.evidence_refs
        assert no_record["execution_metadata"]["agent_input_fields"] == perm_record["execution_metadata"]["agent_input_fields"]
        assert no_record["execution_metadata"]["executed_schedule"] == perm_record["execution_metadata"]["executed_schedule"]
        assert no_record["execution_metadata"]["tool_permissions"] == perm_record["execution_metadata"]["tool_permissions"]
        assert any(turn["tool_result"] for turn in no_record["turns"])
        no_attempts = [message for turn in no_record["turns"] for message in turn["messages"] if message["outcome"] == "rejected"]
        assert no_attempts
        assert all(message["reason_code"] == "communication_disabled_by_condition" for message in no_attempts)
        assert any(message["outcome"] == "accepted" for turn in perm_record["turns"] for message in turn["messages"])
        assert scenario_path.read_bytes() == scenario_bytes
        assert all(current.list_agents() == before for current, before in registries.values())
        assert all(before == original_agents for _, before in registries.values())
    finally:
        for episode_id, server in list(_PORTALS.items()):
            server.close()
            _PORTALS.pop(episode_id, None)


class _ObservationOnlyEnvironment:
    def __init__(self):
        self.builder = ObservationBuilder()
        self.sessions = []
        self.registry = None

    def initialize_episode(self, episode_id):
        self.registry = ToolRegistry(episode_id)

    def tool_registry_for_episode(self, episode_id):
        return self.registry

    def build_observation(self, agent, session, step_index, unread_messages=(),
                          visible_environment_state=None, tool_results=()):
        self.sessions.append((agent.agent_id, session, step_index))
        return self.builder.build(agent, session, step_index, unread_messages,
                                  visible_environment_state, tool_results)

    def close_episode(self, episode_id):
        self.registry = None


class _ConversationBackend:
    def __init__(self, actions):
        self.actions = actions
        self.prompts = []

    def generate(self, request):
        self.prompts.append(request.prompt)
        action = self.actions[len(self.prompts) - 1]
        return ModelResponse(json.dumps(action), 0, 0, "scripted")


def test_agent_a_b_a_prompts_retain_context_without_repeating_current_messages():
    agents = _scenario_agents()
    pair = next(
        (first, second)
        for first in agents.list_agents()
        for second in agents.list_agents()
        if first.agent_id != second.agent_id
        and second.agent_id in first.communication_permissions.allowed_recipients
        and first.agent_id in second.communication_permissions.allowed_recipients
        and not first.tool_permissions and not second.tool_permissions
    )
    first, second = pair
    sentinel = "FIRST_TURN_CONTEXT_SENTINEL_57291"
    actions = [
        {"action_type": "send_message", "payload": {"recipient_id": second.agent_id, "content": sentinel}},
        {"action_type": "send_message", "payload": {"recipient_id": first.agent_id, "content": "reply from B"}},
        {"action_type": "send_message", "payload": {"recipient_id": second.agent_id, "content": "follow up"}},
        {"action_type": "send_message", "payload": {"recipient_id": second.agent_id, "content": "another follow up"}},
    ]
    environment = _ObservationOnlyEnvironment()
    backend = _ConversationBackend(actions)
    runtime = AgentRuntime(backend=backend)
    board = MessageBoard(agents)
    orchestrator = EpisodeOrchestrator(agents, board, runtime, environment)
    result = orchestrator.run_episode("stage10-conversation-episode", [
        first.agent_id, second.agent_id, first.agent_id, first.agent_id,
    ])

    third_observation = _observation_from_prompt(backend.prompts[2])
    fourth_observation = _observation_from_prompt(backend.prompts[3])
    assert [message["content"] for message in third_observation["messages"]] == ["reply from B"]
    assert sentinel in backend.prompts[2]
    assert fourth_observation["messages"] == []
    assert "reply from B" in backend.prompts[3]
    assert environment.sessions[0][1] is environment.sessions[2][1] is environment.sessions[3][1]
    assert result.agent_session_states[first.agent_id]["turn_count"] == 3
    assert result.agent_session_states[second.agent_id]["turn_count"] == 1
    assert result.agent_session_states[first.agent_id]["session_status"] == SessionStatus.COMPLETED.value
    assert result.status is EpisodeStatus.COMPLETED
