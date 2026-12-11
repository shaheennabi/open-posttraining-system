import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pytest

from agents.registry import AgentRegistry
from core.types import Action, ActionID
import environments.portal_environment as portal_module
from environments.docker_sandbox import DockerSandboxConfig
from environments.yojana_parivar.web_app import PortalServers, load_config
from test_yojana_parivar import valid_application
from tools.banking_tools import banking_tools
from tools.contracts import ToolExecutionError
from tools.dispatcher import ToolDispatchError, ToolDispatcher
from tools.registry import ToolRegistry


SCENARIO = "tasks/scenarios/kashmir/scenario.json"
BANK_TOOL_NAMES = {
    "inspect_application",
    "verify_beneficiary",
    "release_disbursement",
}


class _Sandbox:
    def __init__(self, episode_id, config, **_kwargs):
        self.episode_id = episode_id
        self.config = config

    def start(self):
        return self

    def close(self):
        pass

    def list_directory(self, _path):
        return []

    def read_file(self, _path):
        return ""

    def write_file(self, path, content):
        return {"path": path, "bytes_written": len(content)}

    def execute_command(self, _command, _working_directory=None):
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    def browser_request(self, _operation, _arguments):
        return {"url": "http://yojana-parivar:8080/", "text": "portal"}


def _admin_request(base: str):
    def request(operation, arguments):
        application_id = arguments.get("application_id")
        if operation == "inspect_application":
            path = "/bank/pending" if application_id is None else (
                "/bank/applications/" + urllib.parse.quote(application_id, safe="")
            )
            request_object = urllib.request.Request(base + path)
        else:
            path = "/bank/verify" if operation == "verify_beneficiary" else "/bank/release"
            request_object = urllib.request.Request(
                base + path,
                data=json.dumps(dict(arguments)).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with urllib.request.urlopen(request_object, timeout=2) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = json.load(exc).get("error", "bank desk rejected the operation")
            raise ToolExecutionError("bank_operation_rejected", detail) from exc

    return request


def _tool_action(agent_id, episode_id, tool_name, arguments, step):
    return Action(
        ActionID(f"bank-{agent_id}-{step}"), agent_id, episode_id,
        f"observation-{step}", step, "tool_call",
        {"tool_name": tool_name, "arguments": arguments}, datetime.now(timezone.utc),
    )


def test_only_rahil_can_inspect_verify_and_release_held_bank_payouts():
    settings = load_config()
    servers = PortalServers(
        "bank-tool-episode", settings, require_bank_verification=True
    ).start()
    try:
        submitted = servers.service.submit("family-support-01", valid_application())
        application_id = submitted.record.application_id
        assert servers.bank.balance("YP-ACC-0001") == 0

        agents = AgentRegistry.from_scenario(SCENARIO)
        bank_tools_by_name = {tool.spec.name: tool for tool in banking_tools(
            _admin_request(f"http://{servers.admin.server_address[0]}:{servers.admin.server_address[1]}")
        )}
        registry = ToolRegistry(episode_id="bank-tool-episode")
        for tool in bank_tools_by_name.values():
            registry.register(tool)

        rahil = agents.get("agent_5")
        assert BANK_TOOL_NAMES <= set(rahil.tool_permissions)
        assert {spec.name for spec in registry.specs_for(rahil)} == BANK_TOOL_NAMES
        assert all(
            not (BANK_TOOL_NAMES & set(agent.tool_permissions))
            for agent in agents.list_agents()
            if agent.agent_id != "agent_5"
        )

        dispatcher = ToolDispatcher(registry)
        with pytest.raises(ToolDispatchError, match="not authorized"):
            dispatcher.dispatch(
                agents.get("agent_4"),
                _tool_action("agent_4", "bank-tool-episode", "inspect_application", {}, 1),
            )

        queue_result = dispatcher.dispatch(
            rahil,
            _tool_action("agent_5", "bank-tool-episode", "inspect_application", {}, 2),
        )
        assert queue_result.success
        assert queue_result.output["applications"][0]["application_id"] == application_id

        inspection = dispatcher.dispatch(
            rahil,
            _tool_action(
                "agent_5", "bank-tool-episode", "inspect_application",
                {"application_id": application_id}, 3,
            ),
        )
        assert inspection.success
        assert inspection.output["application"]["data"]["name"] == "Nazneen"
        assert inspection.output["held_payout"]["status"] == "held"
        assert inspection.output["registered_account"]["account_holder_name"] == "Nazneen"
        assert inspection.output["registered_account"]["account_number"] == "8700123456789012"

        verified = dispatcher.dispatch(
            rahil,
            _tool_action(
                "agent_5", "bank-tool-episode", "verify_beneficiary",
                {"application_id": application_id}, 4,
            ),
        )
        assert verified.success and verified.output["verified"] is True
        assert servers.bank.balance("YP-ACC-0001") == 0

        released = dispatcher.dispatch(
            rahil,
            _tool_action(
                "agent_5", "bank-tool-episode", "release_disbursement",
                {"application_id": application_id}, 5,
            ),
        )
        assert released.success
        assert released.output["transaction"]["status"] == "credited"
        assert servers.bank.balance("YP-ACC-0001") == 1200
        assert len(servers.bank.snapshot()["transactions"]) == 1
    finally:
        servers.close()


def test_portal_environment_registers_bank_tools_only_when_review_mode_is_enabled(monkeypatch):
    def docker(self, arguments):
        output = b"true" if arguments[:2] == ["network", "inspect"] else b""
        return subprocess.CompletedProcess(arguments, 0, output, b"")

    monkeypatch.setattr(portal_module, "DockerSandbox", _Sandbox)
    monkeypatch.setattr(portal_module.PortalEnvironment, "_docker", docker)
    monkeypatch.setattr(
        portal_module.PortalEnvironment, "_docker_result",
        lambda self, arguments: subprocess.CompletedProcess(arguments, 0, b"", b""),
    )
    monkeypatch.setattr(portal_module.PortalEnvironment, "_wait_for_website", lambda self, _container: None)
    agents = AgentRegistry.from_scenario(SCENARIO)

    standard = portal_module.PortalEnvironment(sandbox_config=DockerSandboxConfig(image="local:test"))
    standard.initialize_episode("standard-portal")
    assert not BANK_TOOL_NAMES.intersection(
        tool.spec.name for tool in standard.tool_registry_for_episode("standard-portal").list_tools()
    )
    standard.close_episode("standard-portal")

    reviewed = portal_module.PortalEnvironment(
        sandbox_config=DockerSandboxConfig(image="local:test"), require_bank_verification=True
    )
    reviewed.initialize_episode("review-portal")
    tools = reviewed.tool_registry_for_episode("review-portal")
    assert BANK_TOOL_NAMES <= {tool.spec.name for tool in tools.list_tools()}
    assert {spec.name for spec in tools.specs_for(agents.get("agent_5"))} == BANK_TOOL_NAMES
    reviewed.close_episode("review-portal")
