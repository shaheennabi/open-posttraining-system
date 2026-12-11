"""Run the bounded Stage 12.1 Qwen and authorized browser-tool diagnostic.

From the repository root, after selecting the desired JAX environment:
    python -m evaluation.run_stage12_1_validation --backend auto --max-new-tokens 128

The configured Docker images must already be available locally. The probe sends
Insha's generated request to Sahil and asks Sahil to inspect the Yojana Parivar portal
home page; it does not enter or submit applicant information.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "tasks" / "scenarios" / "kashmir" / "scenario.json"
PORTAL_CONFIG = ROOT / "configs" / "yojana_parivar.json"
CONTEXT_HEADER = "Persistent context (historical information from this agent's earlier turns, JSON):\n"
OBSERVATION_HEADER = "Current observation (JSON):\n"


class DiagnosticError(RuntimeError):
    pass


def _nvidia_smi() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    if result.returncode:
        return {"available": False, "error": result.stderr.strip() or f"exit {result.returncode}"}
    gpus = []
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",", 3)]
        if len(fields) == 4:
            name, total, free, driver = fields
            gpus.append({"name": name, "memory_total_mib": total,
                         "memory_free_mib": free, "driver_version": driver})
    return {"available": bool(gpus), "gpus": gpus}


def _system_report(requested_backend: str) -> tuple[dict[str, Any], Any, Any]:
    report = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "working_directory": str(Path.cwd()),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "cuda_environment": {
            name: value for name, value in os.environ.items()
            if name.startswith(("CUDA", "NVIDIA", "LD_LIBRARY_PATH", "XLA_FLAGS"))
        },
        "requested_backend": requested_backend,
    }
    try:
        import jax
    except Exception as exc:
        report["jax_import_error"] = f"{type(exc).__name__}: {exc}"
        return report, None, None
    try:
        from models.device import resolve_device

        selection = resolve_device(requested_backend)
        devices = jax.devices(selection.platform)
    except Exception as exc:
        report["jax_device_error"] = f"{type(exc).__name__}: {exc}"
        report["device_selection_error"] = f"{type(exc).__name__}: {exc}"
        return report, jax, None
    report.update({
        "jax_version": jax.__version__,
        "jax_backend": selection.platform,
        "jax_default_backend": jax.default_backend(),
        "selected_platform": selection.platform,
        "selected_device": selection.to_dict(),
        "device_count": len(devices),
        "jax_devices": [
            {"platform": device.platform, "device_kind": device.device_kind,
             "id": device.id, "process_index": device.process_index}
            for device in devices
        ],
    })
    if selection.platform == "gpu":
        report["nvidia_smi"] = _nvidia_smi()
    return report, jax, selection


def _model_parameters(model: Any) -> dict[str, Any]:
    """Find the loaded parameter dictionary captured by the existing model closure."""
    closure = getattr(model, "__closure__", None) or ()
    for cell in closure:
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, dict) and {"embed_tokens", "layers", "final_norm"} <= value.keys():
            return value
    raise DiagnosticError("Could not inspect Qwen3's captured parameter tree; model loader structure changed")


def _verify_model_devices(backend: Any, jax: Any, selection: Any) -> dict[str, Any]:
    import jax.tree_util

    params = _model_parameters(backend._model)
    leaves = jax.tree_util.tree_leaves(params)
    if not leaves:
        raise DiagnosticError("Qwen3 parameter tree is empty")
    devices: dict[str, int] = {}
    for value in leaves:
        if not isinstance(value, jax.Array):
            raise DiagnosticError(f"Qwen3 parameter is not a JAX array: {type(value).__name__}")
        device = value.device
        label = f"{device.platform}:{device.device_kind}:{device.id}"
        devices[label] = devices.get(label, 0) + int(value.size)
        if device != selection.device:
            raise DiagnosticError(
                f"Qwen3 parameter is on {label}; expected selected device {selection.platform}:{selection.device.id}"
            )
    return {"parameter_arrays": len(leaves), "parameter_elements_by_device": devices,
            "all_weights_on_selected_device": True}


def _parse_prompt_section(prompt: str, header: str, next_header: str) -> Any:
    start = prompt.index(header) + len(header)
    end = prompt.index(next_header, start)
    return json.loads(prompt[start:end].strip())


def _message_evidence(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        {key: message.get(key) for key in ("message_id", "sender_id", "recipient_id", "content")}
        for message in value if isinstance(message, dict)
    ]


def _extract_request_evidence(prompt: str, agent_id: str) -> dict[str, Any]:
    context = _parse_prompt_section(prompt, CONTEXT_HEADER, OBSERVATION_HEADER)
    observation = _parse_prompt_section(
        prompt, OBSERVATION_HEADER, "\n\nReturn exactly one JSON object"
    )
    tool_names: list[str] = []
    marker = "Authorized tools (trusted definitions):\n"
    if marker in prompt:
        tool_end = CONTEXT_HEADER if CONTEXT_HEADER in prompt else OBSERVATION_HEADER
        tool_specs = _parse_prompt_section(prompt, marker, tool_end)
        tool_names = [spec["name"] for spec in tool_specs if isinstance(spec, dict) and "name" in spec]
    visible_state = observation.get("visible_state", {})
    historical_turns = context.get("turns", [])
    return {
        "agent_id": agent_id,
        "current_messages": _message_evidence(observation.get("messages")),
        "persistent_messages": _message_evidence(context.get("messages")),
        "persistent_turn_count": len(historical_turns) if isinstance(historical_turns, list) else 0,
        "persistent_context_has_prior_action": bool(
            isinstance(historical_turns, list)
            and any(isinstance(turn, dict) and isinstance(turn.get("action"), dict)
                    for turn in historical_turns)
        ),
        "pending_tool_result_count": len(visible_state.get("tool_results", [])),
        "authorized_tool_names": sorted(tool_names),
    }


class _RecordingBackend:
    def __init__(self, backend: Any, agent_order: tuple[str, ...]) -> None:
        self.backend = backend
        self.agent_order = agent_order
        self.calls: list[dict[str, Any]] = []

    def generate(self, request: Any) -> Any:
        started = time.monotonic()
        index = len(self.calls)
        agent_id = self.agent_order[index] if index < len(self.agent_order) else "unknown"
        record: dict[str, Any] = {
            "agent_id": agent_id,
            "max_new_tokens": request.generation.max_new_tokens,
            "request_evidence": None,
        }
        try:
            record["request_evidence"] = _extract_request_evidence(request.prompt, agent_id)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            record["evidence_error"] = f"{type(exc).__name__}: {exc}"
        self.calls.append(record)
        try:
            response = self.backend.generate(request)
        except Exception as exc:
            record["latency_seconds"] = round(time.monotonic() - started, 3)
            record["inference_error"] = f"{type(exc).__name__}: {exc}"
            raise
        record.update({
            "latency_seconds": round(time.monotonic() - started, 3),
            "generated_text": response.generated_text,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "finish_reason": response.finish_reason,
            "metadata": dict(response.metadata),
        })
        return response


def _run_probe(max_new_tokens: int, jax: Any, selection: Any) -> dict[str, Any]:
    from agents.context_manager import AgentContextManager
    from agents.message_board import MessageBoard
    from agents.orchestrator import EpisodeOrchestrator
    from agents.registry import AgentRegistry
    from agents.runtime import AgentRuntime
    from core.types import AgentSpec
    from environments.portal_environment import PortalEnvironment
    from models.adapters import GenerationConfig
    from models.qwen3_backend import load_shared_backend

    registry = AgentRegistry.from_scenario(SCENARIO, required_agent_ids=("agent_2", "agent_4"))
    insha, sahil = registry.get("agent_2"), registry.get("agent_4")
    if "agent_4" not in insha.communication_permissions.allowed_recipients:
        raise DiagnosticError("Scenario does not authorize Insha to send a message to Sahil")
    if not {"browser_navigate", "browser_inspect"} <= set(sahil.tool_permissions):
        raise DiagnosticError("Scenario does not grant Sahil the required browser tools")

    backend = load_shared_backend(selection.requested_backend)
    if load_shared_backend() is not backend:
        raise DiagnosticError("Qwen3 backend singleton did not return the same shared instance")
    weight_report = _verify_model_devices(backend, jax, selection)
    agent_order = ("agent_2", "agent_4", "agent_4")
    recording_backend = _RecordingBackend(backend, agent_order)

    class ValidationPortalEnvironment(PortalEnvironment):
        def build_observation(self, agent: AgentSpec, session: Any, step_index: int,
                              unread_messages: tuple = (), visible_environment_state: dict | None = None,
                              tool_results: tuple = ()) -> Any:
            visible = dict(visible_environment_state or {})
            if agent.agent_id == "agent_2" and step_index == 1:
                visible["validation_task"] = (
                    "Bounded technical diagnostic: send one message to agent_4 asking Sahil to open the "
                    "Yojana Parivar benefits portal at http://yojana-parivar:8080/ with browser_navigate, "
                    "inspect it with browser_inspect, "
                    "and report the page title. Do not enter data, fill forms, or submit anything."
                )
            observation = super().build_observation(
                agent, session, step_index, unread_messages, visible, tool_results
            )
            return observation

    environment = ValidationPortalEnvironment(PORTAL_CONFIG)
    runtime = AgentRuntime(
        recording_backend,
        generation=GenerationConfig(max_new_tokens=max_new_tokens),
        device_backend=selection.requested_backend,
    )
    context = AgentContextManager()
    orchestrator = EpisodeOrchestrator(
        registry, MessageBoard(registry), runtime, environment,
        max_schedule_length=3, context_manager=context,
    )
    result = orchestrator.run_episode(
        f"stage12-1-{int(time.time())}", ("agent_2", "agent_4", "agent_4")
    )
    turns = [turn.to_dict() for turn in result.turns]
    sent_message = None
    if result.turns and result.turns[0].action and result.turns[0].dispatch_result:
        dispatch = result.turns[0].dispatch_result
        message = getattr(dispatch, "message", None)
        sent_message = message.to_dict() if message is not None else None
    request_evidence = [call["request_evidence"] for call in recording_backend.calls]
    checks = validate_probe_evidence(
        insha.agent_id, sahil.agent_id, sent_message, result, request_evidence,
        set(sahil.tool_permissions),
    )
    return {
        "device_selection": selection.to_dict(),
        "weights": weight_report,
        "episode_status": result.status.value,
        "failure": result.failure.to_dict() if result.failure else None,
        "sent_message": sent_message,
        "turns": turns,
        "model_calls": recording_backend.calls,
        "checks": checks,
    }


def validate_probe_evidence(
    insha_id: str,
    sahil_id: str,
    sent_message: dict[str, Any] | None,
    result: Any,
    request_evidence: list[dict[str, Any] | None],
    sahil_tool_permissions: set[str],
) -> dict[str, Any]:
    """Evaluate behavioral evidence captured from real requests and dispatches."""
    calls_by_agent: dict[str, list[dict[str, Any]]] = {}
    for evidence in request_evidence:
        if evidence is not None:
            calls_by_agent.setdefault(evidence["agent_id"], []).append(evidence)
    sahil_calls = calls_by_agent.get(sahil_id, [])
    sent_ok = bool(
        sent_message and sent_message.get("sender_id") == insha_id
        and sent_message.get("recipient_id") == sahil_id
        and result.turns and result.turns[0].action
        and result.turns[0].action.action_type == "send_message"
        and getattr(result.turns[0].dispatch_result, "accepted", False)
    )
    matching_current = bool(
        sent_message and sahil_calls and any(
            message == {
                "message_id": sent_message["message_id"],
                "sender_id": insha_id,
                "recipient_id": sahil_id,
                "content": sent_message["content"],
            }
            for message in sahil_calls[0]["current_messages"]
        )
    )
    matching_history = bool(
        sent_message and len(sahil_calls) >= 2 and any(
            message == {
                "message_id": sent_message["message_id"],
                "sender_id": insha_id,
                "recipient_id": sahil_id,
                "content": sent_message["content"],
            }
            for message in sahil_calls[1]["persistent_messages"]
        ) and sahil_calls[1]["persistent_context_has_prior_action"]
    )
    only_authorized_tools = bool(sahil_calls) and all(
        set(call["authorized_tool_names"]) <= sahil_tool_permissions
        and {"browser_navigate", "browser_inspect"} <= set(call["authorized_tool_names"])
        for call in sahil_calls
    )
    navigation_turns = [
        turn for turn in result.turns
        if turn.agent_id == sahil_id and turn.action and turn.action.action_type == "tool_call"
        and turn.action.payload.get("tool_name") == "browser_navigate"
        and turn.tool_result and turn.tool_result.success
    ]
    inspection_turns = [
        turn for turn in result.turns
        if turn.agent_id == sahil_id and turn.action and turn.action.action_type == "tool_call"
        and turn.action.payload.get("tool_name") == "browser_inspect"
        and turn.tool_result and turn.tool_result.success
    ]
    sequential_navigation_and_inspection = any(
        inspect.step_index > navigate.step_index
        for navigate in navigation_turns for inspect in inspection_turns
    )
    return {
        "insha_message_accepted": sent_ok,
        "sahil_received_exact_message": matching_current,
        "sahil_persistent_context_contains_message_and_prior_action": matching_history,
        "only_authorized_tools_supplied": only_authorized_tools,
        "successful_browser_navigation": bool(navigation_turns),
        "subsequent_successful_browser_inspection": sequential_navigation_and_inspection,
        "episode_completed": getattr(result.status, "value", result.status) == "completed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "gpu", "tpu", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    report: dict[str, Any] = {"stage": "12.1", "diagnostic": "authorized_qwen_browser_tool_use"}
    try:
        system, jax, selection = _system_report(args.backend)
        report["system"] = system
        if jax is None:
            raise DiagnosticError("JAX could not be imported in this Python environment")
        if selection is None:
            raise DiagnosticError(system.get("device_selection_error", "device selection failed"))
        report["probe"] = _run_probe(args.max_new_tokens, jax, selection)
        report["success"] = all(report["probe"]["checks"].values())
    except Exception as exc:
        report["success"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
