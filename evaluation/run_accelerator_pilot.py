"""Run the Stage 16.2 fail-closed Qwen3 accelerator preflight and paired pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tempfile
import uuid
import zipfile

from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import AgentSession
from environments.observation import ObservationBuilder
from evaluation import (
    EvaluationEngine,
    ExperimentRunner,
    ExperimentSpec,
    default_verifier_registry,
    load_task_suite,
    register_task_verifiers,
)
from evaluation.experiment_recorder import ExperimentRecorder
from evaluation.experiments import TrialStatus
from evaluation.reproducibility import compare_manifests
from evaluation.trajectory import EpisodeRecord
from evaluation.experiment_runner import _route_agent_inputs
from models.adapters import GenerationConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "run-data" / "accelerator-pilots"
DEFAULT_SPEC = PROJECT_ROOT / "evaluation" / "examples" / "stage16_portal_pair.json"
DEFAULT_SUITE = PROJECT_ROOT / "evaluation" / "tasks" / "suite.json"
REQUIRED_CASE_ID = "portal.authorized_application"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "configs" / "model" / "qwen3_0_6b.json"
SAFE_MODEL_CONFIG_KEYS = (
    "model_name", "checkpoint_path", "tokenizer_path", "tokenizer_config_path",
    "architecture_config_path", "use_chat_template", "enable_thinking",
)


def run_stage16_accelerator_pilot(
    *,
    mode: str = "full",
    expected_platform: str = "tpu",
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    model_config: str | Path = DEFAULT_MODEL_CONFIG,
) -> tuple[Path, Path]:
    """Run a fail-closed real-Qwen pilot and return ``(run_directory, result_zip)``.

    ``preflight`` verifies the accelerator, local assets, one real model-generated
    Action and JAX placement without starting the 70-turn paired experiment.
    ``full`` continues through the repository's Stage 15.3 ExperimentRunner only
    after those checks pass. Both modes retain diagnostics and produce a ZIP.
    """
    if mode not in {"preflight", "full"}:
        raise ValueError("mode must be 'preflight' or 'full'")
    if expected_platform not in {"tpu", "gpu"}:
        raise ValueError("expected_platform must be 'tpu' or 'gpu'")

    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = root / run_id
    run_dir.mkdir(exist_ok=False)
    zip_path = run_dir / "stage16_accelerator_result.zip"
    state = {
        "history": [], "run_id": run_id, "mode": mode,
        "expected_platform": expected_platform,
    }
    _write_json_atomic(run_dir / "environment.json", _environment_report())
    _append_log(run_dir, f"Created run {run_id}; mode={mode}; expected_platform={expected_platform}.")
    _set_state(run_dir, state, "INITIALIZING", run_id=run_id, mode=mode,
               expected_platform=expected_platform)

    terminal = "INCOMPLETE"
    terminal_detail: dict = {}
    experiment_spec: ExperimentSpec | None = None
    experiment_directory: Path | None = None
    phase = "INITIALIZING"
    try:
        phase = "PREFLIGHT"
        _set_state(run_dir, state, phase)
        _write_json_atomic(run_dir / "accelerator_report.json", {"status": "checking"})
        try:
            accelerator, selection = _accelerator_report(expected_platform)
        except AcceleratorPreflightError as exc:
            _write_json_atomic(run_dir / "accelerator_report.json", exc.report)
            raise
        _write_json_atomic(run_dir / "accelerator_report.json", accelerator)
        _append_log(run_dir, f"Accelerator preflight passed: {accelerator['selected_device']}.")

        assets = _inspect_model_assets(model_config)
        _write_json_atomic(run_dir / "model_assets.json", assets)
        if not assets["assets_available"]:
            raise FileNotFoundError("one or more configured Qwen3 model assets are missing")

        preflight = _run_model_preflight(expected_platform, model_config, selection)
        _write_json_atomic(run_dir / "model_preflight.json", preflight)
        if not preflight.get("passed"):
            terminal = "PREFLIGHT_FAILED"
            terminal_detail = {"failure": preflight.get("failure")}
            _append_log(run_dir, "Real-model preflight failed; the paired experiment was not started.")
            return _finish_and_return(
                run_dir, zip_path, state, terminal, mode, expected_platform,
                terminal_detail, experiment_directory,
            )

        if mode == "preflight":
            terminal = "PREFLIGHT_COMPLETED"
            terminal_detail = {"experiment_executed": False}
            _append_log(run_dir, "Preflight-only run completed; no experiment was started.")
            return _finish_and_return(
                run_dir, zip_path, state, terminal, mode, expected_platform,
                terminal_detail, experiment_directory,
            )

        phase = "EXPERIMENT"
        _set_state(run_dir, state, phase)
        experiment_spec = _load_paired_spec(model_config)
        _write_json_atomic(run_dir / "experiment_spec.json", experiment_spec.to_dict())
        suite = _load_suite()
        experiment_root = run_dir / "experiment_data"
        runner = ExperimentRunner(
            suite,
            EvaluationEngine(_verifier_registry_for(suite)),
            lambda condition, trial: _build_execution(
                condition, trial, expected_platform=expected_platform,
                model_config=Path(model_config).resolve(),
            ),
            experiment_root,
        )
        _append_log(run_dir, "Starting the sequential Stage 15.3 paired runner.")
        result = runner.run(experiment_spec)
        experiment_directory = experiment_root / experiment_spec.experiment_id
        _copy_experiment_artifacts(run_dir, experiment_directory)
        _write_json_atomic(run_dir / "experiment_result.json", result.to_dict())
        _write_run_summary(run_dir, result, experiment_directory)

        phase = "COMPARISON"
        _set_state(run_dir, state, phase)
        comparison = _reconstruct_comparison(experiment_directory, result)
        if comparison is not None:
            _write_json_atomic(run_dir / "comparison_report.json", comparison)
        else:
            _append_log(run_dir, "Comparison reconstruction unavailable: paired persisted evidence is incomplete.")

        if result.status == "completed":
            terminal = "COMPLETED"
        elif result.trials and all(item.status is TrialStatus.BLOCKED for item in result.trials):
            terminal = "EXPERIMENT_FAILED"
        else:
            terminal = "INCOMPLETE"
        terminal_detail = {
            "experiment_status": result.status,
            "planned_trials": len(experiment_spec.conditions) * len(experiment_spec.task_case_ids) * experiment_spec.repetitions,
            "persisted_trials": len(result.trials),
            "comparison_status": comparison.get("status") if comparison else "unavailable",
        }
    except KeyboardInterrupt:
        terminal = "INTERRUPTED"
        terminal_detail = {"phase_interrupted": phase}
        _append_log(run_dir, f"Interrupted during {phase}; preserving all persisted artifacts.")
    except Exception as exc:
        terminal = "PREFLIGHT_FAILED" if phase in {"INITIALIZING", "PREFLIGHT"} else "EXPERIMENT_FAILED"
        terminal_detail = {"phase_failed": phase, "failure": _error_record(exc)}
        _append_log(run_dir, f"{phase} failed: {type(exc).__name__}: {_safe_message(exc)}")
        if phase == "PREFLIGHT":
            preflight_path = run_dir / "model_preflight.json"
            if not preflight_path.exists():
                _write_json_atomic(preflight_path, {"passed": False, "failure": _error_record(exc)})
        if experiment_directory is None:
            candidates = list((run_dir / "experiment_data").glob("*")) if (run_dir / "experiment_data").exists() else []
            experiment_directory = candidates[0] if candidates else None
        if experiment_directory is not None and experiment_directory.exists():
            _copy_experiment_artifacts(run_dir, experiment_directory)
            _recover_partial_experiment_summary(run_dir, experiment_directory)

    return _finish_and_return(
        run_dir, zip_path, state, terminal, mode, expected_platform,
        terminal_detail, experiment_directory,
    )


def _finish_and_return(run_dir: Path, zip_path: Path, state: dict, terminal: str,
                       mode: str, expected_platform: str, details: dict,
                       experiment_directory: Path | None) -> tuple[Path, Path]:
    _set_state(run_dir, state, "PACKAGING", terminal_status=terminal)
    if experiment_directory is not None and experiment_directory.exists():
        _copy_experiment_artifacts(run_dir, experiment_directory)
    try:
        summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        summary = {}
    actual_device = "not established"
    accelerator_path = run_dir / "accelerator_report.json"
    if accelerator_path.exists():
        try:
            actual_device = json.loads(accelerator_path.read_text(encoding="utf-8")).get(
                "selected_device", actual_device
            )
        except (OSError, json.JSONDecodeError):
            pass
    _write_json_atomic(run_dir / "run_summary.json", {
        **summary, "run_id": run_dir.name, "mode": mode,
        "expected_platform": expected_platform, "selected_device": actual_device,
        "status": terminal, **details,
    })
    _write_bundle_readme(run_dir, terminal, mode, expected_platform, details)
    _set_state(run_dir, state, terminal, **details)
    _write_checksums(run_dir)
    _create_zip(run_dir, zip_path)
    _append_log(run_dir, f"Result bundle created at {zip_path.name}.")
    # The final log line is included in the bundle and checksummed.
    _write_checksums(run_dir)
    _create_zip(run_dir, zip_path)
    return run_dir, zip_path


def _accelerator_report(expected_platform: str):
    devices = []
    device_error = None
    report = {
        "expected_platform": expected_platform,
        "jax_version": _package_version("jax"),
        "jaxlib_version": _package_version("jaxlib"),
        "default_backend": None,
        "visible_devices": devices,
        "visible_device_count": 0,
        "device_discovery_error": None,
        "system_memory": _system_memory(),
        "process_memory": _process_memory(),
        "accelerator_memory": {"status": "unavailable"},
    }
    try:
        import jax
        import jax.numpy as jnp
        from models.device import resolve_device

        report["jax_import"] = "passed"
        try:
            for device in jax.devices():
                devices.append({
                    "platform": str(device.platform), "device_kind": str(device.device_kind),
                    "id": int(device.id), "process_index": int(device.process_index),
                })
        except Exception as exc:
            device_error = _error_record(exc)
        try:
            report["default_backend"] = jax.default_backend()
        except Exception as exc:
            device_error = device_error or _error_record(exc)
        report["visible_device_count"] = len(devices)
        report["device_discovery_error"] = device_error
    except Exception as exc:
        report.update({"status": "failed", "failure": _error_record(exc),
                       "device_discovery_error": device_error or _error_record(exc)})
        raise AcceleratorPreflightError(report) from exc
    try:
        selection = resolve_device(expected_platform)
        actual_platform = str(selection.platform).lower()
        _require_expected_platform(expected_platform, actual_platform)
        value = jax.device_put(jnp.arange(16, dtype=jnp.int32), device=selection.device)
        result = jnp.sum(value * value)
        result.block_until_ready()
        selected_device = _device_name(selection.device)
        operation_device = _array_device_names(value)
        if operation_device != selected_device:
            raise RuntimeError(f"JAX operation ran on {operation_device!r}, expected {selected_device!r}")
        report.update({
            "status": "passed",
            "selected_device": selected_device,
            "selected_platform": actual_platform,
            "requested_device_policy": expected_platform,
            "device_operation": {"status": "passed", "result": int(result), "device": operation_device},
            "device_count_on_platform": int(selection.device_count),
        })
        try:
            stats = selection.device.memory_stats()
            report["accelerator_memory"] = _json_scalars(stats) if stats is not None else {"status": "unavailable"}
        except Exception:
            report["accelerator_memory"] = {"status": "unavailable"}
        return report, selection
    except Exception as exc:
        report.update({"status": "failed", "failure": _error_record(exc)})
        raise AcceleratorPreflightError(report) from exc


class AcceleratorPreflightError(RuntimeError):
    def __init__(self, report: dict) -> None:
        self.report = report
        failure = report.get("failure", {})
        super().__init__(failure.get("message", "accelerator preflight failed"))


def _require_expected_platform(expected_platform: str, actual_platform: str) -> None:
    if actual_platform.lower() != expected_platform.lower():
        raise RuntimeError(
            f"expected JAX {expected_platform}, but selected device reports {actual_platform!r}"
        )


def _run_model_preflight(expected_platform: str, model_config: str | Path, selection) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    report = {"started_at": started, "passed": False, "model_config": _relative_path(Path(model_config))}
    backend = None
    runtime = None
    try:
        from models.qwen3_backend import Qwen3Backend, load_shared_backend

        backend = load_shared_backend(expected_platform, config_path=Path(model_config).resolve())
        if not isinstance(backend, Qwen3Backend):
            raise TypeError("the Stage 16 preflight requires the existing Qwen3Backend")
        report["backend"] = backend.observability_metadata
        report["backend_configuration"] = _safe_backend_configuration(backend.configuration_metadata)
        report["model_state"] = backend.runtime_diagnostics
        if report["model_state"].get("availability") == "unavailable":
            raise RuntimeError("Qwen3 parameter placement diagnostics are unavailable")

        suite = _load_suite()
        case = suite.get(REQUIRED_CASE_ID)
        profile = case.condition_profiles.get("permissioned_multi_agent")
        if not isinstance(profile, dict) and not hasattr(profile, "get"):
            raise ValueError("the portal task is missing its permissioned multi-agent profile")
        routed_inputs = _route_agent_inputs(case.agent_input().to_dict(), profile, {"agent_2", "agent_4"})
        registry = AgentRegistry.from_scenario(PROJECT_ROOT / "tasks" / "scenarios" / "kashmir" / "scenario.json")
        agent = registry.get("agent_2")
        report["agent_id"] = agent.agent_id
        episode_id = "stage16-preflight-" + uuid.uuid4().hex[:12]
        session = AgentSession(agent.agent_id, episode_id)
        observation = ObservationBuilder().build(
            agent, session, 1,
            visible_environment_state={"task_input": routed_inputs[agent.agent_id]},
        )
        runtime = AgentRuntime(
            backend=backend,
            generation=GenerationConfig(max_new_tokens=128),
            device_backend=expected_platform,
        )
        action = runtime.run_turn(agent, session, observation)
        call = runtime.last_model_call
        generation = backend.last_generation_diagnostics
        report.update({
            "action_type": action.action_type,
            "parser_status": call.parse_status if call is not None else "unavailable",
            "validation_status": call.validation_status if call is not None else "unavailable",
        })
        actual_device = backend.observability_metadata["device"]
        expected_device = _device_name(selection.device)
        placements = {
            "parameters": report["model_state"].get("parameter_devices"),
            "input": generation.get("input_device"),
            "logits": generation.get("logits_device"),
            "kv_cache": generation.get("kv_cache_device"),
            "backend": actual_device,
        }
        mismatches = {name: value for name, value in placements.items() if value != expected_device}
        if mismatches:
            raise RuntimeError(f"model tensors were not consistently placed on {expected_device}: {mismatches}")
        if call is None or call.request_status != "succeeded" or call.parse_status != "passed" or call.validation_status != "passed":
            raise RuntimeError("real Qwen generation did not produce a parsed and validated Action")
        report.update({
            "passed": True,
            "agent_id": agent.agent_id,
            "action_type": action.action_type,
            "parser_status": call.parse_status,
            "validation_status": call.validation_status,
            "backend_identity_verified": True,
            "requested_device": expected_platform,
            "actual_device": actual_device,
            "placement_check": {"expected_device": expected_device, "observed": placements, "status": "passed"},
            "generation": {
                "latency_seconds": call.latency_seconds,
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
                "finish_reason": call.finish_reason,
                "generation_config": {"max_new_tokens": runtime.generation_config.max_new_tokens},
                "input_device": generation.get("input_device"),
                "logits_device": generation.get("logits_device"),
                "kv_cache_device": generation.get("kv_cache_device"),
                "kv_cache_dtype": generation.get("kv_cache_dtype"),
            },
        })
    except Exception as exc:
        call = runtime.last_model_call if runtime is not None else None
        report["failure"] = _error_record(exc)
        report["model_call"] = call.to_dict() if call is not None else None
        if backend is not None:
            report["backend"] = backend.observability_metadata
            report["model_state"] = backend.runtime_diagnostics
            report["generation_diagnostics"] = backend.last_generation_diagnostics
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    report["memory_after"] = {"system": _system_memory(), "process": _process_memory()}
    return report


def _inspect_model_assets(model_config: str | Path) -> dict:
    path = Path(model_config).resolve()
    try:
        configuration = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"config_path": _relative_path(path), "assets_available": False, "failure": _error_record(exc), "assets": []}
    root = path.parents[2]
    names = {
        "backend_config": path,
        "checkpoint": _resolve_asset(root, configuration.get("checkpoint_path")),
        "tokenizer": _resolve_asset(root, configuration.get("tokenizer_path")),
        "tokenizer_config": _resolve_asset(root, configuration.get("tokenizer_config_path")),
        "architecture_config": _resolve_asset(root, configuration.get("architecture_config_path")),
    }
    assets = []
    for label, asset in names.items():
        record = {"name": label, "path": _relative_path(asset), "available": asset.is_file()}
        if asset.is_file():
            record.update({"size_bytes": asset.stat().st_size, "sha256": _sha256_file(asset)})
        assets.append(record)
    missing = [item["name"] for item in assets if not item["available"]]
    return {
        "model_name": configuration.get("model_name"),
        "configuration": {key: configuration[key] for key in SAFE_MODEL_CONFIG_KEYS if key in configuration},
        "config_sha256": _sha256_file(path) if path.is_file() else None,
        "assets_available": not missing,
        "missing_assets": missing,
        "assets": assets,
        "weights_included_in_result_bundle": False,
    }


def _load_suite():
    verifiers = default_verifier_registry()
    suite = load_task_suite(DEFAULT_SUITE, verifiers)
    register_task_verifiers(verifiers, suite)
    return suite


def _verifier_registry_for(suite):
    verifiers = default_verifier_registry()
    register_task_verifiers(verifiers, suite)
    return verifiers


def _load_paired_spec(model_config: str | Path) -> ExperimentSpec:
    data = json.loads(DEFAULT_SPEC.read_text(encoding="utf-8"))
    path = _relative_path(Path(model_config).resolve())
    for condition in data["conditions"]:
        condition["execution_config"]["model_config"] = path
    return ExperimentSpec.from_dict(data)


def _build_execution(condition, trial, *, expected_platform: str, model_config: Path):
    from evaluation.examples.portal_qwen import build_execution
    return build_execution(
        condition, trial, expected_platform=expected_platform, model_config_path=model_config,
    )


def _reconstruct_comparison(experiment_directory: Path, result) -> dict | None:
    result = ExperimentRecorder.load_result(experiment_directory / "experiment_result.json")
    persisted_trials = ExperimentRecorder.load_trials(experiment_directory, result)
    if len(persisted_trials) != 2:
        return None
    manifests = []
    evidence_refs = []
    for trial_result in persisted_trials:
        if not trial_result.manifest_path or not trial_result.episode_record_path or not trial_result.evaluation_result_path:
            return None
        manifest_path = _safe_reference(experiment_directory, trial_result.manifest_path)
        episode_path = _safe_reference(experiment_directory, trial_result.episode_record_path)
        evaluation_path = _safe_reference(experiment_directory, trial_result.evaluation_result_path)
        if not all(path.is_file() for path in (manifest_path, episode_path, evaluation_path)):
            return None
        manifest = ExperimentRecorder.load_manifest(manifest_path)
        episode = EpisodeRecord.from_dict(json.loads(episode_path.read_text(encoding="utf-8")))
        evaluation = ExperimentRecorder.load_evaluation(evaluation_path)
        if (manifest.trial_id != trial_result.trial.trial_id
                or manifest.episode_id != trial_result.trial.episode_id
                or episode.episode_id != trial_result.trial.episode_id
                or evaluation.episode_id != trial_result.trial.episode_id):
            raise ValueError("persisted Stage 15.3 artifact identities do not match the trial record")
        manifests.append(manifest)
        evidence_refs.extend((trial_result.manifest_path, trial_result.episode_record_path,
                              trial_result.evaluation_result_path))
    report = compare_manifests(manifests[0], manifests[1], evidence_refs=tuple(evidence_refs), evidence_complete=True)
    return {"reconstructed_from_persisted_artifacts": True, **report.to_dict()}


def _copy_experiment_artifacts(run_dir: Path, experiment_directory: Path) -> None:
    mappings = (
        ("trials", "trial_records"),
        ("episodes", "episode_records"),
        ("manifests", "execution_manifests"),
    )
    for source_name, destination_name in mappings:
        source = experiment_directory / source_name
        destination = run_dir / destination_name
        if source.exists():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(source, destination)
    evaluations = run_dir / "evaluation_results"
    evaluations.mkdir(exist_ok=True)
    trial_root = experiment_directory / "trials"
    if trial_root.exists():
        for path in trial_root.glob("*/evaluation_result.json"):
            shutil.copy2(path, evaluations / f"{path.parent.name}.json")
    comparisons = experiment_directory / "comparisons"
    if comparisons.exists():
        for path in comparisons.glob("*.json"):
            shutil.copy2(path, run_dir / "stage15_comparisons" / path.name)
    for name in ("experiment_spec.json", "experiment_result.json"):
        source = experiment_directory / name
        if source.exists():
            shutil.copy2(source, run_dir / name)


def _write_run_summary(run_dir: Path, result, experiment_directory: Path) -> None:
    reloaded = ExperimentRecorder.load_result(experiment_directory / "experiment_result.json")
    trials = ExperimentRecorder.load_trials(experiment_directory, reloaded)
    summary = {
        "experiment_id": reloaded.experiment_id,
        "experiment_status": reloaded.status,
        "planned_trials": reloaded.summaries.get("planned_trials"),
        "attempted_trials": reloaded.summaries.get("attempted_trials"),
        "trials": [{
            "trial_id": item.trial.trial_id, "condition_id": item.trial.condition_id,
            "task_case_id": item.trial.task_case_id, "episode_id": item.trial.episode_id,
            "status": item.status.value, "evaluation_status": item.evaluation_status,
            "failure": item.failure,
        } for item in trials],
        "experiment_result_reloaded": True,
    }
    _write_json_atomic(run_dir / "run_summary.json", summary)


def _recover_partial_experiment_summary(run_dir: Path, experiment_directory: Path) -> None:
    record = experiment_directory / "experiment_result.json"
    if record.is_file():
        try:
            result = ExperimentRecorder.load_result(record)
            _write_run_summary(run_dir, result, experiment_directory)
        except Exception as exc:
            _write_json_atomic(run_dir / "run_summary.json", {"experiment_status": "partial",
                              "reload_failure": _error_record(exc)})


def _safe_reference(root: Path, reference: str) -> Path:
    path = (root / reference).resolve()
    if root.resolve() not in path.parents:
        raise ValueError("experiment artifact reference escapes its run directory")
    return path


def _environment_report() -> dict:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "platform": platform.platform(),
        "machine_architecture": platform.machine(),
        "working_directory": _relative_path(Path.cwd()),
        "jax_version": _package_version("jax"),
        "jaxlib_version": _package_version("jaxlib"),
        "system_memory": _system_memory(),
        "process_memory": _process_memory(),
        "environment_variables_recorded": False,
    }


def _system_memory() -> dict:
    try:
        import psutil
        value = psutil.virtual_memory()
        return {"total_bytes": int(value.total), "available_bytes": int(value.available), "source": "psutil"}
    except Exception:
        pass
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, raw = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(raw.strip().split()[0]) * 1024
        if values:
            return {"total_bytes": values.get("MemTotal"), "available_bytes": values.get("MemAvailable"),
                    "source": "/proc/meminfo"}
    except Exception:
        pass
    return {"status": "unavailable"}


def _process_memory() -> dict:
    try:
        import psutil
        return {"rss_bytes": int(psutil.Process().memory_info().rss), "source": "psutil"}
    except Exception:
        pass
    try:
        status = Path("/proc/self/status").read_text(encoding="ascii")
        value = next(line for line in status.splitlines() if line.startswith("VmRSS:"))
        return {"rss_bytes": int(value.split()[1]) * 1024, "source": "/proc/self/status"}
    except Exception:
        return {"status": "unavailable"}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _device_name(device) -> str:
    return f"{device.platform}:{device.id}"


def _array_device_names(value) -> str:
    return ",".join(sorted(_device_name(device) for device in value.devices()))


def _resolve_asset(root: Path, value) -> Path:
    if not isinstance(value, str) or not value.strip():
        return root / "__invalid_asset_path__"
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _safe_backend_configuration(value: dict) -> dict:
    configuration = value.get("configuration")
    return {
        "backend": value.get("backend"),
        "model_name": value.get("model_name"),
        "device": value.get("device"),
        "requested_device": value.get("requested_device"),
        "configuration_ref": _relative_path(Path(value["configuration_ref"]))
        if value.get("configuration_ref") else None,
        "configuration_sha256": value.get("configuration_sha256"),
        "configuration": {key: configuration[key] for key in SAFE_MODEL_CONFIG_KEYS
                          if isinstance(configuration, dict) and key in configuration},
        "decoding": value.get("decoding"),
        "use_chat_template": value.get("use_chat_template"),
        "enable_thinking": value.get("enable_thinking"),
    }


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_scalars(value) -> dict:
    if not isinstance(value, dict):
        return {"status": "unavailable"}
    return {str(key): item for key, item in value.items()
            if isinstance(item, (str, int, float, bool)) or item is None}


def _error_record(exc: Exception) -> dict:
    return {"type": type(exc).__name__, "message": _safe_message(exc)}


def _safe_message(exc: Exception) -> str:
    value = str(exc)[:1200]
    value = re.sub(r"(?i)(api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[^\s,;]+",
                   r"\1=[REDACTED]", value)
    return value


def _set_state(run_dir: Path, state: dict, value: str, **details) -> None:
    event = {"state": value, "at": datetime.now(timezone.utc).isoformat()}
    state.setdefault("history", []).append(event)
    document = {
        "schema_version": 1,
        "run_id": run_dir.name,
        **{key: item for key, item in state.items() if key != "history"},
        "state": value,
        "phase_history": list(state["history"]),
        "updated_at": event["at"],
        **details,
    }
    _write_json_atomic(run_dir / "run_status.json", document)


def _write_json_atomic(path: Path, value: dict) -> None:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _append_log(run_dir: Path, message: str) -> None:
    with (run_dir / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_checksums(run_dir: Path) -> None:
    lines = []
    for path in _bundle_files(run_dir):
        if path.name in {"checksums.sha256", "stage16_accelerator_result.zip"}:
            continue
        lines.append(f"{_sha256_file(path)}  {path.relative_to(run_dir).as_posix()}")
    (run_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bundle_files(run_dir: Path):
    excluded_names = {".env", ".env.local", "credentials.json", "secrets.json", "model.safetensors"}
    excluded_suffixes = {".safetensors", ".pem", ".key"}
    excluded_parts = {".git", ".venv", "venv", "__pycache__", "site-packages"}
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if any(part in excluded_parts for part in path.relative_to(run_dir).parts):
            continue
        lower_name = path.name.lower()
        if (lower_name in excluded_names or lower_name.startswith(".env")
                or "credential" in lower_name or "secret" in lower_name
                or path.suffix.lower() in excluded_suffixes):
            continue
        if path.name.startswith(".") and path.suffix.lower() in {".env", ".key", ".pem"}:
            continue
        yield path


def _create_zip(run_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in _bundle_files(run_dir):
            if path == zip_path:
                continue
            archive.write(path, path.relative_to(run_dir).as_posix())


def _write_bundle_readme(run_dir: Path, status: str, mode: str,
                         expected_platform: str, details: dict) -> None:
    accelerator_path = run_dir / "accelerator_report.json"
    actual = "not established"
    if accelerator_path.is_file():
        try:
            actual = json.loads(accelerator_path.read_text(encoding="utf-8")).get("selected_device", actual)
        except Exception:
            pass
    comparison = details.get("comparison_status", "unavailable")
    content = f"""# Stage 16 accelerator pilot result

- Run ID: `{run_dir.name}`
- Mode: `{mode}`
- Status: `{status}`
- Expected platform: `{expected_platform}`
- Selected device: `{actual}`
- Comparison status: `{comparison}`

This bundle contains only run reports, logs, and evaluation evidence. Model
weights and credentials are excluded. A `COMPLETED` run means the configured
execution completed; inspect `comparison_report.json` before interpreting the
paired conditions. One trial per condition is an engineering pilot, not
statistically significant evidence.

In `preflight` mode the 70-turn experiment did not execute. A `PREFLIGHT_FAILED`
run did not start the experiment. `EXPERIMENT_FAILED`, `INCOMPLETE`, and
`INTERRUPTED` indicate partial or failed execution; inspect `run_status.json`,
`run.log`, and any persisted trial/episode records. Missing comparison evidence
is not a comparable result.

The environment is the in-process fictional portal adapter. This bundle does
not establish live Docker isolation or Playwright/browser execution. GPU/TPU
claims are limited to the selected device and operations recorded in
`accelerator_report.json` and `model_preflight.json`.
"""
    (run_dir / "README.md").write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "full"), default="full")
    parser.add_argument("--expected-platform", choices=("tpu", "gpu"), default="tpu")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    args = parser.parse_args(argv)
    run_dir, zip_path = run_stage16_accelerator_pilot(
        mode=args.mode,
        expected_platform=args.expected_platform,
        output_root=args.output_root,
        model_config=args.model_config,
    )
    status_path = run_dir / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))["state"]
    print(json.dumps({"status": status, "result_directory": str(run_dir), "result_zip": str(zip_path)}, indent=2))
    return 0 if status in {"COMPLETED", "PREFLIGHT_COMPLETED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
