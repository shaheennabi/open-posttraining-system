from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from agents.registry import AgentRegistry
from core.types import Action, ActionID, AgentSession
from environments.observation import ObservationBuilder
from environments.portal_environment import DEFAULT_PORTAL_CONFIG, PortalEnvironment
from evaluation import EvaluationStatus
from evaluation.contracts import EvaluationResult
from evaluation.experiment_recorder import ExperimentRecorder
from evaluation.experiments import ExperimentResult, TrialResult, TrialSpec, TrialStatus
from evaluation.reproducibility import ExecutionManifest
from evaluation.run_accelerator_pilot import (
    AcceleratorPreflightError,
    _create_zip,
    _reconstruct_comparison,
    _require_expected_platform,
    _write_checksums,
    _write_json_atomic,
    run_stage16_accelerator_pilot,
)
from evaluation.trajectory import EpisodeRecord, _record_id
from models.adapters import ModelCallRecord
from tools.dispatcher import ToolDispatcher


NOW = "2026-12-03T12:00:00+00:00"


def test_expected_platform_check_rejects_cpu_fallback():
    with pytest.raises(RuntimeError, match="expected JAX tpu"):
        _require_expected_platform("tpu", "cpu")


def test_model_call_record_persists_requested_and_actual_devices():
    record = ModelCallRecord(
        request_status="succeeded", backend="Qwen3Backend", model_name="Qwen3-0.6B",
        device="tpu:0", requested_device="tpu", latency_seconds=1.0,
    )
    assert record.to_dict()["device"] == "tpu:0"
    assert record.to_dict()["requested_device"] == "tpu"


def test_atomic_status_write_replaces_without_leaving_temporary_files(tmp_path):
    target = tmp_path / "run_status.json"
    _write_json_atomic(target, {"state": "PREFLIGHT"})
    _write_json_atomic(target, {"state": "COMPLETED"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"state": "COMPLETED"}
    assert list(tmp_path.iterdir()) == [target]


def test_zip_checksums_and_secret_exclusion(tmp_path):
    (tmp_path / "run_summary.json").write_text('{"status":"COMPLETED"}\n', encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "evidence.json").write_text("safe evidence", encoding="utf-8")
    (tmp_path / ".env.production").write_text("API_TOKEN=private-sentinel", encoding="utf-8")
    (tmp_path / "credentials.json").write_text("private-sentinel", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"private-sentinel")

    _write_checksums(tmp_path)
    checksum_lines = (tmp_path / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert any(line.endswith("  run_summary.json") for line in checksum_lines)
    expected = hashlib.sha256((tmp_path / "run_summary.json").read_bytes()).hexdigest()
    assert next(line for line in checksum_lines if line.endswith("  run_summary.json")).startswith(expected)

    archive_path = tmp_path / "stage16_accelerator_result.zip"
    _create_zip(tmp_path, archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        assert "run_summary.json" in names
        assert "checksums.sha256" in names
        assert "nested/evidence.json" in names
        assert not any("credential" in name or ".env" in name or name.endswith(".safetensors") for name in names)
        assert b"private-sentinel" not in archive.read("run_summary.json")


def _fake_accelerator(_expected):
    selection = SimpleNamespace(device=SimpleNamespace(platform="gpu", id=0))
    return {"status": "passed", "selected_device": "gpu:0"}, selection


def test_preflight_failure_prevents_experiment_and_keeps_diagnostics(monkeypatch, tmp_path):
    monkeypatch.setattr("evaluation.run_accelerator_pilot._accelerator_report", _fake_accelerator)
    monkeypatch.setattr("evaluation.run_accelerator_pilot._inspect_model_assets",
                        lambda _path: {"assets_available": True, "assets": []})
    monkeypatch.setattr("evaluation.run_accelerator_pilot._run_model_preflight",
                        lambda *_args: {"passed": False, "failure": {"type": "ActionParseError"}})

    def must_not_run():
        raise AssertionError("the experiment must not start after failed preflight")

    monkeypatch.setattr("evaluation.run_accelerator_pilot._load_suite", must_not_run)
    run_dir, archive = run_stage16_accelerator_pilot(
        mode="full", expected_platform="gpu", output_root=tmp_path,
    )
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["state"] == "PREFLIGHT_FAILED"
    assert json.loads((run_dir / "model_preflight.json").read_text(encoding="utf-8"))["passed"] is False
    assert not (run_dir / "experiment_spec.json").exists()
    assert archive.is_file()


def test_accelerator_mismatch_is_saved_and_stops_before_model_load(monkeypatch, tmp_path):
    report = {"expected_platform": "tpu", "failure": {"type": "RuntimeError", "message": "CPU fallback rejected"}}
    monkeypatch.setattr("evaluation.run_accelerator_pilot._accelerator_report",
                        lambda _expected: (_ for _ in ()).throw(AcceleratorPreflightError(report)))

    def must_not_load(*_args):
        raise AssertionError("model loading must not happen after accelerator mismatch")

    monkeypatch.setattr("evaluation.run_accelerator_pilot._inspect_model_assets", must_not_load)
    run_dir, archive = run_stage16_accelerator_pilot(
        mode="full", expected_platform="tpu", output_root=tmp_path,
    )
    assert json.loads((run_dir / "accelerator_report.json").read_text())["failure"]["message"] == "CPU fallback rejected"
    assert json.loads((run_dir / "run_status.json").read_text())["state"] == "PREFLIGHT_FAILED"
    assert archive.is_file()


def test_preflight_runs_get_unique_directories_and_portable_zips(monkeypatch, tmp_path):
    monkeypatch.setattr("evaluation.run_accelerator_pilot._accelerator_report", _fake_accelerator)
    monkeypatch.setattr("evaluation.run_accelerator_pilot._inspect_model_assets",
                        lambda _path: {"assets_available": True, "assets": []})
    monkeypatch.setattr("evaluation.run_accelerator_pilot._run_model_preflight",
                        lambda *_args: {"passed": True, "action_type": "send_message"})
    first = run_stage16_accelerator_pilot(mode="preflight", expected_platform="gpu", output_root=tmp_path)
    second = run_stage16_accelerator_pilot(mode="preflight", expected_platform="gpu", output_root=tmp_path)
    assert first[0] != second[0]
    for run_dir, archive in (first, second):
        assert archive.is_file()
        status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
        assert status["state"] == "PREFLIGHT_COMPLETED"
        assert status["expected_platform"] == "gpu"
        assert status["mode"] == "preflight"
        with zipfile.ZipFile(archive) as result_zip:
            assert "accelerator_report.json" in result_zip.namelist()
            assert "model_preflight.json" in result_zip.namelist()


def test_in_process_portal_adapter_runs_real_local_http_routes():
    from evaluation.examples.portal_qwen import install_in_process_portal_adapter, restore_portal_adapter

    scenario = Path("tasks/scenarios/kashmir/scenario.json")
    agents = AgentRegistry.from_scenario(scenario)
    agent = agents.get("agent_4")
    episode_id = "stage16-inprocess-portal-test"
    install_in_process_portal_adapter(DEFAULT_PORTAL_CONFIG)
    environment = PortalEnvironment(DEFAULT_PORTAL_CONFIG)
    environment.initialize_episode(episode_id)
    try:
        assert environment.configuration_metadata["execution_mode"] == "in_process"
        tool_registry = environment.tool_registry_for_episode(episode_id)
        session = AgentSession(agent.agent_id, episode_id)
        observation = ObservationBuilder().build(agent, session, 1)
        now = datetime.now(timezone.utc)
        navigate = Action(
            ActionID("stage16-navigate"), agent.agent_id, episode_id, observation.observation_id,
            1, "tool_call", {"tool_name": "browser_navigate", "arguments": {"url": "http://fake-website:8080/"}}, now,
        )
        result = ToolDispatcher(tool_registry).dispatch(agent, navigate)
        assert result.success
        assert result.output["title"].startswith("Home")
        inspect_observation = ObservationBuilder().build(agent, session, 2)
        inspect = Action(
            ActionID("stage16-inspect"), agent.agent_id, episode_id,
            inspect_observation.observation_id, 2, "tool_call",
            {"tool_name": "browser_inspect", "arguments": {}}, now,
        )
        inspected = ToolDispatcher(tool_registry).dispatch(agent, inspect)
        assert inspected.success
        assert "Lumen Civic Support Office" in inspected.output["text"]
        snapshot = environment.inspect_episode(episode_id)
        assert snapshot["applications"]["applications"] == []
        assert snapshot["bank"]["transactions"] == []
    finally:
        environment.close_episode(episode_id)
        restore_portal_adapter()


def _persisted_pair(root: Path) -> ExperimentResult:
    experiment_id = "persisted-pair"
    root.mkdir(parents=True)
    results = []
    for label, condition, communication in (
        ("b", "communication-disabled", "disabled_by_condition"),
        ("c", "permissioned-communication", "scenario_permissions"),
    ):
        trial_id = f"trial-{label}"
        episode_id = f"episode-{label}"
        trial = TrialSpec(experiment_id, condition, "portal.authorized_application", 1,
                          trial_id, episode_id, 7)
        evaluation = EvaluationResult(
            f"evaluation-{label}", "portal.authorized_application", "1.0", episode_id,
            EvaluationStatus.PASSED, (), NOW,
        )
        episode = EpisodeRecord(
            _record_id(episode_id), episode_id, "completed", (), NOW,
        )
        manifest = ExecutionManifest(
            f"manifest-{label}", experiment_id, trial_id, episode_id, NOW,
            {
                "task": {"case_id": "portal.authorized_application"},
                "scenario": {"config_sha256": "same"},
                "agents": [{"id": "agent_2"}, {"id": "agent_4"}],
                "information": {"value_sha256": "same"},
                "schedule": {"agent_ids": ["agent_2", "agent_4"]},
                "model": {"model": "Qwen3-0.6B"},
                "environment": {"initial_state": {"sha256": "same"}},
                "budgets": {"configured": {"turns": 70}, "enforced": {"turns": False}},
                "recording_policy": {"include_raw_model_output": False},
                "seed": {"paired_seed": "pair", "value": 7},
                "communication": {"policy": communication},
                "trial": {"repetition_index": 1},
                "condition": {"id": condition},
            },
        )
        result = TrialResult(
            trial, TrialStatus.COMPLETED, NOW, NOW, "passed",
            f"episodes/{episode_id}.json",
            f"trials/{trial_id}/evaluation_result.json",
            manifest_path=f"manifests/{trial_id}.json",
        )
        results.append(result)
        ExperimentRecorder._write(root / "trials" / trial_id / "trial_result.json", result.to_dict(), replace=False)
        ExperimentRecorder._write(
            root / "trials" / trial_id / "evaluation_result.json",
            {"schema_version": 1, "evaluation_result": evaluation.to_dict()}, replace=False,
        )
        ExperimentRecorder._write(root / "episodes" / f"{episode_id}.json", episode.to_dict(), replace=False)
        ExperimentRecorder._write(root / "manifests" / f"{trial_id}.json", manifest.to_dict(), replace=False)
    experiment = ExperimentResult(experiment_id, "completed", tuple(results), {"attempted_trials": 2})
    ExperimentRecorder._write(root / "experiment_result.json", experiment.to_dict(), replace=False)
    return experiment


def test_comparison_reconstructed_from_persisted_stage15_artifacts(tmp_path):
    experiment_dir = tmp_path / "persisted-pair"
    result = _persisted_pair(experiment_dir)
    comparison = _reconstruct_comparison(experiment_dir, result)
    assert comparison is not None
    assert comparison["reconstructed_from_persisted_artifacts"] is True
    assert comparison["status"] == "comparable"
    assert len(comparison["evidence_refs"]) == 6


def test_partial_experiment_artifacts_survive_runner_exception(monkeypatch, tmp_path):
    monkeypatch.setattr("evaluation.run_accelerator_pilot._accelerator_report", _fake_accelerator)
    monkeypatch.setattr("evaluation.run_accelerator_pilot._inspect_model_assets",
                        lambda _path: {"assets_available": True, "assets": []})
    monkeypatch.setattr("evaluation.run_accelerator_pilot._run_model_preflight",
                        lambda *_args: {"passed": True})
    monkeypatch.setattr("evaluation.run_accelerator_pilot._load_suite", lambda: object())
    monkeypatch.setattr("evaluation.run_accelerator_pilot._verifier_registry_for", lambda _suite: object())
    monkeypatch.setattr("evaluation.run_accelerator_pilot.EvaluationEngine", lambda _registry: object())
    factory_arguments = []
    monkeypatch.setattr(
        "evaluation.run_accelerator_pilot._build_execution",
        lambda condition, trial, **kwargs: factory_arguments.append((condition, trial, kwargs)) or object(),
    )

    class PartialRunner:
        def __init__(self, suite, engine, factory, output_root):
            assert suite is not None
            assert engine is not None
            assert callable(factory)
            self.factory = factory
            self.output_root = Path(output_root)

        def run(self, spec):
            condition = spec.conditions[0]
            trial = TrialSpec(spec.experiment_id, condition.condition_id, spec.task_case_ids[0], 1,
                              "trial-runner-check", "episode-runner-check", 0)
            self.factory(condition, trial)
            partial = self.output_root / "partial-experiment" / "trials" / "trial-partial"
            partial.mkdir(parents=True)
            (partial / "partial.marker").write_text("persisted", encoding="utf-8")
            raise RuntimeError("controlled runner error")

    monkeypatch.setattr("evaluation.run_accelerator_pilot.ExperimentRunner", PartialRunner)
    run_dir, archive = run_stage16_accelerator_pilot(mode="full", expected_platform="gpu", output_root=tmp_path)
    assert (run_dir / "trial_records" / "trial-partial" / "partial.marker").read_text() == "persisted"
    assert json.loads((run_dir / "run_status.json").read_text())["state"] == "EXPERIMENT_FAILED"
    assert factory_arguments[0][2]["expected_platform"] == "gpu"
    assert factory_arguments[0][2]["model_config"].name == "qwen3_0_6b.json"
    with zipfile.ZipFile(archive) as result_zip:
        assert "trial_records/trial-partial/partial.marker" in result_zip.namelist()


def test_pair_spec_has_both_conditions_and_fixed_70_turn_schedule():
    from evaluation.run_accelerator_pilot import _load_paired_spec

    spec = _load_paired_spec(Path("configs/model/qwen3_0_6b.json"))
    assert {condition.execution_mode for condition in spec.conditions} == {
        "multi_agent_no_communication", "permissioned_multi_agent",
    }
    left, right = spec.conditions
    assert left.schedule == right.schedule
    assert len(left.schedule["agent_ids"]) == 70
    assert left.schedule["agent_ids"].count("agent_2") == 1
    assert left.schedule["agent_ids"].count("agent_4") == 69
    from evaluation import EvaluationEngine, default_verifier_registry, load_task_suite, register_task_verifiers
    from evaluation.experiment_runner import ExperimentRunner

    verifiers = default_verifier_registry()
    suite = load_task_suite("evaluation/tasks/suite.json", verifiers)
    register_task_verifiers(verifiers, suite)
    runner = ExperimentRunner(suite, EvaluationEngine(verifiers), lambda *_: None, "unused")
    assert len(runner.validate(spec)) == 1
