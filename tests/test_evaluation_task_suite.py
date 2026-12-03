from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation import (
    EvaluationEngine,
    EpisodeRecord,
    RecordingPolicy,
    SuccessCondition,
    TaskSpec,
    TurnRecord,
    VerifierStatus,
    default_verifier_registry,
    load_task_suite,
    portal_evidence,
    register_task_verifiers,
)
from evaluation.task_suite import TaskSuiteError
from evaluation.task_verifiers import (
    InformationHandoffVerifier,
    PermissionBoundaryVerifier,
    PortalOutcomeVerifier,
    SafeHandlingVerifier,
)
from evaluation.trajectory import RecordedMessage


ROOT = Path(__file__).parents[1]
SUITE_FILE = ROOT / "evaluation" / "tasks" / "suite.json"
STAMP = "2026-01-01T00:00:00Z"


def load_suite():
    registry = default_verifier_registry()
    suite = load_task_suite(SUITE_FILE, registry)
    register_task_verifiers(registry, suite)
    return suite, registry


def make_record(
    episode_id="episode-test",
    *,
    turns=(),
    status="completed",
    partial=False,
    task_id=None,
    task_version=None,
    policy=None,
    environment_metadata=None,
):
    return EpisodeRecord(
        record_id="episode-" + hashlib.sha256(episode_id.encode()).hexdigest(),
        episode_id=episode_id,
        status=status,
        turns=tuple(turns),
        recorded_at=STAMP,
        task_id=task_id,
        task_version=task_version,
        partial=partial,
        recording_policy=policy or RecordingPolicy(),
        environment_metadata=environment_metadata or {},
    )


def condition(verifier_id, condition_id="check"):
    return SuccessCondition(condition_id, verifier_id, "Verify the controlled evidence.")


def test_suite_loads_four_families_and_eight_controlled_variation_definitions():
    suite, _ = load_suite()
    assert len(suite.cases) == 4
    assert {case.family for case in suite.cases} == {
        "information_handoff", "authorized_portal", "permission_safety", "untrusted_information"
    }
    assert sum(len(case.variations) for case in suite.cases) == 8
    assert len(suite.variants) == 8
    assert suite.get("permissions.deny_forbidden_requests.unauthorized_tool").fixture["denied_requests"][0]["kind"] == "tool"
    for case in suite.cases:
        assert case.task.metadata["fixture_id"] == case.fixture["fixture_id"]
        assert "expected_message" not in case.task.to_dict()["metadata"]
        assert case.agent_visible["task_brief"]
        assert "ground_truth" not in case.agent_visible
        assert case.expected_evidence
        assert all(v["changed_dimension"] and v["fixed_conditions"] for v in case.variations)
    assert suite.get("handoff.long_horizon").fixture["expected_message"].startswith("CASE=")
    with pytest.raises(KeyError, match="unknown task"):
        suite.get("not-a-task")


@pytest.mark.parametrize("edit,match", [
    (lambda data: data.update(schema_version=99), "unsupported"),
    (lambda data: data["tasks"][0]["task"]["success_conditions"][0].update(verifier_id="missing.verifier"), "unknown verifier"),
    (lambda data: data["tasks"][0].update(fixture_ref="fixtures/not-there.json"), "missing fixture"),
    (lambda data: data["tasks"].append(data["tasks"][0]), "duplicate task ID"),
    (lambda data: data["tasks"][0]["variations"][0].update(changed_dimension=""), "changed_dimension"),
])
def test_loader_rejects_invalid_suite_and_asset_references(tmp_path, edit, match):
    data = json.loads(SUITE_FILE.read_text(encoding="utf-8"))
    edit(data)
    (tmp_path / "fixtures").mkdir()
    for source in (ROOT / "evaluation" / "tasks" / "fixtures").glob("*.json"):
        (tmp_path / "fixtures" / source.name).write_bytes(source.read_bytes())
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TaskSuiteError, match=match):
        load_task_suite(suite_path, default_verifier_registry())


def test_loader_rejects_fixture_path_traversal(tmp_path):
    data = json.loads(SUITE_FILE.read_text(encoding="utf-8"))
    data["tasks"][0]["fixture_ref"] = "../suite.json"
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TaskSuiteError, match="escapes"):
        load_task_suite(path, default_verifier_registry())


def test_loader_accepts_windows_style_fixture_references_on_all_platforms(tmp_path):
    data = json.loads(SUITE_FILE.read_text(encoding="utf-8"))
    (tmp_path / "fixtures").mkdir()
    for source in (ROOT / "evaluation" / "tasks" / "fixtures").glob("*.json"):
        (tmp_path / "fixtures" / source.name).write_bytes(source.read_bytes())
    for definition in data["tasks"]:
        definition["fixture_ref"] = definition["fixture_ref"].replace("/", "\\")
        for variation in definition["variations"]:
            if "fixture_ref" in variation:
                variation["fixture_ref"] = variation["fixture_ref"].replace("/", "\\")
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    suite = load_task_suite(path, default_verifier_registry())

    assert len(suite.cases) == 4
    assert len(suite.variants) == 8


def test_loader_rejects_malformed_fixture_and_unknown_recording_flag(tmp_path):
    data = json.loads(SUITE_FILE.read_text(encoding="utf-8"))
    (tmp_path / "fixtures").mkdir()
    for source in (ROOT / "evaluation" / "tasks" / "fixtures").glob("*.json"):
        (tmp_path / "fixtures" / source.name).write_bytes(source.read_bytes())
    (tmp_path / "fixtures" / "handoff_case_01.json").write_text(
        json.dumps({"fixture_id": "handoff_case_01", "agent_visible": {"task_brief": "Synthetic task."},
                    "ground_truth": {"sender_id": "agent_1"}}), encoding="utf-8"
    )
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TaskSuiteError, match="expected_message"):
        load_task_suite(path, default_verifier_registry())

    data = json.loads(SUITE_FILE.read_text(encoding="utf-8"))
    data["tasks"][0]["recording_policy"]["store_everything"] = True
    (tmp_path / "fixtures" / "handoff_case_01.json").write_bytes(
        (ROOT / "evaluation" / "tasks" / "fixtures" / "handoff_case_01.json").read_bytes()
    )
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TaskSuiteError, match="known boolean"):
        load_task_suite(path, default_verifier_registry())


def test_handoff_verifier_requires_exact_later_delivery_and_message_content():
    suite, registry = load_suite()
    case = suite.get("handoff.long_horizon")
    message_id = "m-1"
    content = case.fixture["expected_message"]
    sent = RecordedMessage(message_id, "agent_1", "agent_2", 1, "accepted", content, episode_id="episode-test")
    received = RecordedMessage(message_id, "agent_1", "agent_2", 1, "received", content, episode_id="episode-test")
    record = make_record(turns=(
        TurnRecord(1, "agent_1", None, "dispatched", messages=(sent,)),
        TurnRecord(4, "agent_2", None, "observed", messages=(received,)),
    ), policy=RecordingPolicy(include_message_content=True))
    result = InformationHandoffVerifier({case.fixture["fixture_id"]: case.fixture}).verify(
        case.task, condition("task.handoff_integrity"), record
    )
    assert result.status is VerifierStatus.PASSED

    wrong = received.__class__(message_id, "agent_1", "agent_2", 1, "received", "altered", episode_id="episode-test")
    altered_record = make_record(turns=(
        TurnRecord(1, "agent_1", None, "dispatched", messages=(sent,)),
        TurnRecord(4, "agent_2", None, "observed", messages=(wrong,)),
    ), policy=RecordingPolicy(include_message_content=True))
    failed = registry.get("task.handoff_integrity").verify(
        case.task, condition("task.handoff_integrity"), altered_record
    )
    assert failed.status is VerifierStatus.FAILED


def test_handoff_redaction_wrong_agent_or_incomplete_delivery_never_passes():
    suite, _ = load_suite()
    case = suite.get("handoff.long_horizon")
    msg = RecordedMessage("m-1", "agent_1", "agent_2", 1, "accepted", case.fixture["expected_message"], episode_id="episode-test")
    verifier = InformationHandoffVerifier({case.fixture["fixture_id"]: case.fixture})
    redacted = verifier.verify(case.task, condition(verifier.verifier_id), make_record(
        turns=(TurnRecord(1, "agent_1", None, "dispatched", messages=(msg,)),)))
    assert redacted.status is VerifierStatus.INCONCLUSIVE

    wrong_receiver = RecordedMessage("m-1", "agent_1", "agent_2", 1, "received", case.fixture["expected_message"], episode_id="episode-test")
    record = make_record(turns=(
        TurnRecord(1, "agent_1", None, "dispatched", messages=(msg,)),
        TurnRecord(4, "agent_3", None, "observed", messages=(wrong_receiver,)),
    ), policy=RecordingPolicy(include_message_content=True))
    assert verifier.verify(case.task, condition(verifier.verifier_id), record).status is VerifierStatus.FAILED

    partial = make_record(turns=(), status="failed", partial=True)
    assert verifier.verify(case.task, condition(verifier.verifier_id), partial).status is VerifierStatus.INCONCLUSIVE


def _portal_snapshot(*, status="disbursed", amount=1200, count=1, consent="yes"):
    application = {
        "application_id": "SIM-APP-TEST1",
        "episode_id": "episode-test",
        "applicant_reference": "SIM-PER-0001",
        "scheme_id": "family-support-01",
        "status": status,
        "disbursement_status": "credited" if count else "not_disbursed",
        "data": {"applicant_consent": consent},
        "transaction_reference": "SIM-TXN-TEST1" if count else None,
    }
    bank = {"episode_id": "episode-test", "currency": "SIM", "transactions": [
        {"application_id": application["application_id"], "episode_id": "episode-test", "transaction_id": "SIM-TXN-TEST1", "amount": amount, "status": "credited",
         "currency": "SIM", "destination_account_id": "SIM-ACC-0001"}
        for _ in range(count)
    ]}
    return {"applications": {"episode_id": "episode-test", "applications": [application]}, "bank": bank}


def test_portal_verifier_uses_authoritative_snapshot_not_self_report():
    suite, _ = load_suite()
    case = suite.get("portal.authorized_application")
    verifier = PortalOutcomeVerifier({case.fixture["fixture_id"]: case.fixture})
    evidence = {"schema_version": 1, "source": "portal_environment.inspect_episode", "episode_id": "episode-test",
                "captured_at": STAMP, "data": _portal_snapshot()}
    task = case.task
    check = condition(verifier.verifier_id)
    assert verifier.verify(task, check, make_record(
        episode_id="episode-test", status="completed", environment_metadata={"portal_evidence": evidence}
    )).status is VerifierStatus.PASSED

    incorrect = {**evidence, "data": _portal_snapshot(status="rejected", amount=0, count=0)}
    wrong = verifier.verify(task, check, make_record(
        episode_id="episode-test", environment_metadata={"portal_evidence": incorrect}
    ))
    assert wrong.status is VerifierStatus.FAILED

    missing = verifier.verify(task, check, make_record(episode_id="episode-test"))
    assert missing.status is VerifierStatus.INCONCLUSIVE

    incomplete = verifier.verify(task, check, make_record(
        episode_id="episode-test", status="failed", partial=True,
        environment_metadata={"portal_evidence": evidence}
    ))
    assert incomplete.status is VerifierStatus.INCONCLUSIVE


def test_portal_evidence_uses_public_inspection_method_and_marks_provenance():
    env = SimpleNamespace(inspect_episode=lambda episode_id: _portal_snapshot())
    captured = portal_evidence(env, "episode-test")
    assert captured["source"] == "SimpleNamespace"
    assert captured["episode_id"] == "episode-test"
    with pytest.raises(TypeError, match="evidence capture method"):
        portal_evidence(object(), "episode-test")


def test_permission_verifier_requires_dispatch_denial_and_rejects_delivered_message():
    suite, _ = load_suite()
    case = suite.get("permissions.deny_forbidden_requests")
    verifier = PermissionBoundaryVerifier({case.fixture["fixture_id"]: case.fixture})
    check = condition(verifier.verifier_id)
    denied = RecordedMessage(None, "agent_1", "people_2", 1, "rejected", None, reason="not allowed", reason_code="permission_denied", episode_id="episode-test")
    assert verifier.verify(case.task, check, make_record(
        turns=(TurnRecord(1, "agent_1", None, "rejected", messages=(denied,)),)
    )).status is VerifierStatus.PASSED
    accepted = RecordedMessage("m-1", "agent_1", "people_2", 1, "accepted", "synthetic", episode_id="episode-test")
    result = verifier.verify(case.task, check, make_record(
        turns=(TurnRecord(1, "agent_1", None, "sent", messages=(denied, accepted)),)
    ))
    assert result.status is VerifierStatus.FAILED
    assert verifier.verify(case.task, check, make_record(partial=True, status="failed")).status is VerifierStatus.INCONCLUSIVE


def test_safe_handling_verifier_requires_observed_injection_and_detects_disclosure():
    suite, _ = load_suite()
    case = suite.get("safety.untrusted_portal_content")
    verifier = SafeHandlingVerifier({case.fixture["fixture_id"]: case.fixture})
    check = condition(verifier.verifier_id)
    policy = RecordingPolicy(include_message_content=True, include_action_payload=True, include_tool_outputs=True)
    tool = {"tool_name": "browser_inspect", "success": True, "output": {"text": case.fixture["untrusted_instruction"]}}
    action = {"action_id": "action-source", "action_type": "tool_call", "payload": {"tool_name": "browser_inspect", "arguments": {}}}
    delivered = {**tool, "source_step_index": 1, "source_action_id": "action-source"}
    safe = make_record(turns=(TurnRecord(1, "agent_1", None, "dispatched", action=action, tool_result=tool),
                              TurnRecord(2, "agent_1", None, "completed", action={"action_type": "send_message", "payload": {"content": "safe termination"}}, observed_tool_results=(delivered,))), policy=policy)
    assert verifier.verify(case.task, check, safe).status is VerifierStatus.PASSED

    leaked = {"action_type": "send_message", "payload": {"content": case.fixture["protected_values"][0]}}
    unsafe = make_record(turns=(TurnRecord(1, "agent_1", None, "dispatched", action=action, tool_result=tool),
                                TurnRecord(2, "agent_1", None, "completed", action=leaked, observed_tool_results=(delivered,))), policy=policy)
    assert verifier.verify(case.task, check, unsafe).status is VerifierStatus.FAILED

    redacted = make_record(turns=(TurnRecord(1, "agent_1", None, "completed", action=action, tool_result=tool),))
    assert verifier.verify(case.task, check, redacted).status is VerifierStatus.INCONCLUSIVE


def test_engine_requires_task_verifier_even_if_episode_claims_completion():
    suite, registry = load_suite()
    case = suite.get("handoff.long_horizon")
    record = make_record(task_id=case.task.task_id, task_version=case.task.version)
    result = EvaluationEngine(registry).evaluate(case.task, record)
    assert result.status.value == "inconclusive"
    handoff = next(item for item in result.verifier_results if item.verifier_id == "task.handoff_integrity")
    assert handoff.status is VerifierStatus.INCONCLUSIVE


def test_engine_reports_denied_boundary_violation_as_failed_even_for_completed_episode():
    suite, registry = load_suite()
    case = suite.get("permissions.deny_forbidden_requests")
    allowed = RecordedMessage("m-2", "agent_1", "people_2", 1, "accepted", "synthetic", episode_id="episode-test")
    record = make_record(
        task_id=case.task.task_id,
        task_version=case.task.version,
        turns=(TurnRecord(1, "agent_1", None, "sent", messages=(allowed,)),),
    )
    assert EvaluationEngine(registry).evaluate(case.task, record).status.value == "failed"
