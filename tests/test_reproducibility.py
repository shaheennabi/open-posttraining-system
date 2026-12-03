from evaluation.reproducibility import ExecutionManifest, compare_manifests


def _manifest(trial_id, policy="disabled_by_condition", *, prompt_hash="prompt-a"):
    return ExecutionManifest(
        manifest_id=f"manifest-{trial_id}", experiment_id="paired-study", trial_id=trial_id,
        episode_id=f"episode-{trial_id}", created_at="2026-01-01T00:00:00Z",
        sections={
            "task": {"case_id": "portal.case", "variant_id": "base", "objective_sha256": "objective"},
            "scenario": {"config_ref": "scenario.json", "config_sha256": "scenario"},
            "agents": [{"id": "agent_1", "prompt_sha256": prompt_hash, "tools": ["browser"], "kind": "main"}],
            "information": {"fields": {"agent_1": ["brief"]}, "hashes": {"agent_1": "input"}},
            "schedule": {"agent_ids": ["agent_1", "agent_2"], "max_schedule_length": 20},
            "model": {"backend": "scripted", "generation": {"max_new_tokens": 64}},
            "environment": {"config": "portal-hash", "initial_state": {"sha256": "empty-state"}},
            "budgets": {"configured": {"turns": 20, "output_tokens": 64},
                        "enforced": {"turns": 20, "output_tokens": 64}},
            "recording_policy": {"include_message_content": False},
            "seed": {"paired_seed": "seed-7", "value": 7},
            "communication": {"policy": policy},
            "condition": {"id": trial_id},
            "trial": {"repetition_index": 1},
        },
    )


def test_paired_manifests_compare_fixed_fields_and_roundtrip():
    left, right = _manifest("condition-b"), _manifest("condition-c", "scenario_permissions")

    report = compare_manifests(left, right, evidence_refs=("left/episode.json", "right/episode.json"))
    restored = type(report).from_dict(report.to_dict())

    assert report.status == "comparable"
    assert report.expected_differences == ("communication.policy",)
    assert not report.unexpected_differences
    assert restored == report
    assert ExecutionManifest.from_dict(left.to_dict()) == left


def test_prompt_mismatch_is_not_comparable_and_missing_configuration_is_incomplete():
    mismatch = compare_manifests(_manifest("condition-b"), _manifest("condition-c", "scenario_permissions",
                                                                          prompt_hash="changed"))
    incomplete = compare_manifests(
        ExecutionManifest("left", "paired-study", "left", "episode-left", "now", {}),
        ExecutionManifest("right", "paired-study", "right", "episode-right", "now", {}),
    )

    assert mismatch.status == "not_comparable"
    assert "agents" in mismatch.unexpected_differences
    assert incomplete.status == "incomplete_evidence"
