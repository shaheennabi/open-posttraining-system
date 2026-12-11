import hashlib

from evaluation.trajectory import EpisodeRecord, RecordingPolicy, RecordedMessage, TurnRecord
from models.adapters import ModelCallRecord


def _record(policy=None):
    episode_id = "episode-trajectory-test"
    policy = policy or RecordingPolicy(include_model_input=True, include_raw_model_output=True,
                                       include_message_content=True)
    call = ModelCallRecord(
        request_status="succeeded",
        model_input="prompt with observation and history",
        raw_generated_text="final response",
        reasoning_status="available",
        reasoning="provider returned this separately",
        reasoning_details=[{"type": "reasoning.text", "text": "trace"}],
        generation_config={"max_new_tokens": 17},
    ).to_dict(include_raw_output=policy.include_raw_model_output,
              include_model_input=policy.include_model_input)
    return EpisodeRecord(
        record_id="episode-" + hashlib.sha256(episode_id.encode()).hexdigest(),
        episode_id=episode_id,
        scenario_id="kashmir",
        status="completed",
        turns=(TurnRecord(
            step_index=1,
            agent_id="people_1",
            observation_id="obs-1",
            outcome="completed",
            model_call=call,
            messages=(RecordedMessage("m-1", "people_1", "agent_2", 1, "accepted", "message"),),
        ),),
        recorded_at="2026-12-12T00:00:00Z",
        recording_policy=policy,
    )


def test_trajectory_keeps_model_input_final_response_and_provider_reasoning_separate():
    record = _record()
    loaded = EpisodeRecord.from_dict(record.to_dict())
    call = loaded.to_dict()["turns"][0]["model_call"]
    assert call["model_input"] == "prompt with observation and history"
    assert call["raw_generated_text"] == "final response"
    assert call["reasoning"] == "provider returned this separately"
    assert call["reasoning_details"] == [{"type": "reasoning.text", "text": "trace"}]
    assert call["reasoning_status"] == "available"
    assert call["generation_config"] == {"max_new_tokens": 17}


def test_recording_policy_can_omit_model_input_and_final_response():
    record = _record(RecordingPolicy(include_message_content=True))
    call = record.to_dict()["turns"][0]["model_call"]
    assert "model_input" not in call
    assert "raw_generated_text" not in call
    assert call["reasoning_status"] == "available"
