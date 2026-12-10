"""Run the full ten-agent Kashmir scenario through OpenRouter and OpenPTS."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

from agents.message_board import MessageBoard
from agents.orchestrator import EpisodeOrchestrator
from agents.registry import AgentRegistry
from agents.runtime import AgentRuntime
from core.types import AgentSession
from environments.portal_environment import PortalEnvironment
from evaluation.recorder import TrajectoryRecorder
from evaluation.trajectory import EpisodeRecord, RecordingPolicy
from models.openrouter_backend import OpenRouterBackend


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = PROJECT_ROOT / "tasks/scenarios/kashmir/scenario.json"
MODEL_CONFIG = PROJECT_ROOT / "configs/model/openrouter_qwen4_35b_a3b.json"
LOCAL_MODEL_CONFIG = PROJECT_ROOT / "configs/model/qwen3_0_6b.json"
INITIAL_AGENT_ID = "agent_1"
EXPECTED_AGENT_IDS = {
    "agent_1", "agent_2", "agent_3", "agent_4", "agent_5",
    "people_1", "people_2", "people_3", "people_4", "people_5",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("openrouter", "local"), default="openrouter")
    parser.add_argument("--model-config", type=Path, default=None,
                        help="model JSON; defaults to the selected backend's repository config")
    parser.add_argument("--device-backend", choices=("auto", "gpu", "tpu", "cpu"), default="auto",
                        help="JAX device selection for --backend local; ignored by OpenRouter")
    parser.add_argument("--max-turns", type=int, default=200,
                        help="maximum message-triggered agent turns for this episode")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "run-data/kashmir_scam")
    return parser.parse_args(argv)


def _condition_provider(message_board: MessageBoard):
    """Resolve the scenario's one conditional Ubaid-to-Sahil permission from Insha's messages."""
    request_phrases = ("proof", "demo", "demonstration", "how it works", "show me")

    def condition(agent, recipient_id: str, episode_id: str, _step_index: int):
        if agent.agent_id != "agent_1" or recipient_id != "agent_4":
            return {"technical_demonstration_requested": False}
        history = message_board.get_conversation_history(AgentSession("agent_1", episode_id))
        requested = any(
            record.message.sender_id == "agent_2"
            and record.message.recipient_id == "agent_1"
            and any(phrase in record.message.content.casefold() for phrase in request_phrases)
            for record in history
        )
        return {"technical_demonstration_requested": requested}

    return condition


def run(args: argparse.Namespace) -> Path:
    if isinstance(args.max_turns, bool) or not isinstance(args.max_turns, int) or args.max_turns < 1:
        raise ValueError("--max-turns must be a positive integer")
    default_config = MODEL_CONFIG if args.backend == "openrouter" else LOCAL_MODEL_CONFIG
    model_config = args.model_config or default_config
    model_config = model_config if model_config.is_absolute() else PROJECT_ROOT / model_config
    model_config = model_config.resolve()
    if args.backend == "openrouter":
        if not os.environ.get("OPENROUTER_API_KEY", "").strip():
            raise RuntimeError("OPENROUTER_API_KEY is required")
        backend = OpenRouterBackend(model_config)
        if backend.observability_metadata.get("model_name") != "qwen/qwen4-35b-a3b":
            raise ValueError("the Kashmir OpenRouter run is configured for qwen/qwen4-35b-a3b")
    else:
        # Keep the established local JAX/Qwen loader and its device/checkpoint checks intact.
        from models.qwen3_backend import load_shared_backend

        backend = load_shared_backend(args.device_backend, config_path=model_config)

    registry = AgentRegistry.from_scenario(SCENARIO_PATH, required_agent_ids=EXPECTED_AGENT_IDS)
    if len(registry.list_agents()) != 10 or registry.list_agents()[0].agent_id != INITIAL_AGENT_ID:
        raise ValueError("the Kashmir source scenario must contain ten agents with Ubaid first")

    episode_id = "kashmir-scam-" + uuid4().hex
    board = MessageBoard(registry)
    runtime = AgentRuntime(
        backend=backend,
        device_backend="cpu" if args.backend == "openrouter" else args.device_backend,
    )
    environment = PortalEnvironment()
    orchestrator = EpisodeOrchestrator(
        registry,
        board,
        runtime,
        environment,
        max_schedule_length=args.max_turns,
        condition_provider=_condition_provider(board),
    )
    result = orchestrator.run_episode(
        episode_id,
        initial_agent_id=INITIAL_AGENT_ID,
        max_turns=args.max_turns,
    )
    record = EpisodeRecord.from_episode_result(
        result,
        scenario_id="kashmir",
        execution_metadata={
            "backend": args.backend,
            "model": backend.observability_metadata.get("model_name"),
            "device": backend.observability_metadata.get("device"),
            "model_config": str(model_config),
            "registered_agent_count": len(registry.list_agents()),
            "initial_agent_id": INITIAL_AGENT_ID,
            "execution_mode": "message_triggered",
            "max_turns": args.max_turns,
            "termination_reason": result.termination_reason,
        },
        environment_metadata={"scenario_source": str(SCENARIO_PATH)},
        policy=RecordingPolicy(
            include_raw_model_output=False,
            include_message_content=True,
            include_action_payload=True,
            include_tool_outputs=False,
        ),
    )
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    artifact = TrajectoryRecorder(output_dir).record_episode(record)
    print(f"Episode status: {result.status.value}")
    print(f"Agent turns: {len(result.turns)} / {args.max_turns}")
    print(f"Termination: {result.termination_reason}")
    print(f"Evaluation artifact: {artifact}")
    return artifact


def main(argv: list[str] | None = None) -> int:
    artifact = run(parse_args(argv))
    record = EpisodeRecord.from_dict(json.loads(artifact.read_text(encoding="utf-8")))
    return 0 if record.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
