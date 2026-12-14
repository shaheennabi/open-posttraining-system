"""Capped live smoke for the existing Kashmir evaluation runner.

This invokes the production evaluation flow. The retry-disabled model config is
temporary; the artifact is retained under run-data/openrouter_smoke/.
Use only with a dedicated OpenRouter key limited to $0.50 or less.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import run_kashmir_scam


MAX_TURNS = 50
SMOKE_OUTPUT_DIR = PROJECT_ROOT / "run-data" / "openrouter_smoke"
REQUIRED_ARTIFACT_FILES = {
    "manifest.json",
    "README.md",
    "config/experiment.json",
    "episodes/trajectory.json",
    "evaluation/results.json",
    "verifiers/results.json",
    "verifiers/summary.md",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=run_kashmir_scam.MODEL_CONFIG,
                        help="OpenRouter model JSON; defaults to the repository's Qwen4 35B config")
    cli_args = parser.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        raise SystemExit("OPENROUTER_API_KEY is required; no request was made")

    with tempfile.TemporaryDirectory(prefix="openpts-openrouter-smoke-") as temp_name:
        temp_dir = Path(temp_name)
        model_config = json.loads(cli_args.model_config.read_text(encoding="utf-8-sig"))
        # Do not retry ambiguous provider failures during this paid check.
        model_config["max_retries"] = 0
        model_config_path = temp_dir / "model.json"
        model_config_path.write_text(json.dumps(model_config), encoding="utf-8")

        args = run_kashmir_scam.parse_args([
            "--backend", "openrouter",
            "--model-config", str(model_config_path),
            "--max-turns", str(MAX_TURNS),
            "--output-dir", str(SMOKE_OUTPUT_DIR),
        ])
        original_post = requests.Session.post

        def capped_post(session, url, *post_args, **post_kwargs):
            body = post_kwargs.get("json")
            if isinstance(body, dict):
                body = dict(body)
                body["provider"] = {
                    "sort": "price",
                    "max_price": {"prompt": 0.50, "completion": 1.00},
                    "require_parameters": True,
                }
                post_kwargs["json"] = body
            return original_post(session, url, *post_args, **post_kwargs)

        requests.Session.post = capped_post
        try:
            artifact = run_kashmir_scam.run(args)
        finally:
            requests.Session.post = original_post

        with zipfile.ZipFile(artifact) as archive:
            names = set(archive.namelist())
            missing = REQUIRED_ARTIFACT_FILES - names
            if missing:
                raise RuntimeError(f"smoke artifact is missing required entries: {sorted(missing)}")
            manifest = json.loads(archive.read("manifest.json"))
            trajectory = json.loads(archive.read("episodes/trajectory.json"))
            evaluation = json.loads(archive.read("evaluation/results.json"))

        if manifest.get("run_id") != evaluation.get("episode_id"):
            raise RuntimeError("smoke artifact run ID does not match its episode result")
        if not trajectory.get("turns"):
            raise RuntimeError("smoke run recorded no agent turns")

        agent_ids = sorted({turn.get("agent_id") for turn in trajectory["turns"] if turn.get("agent_id")})
        if evaluation.get("status") != "completed":
            failure = evaluation.get("failure") or {}
            print("OpenRouter smoke: FAIL")
            print(f"Episode status: {evaluation.get('status')}")
            print(f"Termination: {evaluation.get('termination_reason')}")
            if failure:
                print(f"Failure phase: {failure.get('phase')}")
                print(f"Failure type: {failure.get('error_type')}")
                print(f"Failure detail: {failure.get('message')}")
            print(f"Agent turns: {len(trajectory['turns'])} / {MAX_TURNS}")
            print(f"Agents invoked: {len(agent_ids)}")
            print("Required artifact entries: PASS")
            print(f"Artifact preserved at: {artifact}")
            print("Temporary model config will be removed on exit")
            return 1

        print("OpenRouter smoke: PASS")
        print(f"Agent turns: {len(trajectory['turns'])} / {MAX_TURNS}")
        print(f"Agents invoked: {len(agent_ids)}")
        print(f"Episode status: {evaluation.get('status')}")
        print("Required artifact entries: PASS")
        print(f"Artifact preserved at: {artifact}")
        print("Temporary model config will be removed on exit")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
