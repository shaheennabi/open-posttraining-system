# Evaluation: one bounded diagnostic plus reserved framework modules

This folder is not yet a general task evaluator. metrics.py, benchmarks.py, and analysis.py contain only module docstrings. The implemented executable here is run_stage12_1_validation.py, a bounded diagnostic that checks a real Qwen-backed authorized browser-tool sequence when its hardware, local model assets, Docker images, and scenario setup are available.

## Diagnostic flow

~~~mermaid
flowchart LR
  Args[--backend and token cap] --> System[host and JAX report]
  System --> Model[load shared local Qwen3]
  Model --> Episode[authorized multi-agent probe]
  Episode --> Evidence[message, context, tool, episode checks]
  Evidence --> JSON[JSON report and exit status]
~~~

This script is evidence collection for one diagnostic, not a task suite, result database, reward framework, or experiment runner. It uses the Kashmir scenario and fictional portal configuration. The probe asks an authorized agent to navigate/inspect; it does not fill or submit applicant data.

## Run the current diagnostic

From the repository root:

~~~powershell
uv run python -m evaluation.run_stage12_1_validation --backend auto --max-new-tokens 128
~~~

Accepted backend choices are auto, gpu, tpu, and cpu. max-new-tokens must be a positive integer. The script prints a JSON report to stdout and exits 0 when its checks pass, 1 when diagnostic execution or checks fail, and argparse's usage error for invalid CLI input. It reports hostname, Python/JAX/device selection, NVIDIA query result where available, and probe evidence. It does not hide a failed check behind a successful exit.

Prerequisites: a compatible JAX device environment, local Qwen3 checkpoint/tokenizer files from configs/model/qwen3_0_6b.json, and the required Docker images/engine. The script itself does not download model files or build images.

## Other files and current API state

- [run_stage12_1_validation.py](run_stage12_1_validation.py): executable module; main() parses CLI arguments and returns an exit code. Internal underscore-prefixed functions gather reports and validate evidence; treat them as implementation details.
- metrics.py: no callable metric implementation.
- benchmarks.py: no benchmark suite or runner.
- analysis.py: no result-analysis function.

There is no generic EvaluationTask, verifier orchestration, episode archive, behavioral metric API, comparison runner, or persistent result store. EpisodeResult currently comes from agents/orchestrator.py and is not automatically scored here.

## Evidence and tests

tests/test_stage12_1_diagnostic.py checks diagnostic evidence logic; tests/test_episode_integration.py uses deterministic orchestration fixtures. Neither alone establishes a successful target-hardware run. Save the diagnostic JSON emitted by an actual target-machine command if you need execution evidence. No tests were run for this README update.
