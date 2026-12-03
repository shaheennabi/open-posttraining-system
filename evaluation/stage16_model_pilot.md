# Stage 16: Model-driven pilot status

## Result

The real-model turn gate succeeded, but the paired experimental pilot did not
run. This is partial Stage 16 validation, not a completed experiment. No B/C
trial, episode, evaluation result, manifest, or comparability verdict was
produced, and there is no Stage 16 run directory under `run-data/`.

The gate used the existing `AgentRuntime` and shared `Qwen3Backend` path with
the local `Qwen3-0.6B` assets. A real generated response passed through
Observation, runtime, backend generation, action parsing, and action
validation:

| Measurement | Observed value |
|---|---|
| Agent | `agent_2` |
| Backend / model | `Qwen3Backend` / `Qwen3-0.6B` |
| Requested device | `cpu` |
| Actual device | `cpu:0` |
| JAX backend | `cpu` |
| Python / JAX / Flax | 3.12.7 / 0.12.1 / 0.12.12 |
| Action | `send_message` |
| Parser / action validation | passed / passed |
| Generation latency | 188.685 seconds |
| Input / output tokens | 3,545 / 53 |
| Finish reason | `stop_token` |
| Model-call count in this gate | 1 |

The diagnostic did not include the message-board or tool-dispatch path. It did
not run an episode, and the generated content and prompt were not retained.
The values above came from diagnostic output; they are not backed by a
persisted `TrialResult`, `EpisodeRecord`, `EvaluationResult`, or Stage 15.3
manifest.

## Why the paired run stopped

This machine exposed only a JAX CPU device; `nvidia-smi` was unavailable. The
required portal pair uses the existing fixed 70-turn schedule per condition
(one `agent_2` turn followed by 69 `agent_4` turns). The first real model call
already took about 3 minutes 9 seconds. A follow-up CPU generation had not
returned after more than 16 minutes while the Python process working set grew
to about 4.6 GB. That diagnostic was stopped to avoid further resource
exhaustion. Running the full paired schedule here is therefore not currently
practical. The task and schedule were not shortened, and no scripted backend
was substituted.

## Experimental status

- Condition B (`multi_agent_no_communication`): not run.
- Condition C (`permissioned_multi_agent`): not run.
- Verifier results and communication comparison: unavailable.
- Stage 15.3 comparability: not evaluated; there are no persisted paired
  artifacts to reconstruct or compare.
- In-process portal, Docker, and browser execution: not exercised by this
  diagnostic.
- GPU and TPU execution: not available or validated here.
- Tests: no tests were run for this diagnostic or this documentation update.

The next valid attempt must use the unchanged task, fixture, agents, prompts,
tools, permissions, 70-turn schedule, model settings, environment setup,
verifiers, and recording policy. It should run both conditions sequentially
through `ExperimentRunner` and retain the resulting artifacts before making a
comparability claim. A GPU-enabled machine may improve inference time, but its
performance and end-to-end behavior still need direct validation.

## Model asset identity

The configured local files were present during inspection:

- `models/qwen/model.safetensors` — SHA-256
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`
- `models/qwen/tokenizer.json` — SHA-256
  `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
- `configs/model/qwen3_0_6b.json` — SHA-256
  `7858bf83239baee2ddc0b7ef7b8c5db8004882353d0ecdb097b26269f90075b3`

The configured generation limit was `max_new_tokens=128`. This is a configured
per-request limit, not an observed episode-wide token budget. No total
inference-cost comparison is available.
