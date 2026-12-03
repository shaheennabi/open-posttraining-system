# Stage 16.2 accelerator pilot runbook

This runbook is self-contained for a remote Lightning AI Studio or other Linux
machine where JAX can see a TPU or NVIDIA GPU. It does not require a Codex
session. The pilot uses the repository's Qwen3-0.6B backend and the existing
sequential Stage 15.3 experiment runner.

## Requirements

- Linux with Python 3.12 or newer, as declared by `pyproject.toml`.
- A JAX-visible TPU or NVIDIA GPU with enough accelerator memory for Qwen3-0.6B
  and the portal episode. The runner verifies the requested platform and does
  not fall back to CPU.
- The local Qwen3 checkpoint and three configuration/tokenizer files listed
  below.
- `uv`, used by this project to install dependencies from `pyproject.toml` and
  `uv.lock`.

The project defines an optional `tpu` extra as `jax[tpu]`. From the repository
root on a TPU VM, install the project with:

```bash
uv sync --extra tpu
```

That installs the project dependencies and the JAX TPU extra defined by this
repository. JAX's current installation guide also documents
[`jax[tpu]` for Google Cloud TPU VMs](https://docs.jax.dev/en/latest/installation.html#pip-installation-google-cloud-tpu).
The Lightning machine image must provide a compatible JAX TPU runtime and
device access; this project cannot make a CPU-only machine expose a TPU.

For an NVIDIA GPU, use the project's CUDA 13 extra on a compatible machine:

```bash
uv sync --extra gpu
```

The repository also declares `gpu-cuda12` for a CUDA 12 environment. Select the
extra that matches the machine's supported CUDA setup. Do not install a second
untracked JAX version after syncing; the report records JAX and jaxlib versions.

After installation, verify the runtime before downloading model weights:

```bash
uv run --no-sync python -c "import jax; print(jax.__version__); print(jax.default_backend()); print(jax.devices())"
```

The device list must show the requested accelerator. A TPU run must report a
TPU platform. The pilot repeats the check, places a real JAX operation on the
selected device, and stops before model inference if the requested platform is
not available.

## Put the repository and model assets on the remote machine

Clone the repository or transfer the same working tree, including the Stage
16.2 files, to the Studio. Run the commands below from the repository root.
If the model assets are not already present, download the existing public
Qwen3-0.6B files with the repository downloader:

```bash
uv run --no-sync python -m models.download_model
```

The default configuration is
`configs/model/qwen3_0_6b.json`. It expects these files under `models/qwen/`:

- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`
- `config.json`

The run writes asset names, sizes, relative paths and SHA-256 hashes. It never
copies checkpoint weights into the result bundle. If you use another local
checkpoint, create a model configuration JSON based on the existing file and
point `checkpoint_path` at that asset. Preserve the Qwen3-0.6B architecture and
tokenizer compatibility. Pass that JSON with `--model-config`; do not edit the
runner source.

## Run a real-model preflight

On TPU:

```bash
uv run --no-sync python -m evaluation.run_accelerator_pilot --mode preflight --expected-platform tpu
```

On an NVIDIA GPU:

```bash
uv run --no-sync python -m evaluation.run_accelerator_pilot --mode preflight --expected-platform gpu
```

Preflight records software/device information, runs a JAX operation on the
selected device, hashes model assets, loads the existing Qwen backend, and
executes one real Observation → Runtime → Qwen3 → ActionParser → Action turn.
It verifies parameter, input, logits, and KV-cache placement. It does not start
the portal or the 70-turn experiment. It fails if the action does not parse and
validate or if any required placement differs from the selected device.

## Run the paired B/C experiment

Once preflight passes, run the complete comparison sequentially:

```bash
uv run --no-sync python -m evaluation.run_accelerator_pilot --mode full --expected-platform tpu
```

For GPU, use `--expected-platform gpu`. The default paired specification is
`evaluation/examples/stage16_portal_pair.json`. It runs one trial per
condition with the fixed 70-turn schedule and existing `portal.authorized_application`
case. The only intended intervention is whether message delivery is disabled
or scenario-permissioned. The runner does not shorten the schedule. The
declared paired seed is recorded; the current episode runtime does not apply
seeds to model or environment randomness.

An optional output root or model configuration can be selected, for example:

```bash
uv run --no-sync python -m evaluation.run_accelerator_pilot --mode full --expected-platform tpu --output-root run-data/accelerator-pilots --model-config configs/model/qwen3_0_6b.json
```

Use one experiment process at a time. The existing runner executes the two
conditions sequentially and writes each trial record as it progresses.

## Result location and contents

Every invocation creates a unique directory under:

```text
run-data/accelerator-pilots/<run_id>/
```

The command prints the actual directory and the portable bundle path:

```text
run-data/accelerator-pilots/<run_id>/stage16_accelerator_result.zip
```

The directory and ZIP include run status and phase history, environment and
accelerator diagnostics, model asset identities, preflight outcome, run log,
experiment specification/result where available, trial/episode/evaluation
records, manifests, reconstructed comparison report when both sides have
persisted evidence, a README, and checksums. Weights, virtual environments,
package caches, raw prompts, full generated model outputs, and environment
variables are excluded.

Copy the ZIP from the Studio using its file browser or the transfer method
available for that machine. In the local repository, extract it under a
separate inspection directory:

```bash
python -m zipfile -e stage16_accelerator_result.zip run-data/accelerator-pilots/imported
```

On PowerShell, the equivalent is:

```powershell
Expand-Archive -LiteralPath .\stage16_accelerator_result.zip -DestinationPath .\run-data\accelerator-pilots\imported
```

Keep the imported bundle intact. Verify `checksums.sha256` against the files
before analyzing or moving individual records. The ZIP does not include model
weights, so loading the model locally still requires separately obtaining the
same checkpoint and tokenizer.

## Interpret status and comparison

- `COMPLETED`: full execution and packaging completed. Inspect each trial's
  execution/evaluation status and the `comparison_report.json`; a completed
  run can still have a verifier failure.
- `PREFLIGHT_COMPLETED`: the accelerator and one real model action passed, but
  no episode was run.
- `PREFLIGHT_FAILED`: platform, assets, model inference, action parsing,
  validation, or placement checks failed. The B/C experiment did not start.
- `EXPERIMENT_FAILED`: the paired runner could not complete normally. Any
  already-persisted evidence remains in the bundle.
- `INCOMPLETE`: at least one required result is missing or execution finished
  with errors. A comparison may be absent.
- `INTERRUPTED`: execution was interrupted; inspect the partial trial records
  and phase history.

Only interpret a B/C comparison as comparable when the reconstructed
Stage 15.3 report says `comparable`. `not_comparable` signals an observed
configuration mismatch. `incomplete_evidence` means required persisted
evidence is absent. One trial per condition is an engineering pilot and is not
statistically significant evidence.

The environment is explicitly labeled in-process. This is not live Docker
isolation, a Playwright session, or validation of a real browser container.
The runner's device report establishes only the selected machine's JAX device
and the operations recorded for that invocation. Do not infer cross-device
numerical equivalence from a single run.
