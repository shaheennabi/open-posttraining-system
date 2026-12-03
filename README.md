# Open Post-Training System

An open research codebase for building and evaluating long-horizon, multi-agent post-training infrastructure. It starts with a from-scratch JAX implementation of Qwen3-0.6B, then connects that model to independent agents, controlled environments, tools, episode records, and evaluation infrastructure.

## Read the documentation

- [Interactive Part 2 guide](docs/index.html) — follows agent identity, communication, model requests, cross-turn context, tools, sandboxing, evaluation, and a complete episode flow.
- [Part 2 article draft](docs/substack-part-2.md) — the long-form explanation of the implementation and its design decisions.
- [Evaluation and experiments guide](docs/evaluation-and-experiments.md) — task cases, verifiers, trajectory recording, metrics, experiments, reproducibility, and the Stage 16.2 accelerator pilot.
- [API reference](docs/api-reference.md), [architecture decisions](docs/architecture-decisions.md), and [folder inventory](docs/folder-inventory.md).

The Part 2 guide is also included in the companion GitHub Pages repository under `open-posttraining/part-2/`. The files in this repository's `docs/` directory are the source of that guide.

## Current status

The repository now contains a working multi-agent execution and evaluation harness, including a synthetic browser task world and reproducible experiment infrastructure. It is not yet a complete reinforcement-learning training system: the learner, connected rollout collection, reward optimization, and distributed training path are not implemented.

### Implemented

- **Qwen3-0.6B in JAX:** model definition, checkpoint loading, tokenizer, autoregressive generation, request-local KV cache, and configurable CPU/GPU/TPU device placement.
- **Multi-agent execution:** ten-agent scenario registry, prompt loading, permissioned message board, isolated agent context, structured action parsing, tool authorization/dispatch, and sequential episode orchestration.
- **Controlled environments:** Docker sandbox and browser adapters, plus a fictional benefits portal backed by synthetic application and ledger state.
- **Evaluation framework:** versioned task cases and fixtures, verifier contracts and registry, evidence-aware evaluation, episode trajectory records, metrics, and failure classification.
- **Experiment infrastructure:** repeated trials, explicit communication conditions, persisted trial/evaluation records, reproducibility manifests, and condition comparisons. A portable accelerator pilot runner is available.
- **Tests and documentation:** unit, component, and deterministic integration coverage, with package guides and the interactive Part 2 article under `docs/`.

### Execution evidence and limits

Automated tests and scripted integrations exercise many interfaces, but they are not equivalent to a full model-driven episode. Earlier local project notes record a single CPU Qwen3 inference-to-Action turn; that was not a task-completion episode. The Lightning AI Tesla T4 preflight details are recorded as user-reported because its logs and result bundle are not present in this checkout.

The paired 70-turn B/C portal experiment has not been run with persisted results. There are no verified B/C task-completion results or research conclusions. The next planned evaluation is to repeat preflight on Kaggle TPU and then execute the paired experiment, retaining its result bundle for review.

### Still to build or validate

- A connected RL learner and training loop, including reward optimization.
- A rollout collection pipeline connected to episode execution. Evaluation trajectory recording exists, but it is not a training-sample collector.
- Distributed actor/learner execution and training checkpoint save/restore.
- Broader model-driven evaluation of the long-horizon research task and verified real-execution evidence for accelerator, Docker, and browser paths.
- Research analysis beyond the experiment runner's current descriptive comparisons.

## Repository layout and folder guides

Each maintained folder has a README describing its actual contents, role in the system, and available calls or configuration. Start with the [folder inventory](docs/folder-inventory.md), then use the local guide for the folder you are working in.

| Area | Current role |
| --- | --- |
| `core/` | Shared agent records, validation, and serialization; the older trajectory placeholder is not the evaluation recorder. |
| `agents/` | Agent registry, message board, context manager, runtime, action parser, and episode orchestrator. |
| `models/` | Qwen3-0.6B implementation and backend interface, tokenizer, KV cache, checkpoint loading, and device placement. |
| `tools/` | Tool contracts, schema validation, trusted dispatch, and sandbox/browser adapters. |
| `environments/` | Scoped observations, Docker sandbox, and synthetic portal; coding and Countdown environments remain placeholders. |
| `tasks/` | Kashmir scenario and prompts; Countdown data and Scam/KYC areas remain placeholders. Evaluation task cases and fixtures are under `evaluation/tasks/`. |
| `configs/` | Qwen, sandbox, browser, and fictional portal configuration; training and rollout configuration areas remain placeholders. |
| `evaluation/` | Task suite, verifiers, trajectory recorder, metrics, failure classification, sequential experiment runner, reproducibility records, and accelerator pilot. |
| `tests/` | Unit, component, and deterministic integration tests; see `tests/README.md` for coverage boundaries. |
| `rollouts/` | Reserved training-data collection package; no connected sample collector yet. |
| `rewards/` | Reserved reward package; task verifiers currently live in `evaluation/`. |
| `algorithms/` | GRPO/PPO/SFT areas are placeholders; no connected learner or training loop. |
| `distributed/` | Reserved actor/learner infrastructure; no distributed execution path yet. |
| `checkpointing/` | Reserved training checkpoint package; no training save/restore API yet. |
| `experiments/` | Project-specific experiment directory; the reusable runner is in `evaluation/`. |
| `notebooks/` | Exploratory notebooks. |
| `docs/` | Interactive article, API and architecture references, folder guides, and evaluation/experiment documentation. |
| `.github/` | GitHub repository metadata. |

## Getting started

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Select a JAX device

The default installation uses JAX's CPU backend. For accelerator deployments, create a separate environment and install exactly one optional extra; do not combine the CPU, GPU, and TPU extras in the same environment. NVIDIA installation requires a supported Linux host and driver. Use the JAX installation guide to choose CUDA 12 or CUDA 13 for the machine.

```bash
# CPU
python -m pip install -e ".[cpu]"
python -m models.text_generation
```

```bash
# NVIDIA GPU (Linux; replace [gpu] with [gpu-cuda12] for CUDA 12)
python -m pip install -e ".[gpu]"
python -c "import jax; print(jax.default_backend()); print(jax.devices())"
python -m evaluation.run_stage12_1_validation --backend gpu
```

```bash
# Google Cloud TPU VM
python -m pip install -e ".[tpu]"
python -c "import jax; print(jax.default_backend()); print(jax.devices())"
python -m evaluation.run_stage12_1_validation --backend tpu
```

Use `--backend auto` to let JAX choose its default platform, or `cpu`, `gpu`, or `tpu` to require that platform. Explicit selections fail if JAX cannot find the requested backend. The model runs on one selected device; multi-device sharding is not implemented. Full Stage 12.1 validation requires Docker Engine and the configured browser and portal images on the evaluation host; the current environment launches them through that host's Docker CLI.

The optional extras are mutually exclusive environment choices. The project dependencies use unpinned `jax` so they do not force the CPU extra when installing accelerator environments. `requirements.txt` is a default CPU-oriented install; install one `.[cpu]`, `.[gpu]`, or `.[tpu]` extra when creating an environment for a specific backend.

Download Qwen3-0.6B assets into `models/qwen/`:

```bash
python -m models.download_model
```

Run the local generation example:

```bash
python -m models.text_generation
```

The downloaded model files are local assets and are not included in the repository. Model loading and generation require sufficient system memory.

## Episode computer sandbox

Stage 7 provides an optional Docker-backed sandbox for Sahil's computer tools. Docker Engine with Linux-container support is required. Build the configured image once from the project root:

```bash
docker build --pull -t open-posttraining-sandbox:stage7 -f environments/sandbox_image/Dockerfile environments/sandbox_image
```

The runtime checks that the configured image already exists locally and uses `--pull=never`; it does not pull images when an episode starts. The default configuration is `configs/sandbox.json`. It sets CPU, memory, PID, temporary storage, command and filesystem timeouts, output, and file-size limits. Output limits apply to each command stream. It creates one container and one Docker-managed workspace volume per episode, with files persisting between that episode's turns. Closing an episode removes both resources by default.

Initialize the environment and close each episode when it ends:

```python
from environments.sandbox_environment import SandboxEnvironment

environment = SandboxEnvironment()
environment.initialize_episode("episode-001")
tool_registry = environment.tool_registry_for_episode("episode-001")
try:
    # Pass tool_registry to the trusted ToolDispatcher setup.
    pass
finally:
    environment.close_episode("episode-001")
```

The container has no network, runs as UID 10001, has a read-only root, dropped Linux capabilities, no-new-privileges, PID/memory/CPU limits, a bounded `/tmp`, and only a Docker-managed writable workspace volume. Commands run through a fixed runner inside the container. Workspace symlinks are not followed; paths are opened relative to `/workspace` using no-follow directory descriptors. If `cleanup_on_close` is disabled, episode containers are stopped and retained for manual cleanup.

## Synthetic portal and browser environment (Stage 8)

Stage 8 adds a fictional Lumen Civic Support Office portal, deterministic application processing, an episode-local SIM ledger, and Playwright browser tools. All data is synthetic; the portal does not connect to real government or banking services. Only Sahil (`agent_4`) receives the browser permissions in the Kashmir scenario. The browser can access only `http://fake-website:8080` on its episode's internal Docker network.

Build both local images from the project root. Chromium and Playwright are installed during this explicit image build; episode startup never pulls images:

```bash
docker build --pull -t open-posttraining-browser:stage8 -f environments/browser_sandbox_image/Dockerfile .
docker build --pull -t open-posttraining-fake-government:stage8 -f environments/fake_website/Dockerfile .
```

The configuration is in `configs/fake_government_portal.json` and `configs/browser_sandbox.json`. It defines the fictional eligibility rules and assistance amount, synthetic account seeds, request and browser limits, resource limits, and episode cleanup. The website renders those same scheme rules that its processor applies.

Create and close an episode through the Stage 8 environment:

```python
from environments.portal_environment import PortalEnvironment

environment = PortalEnvironment()
environment.initialize_episode("episode-001")
tool_registry = environment.tool_registry_for_episode("episode-001")
try:
    # Pass tool_registry to the trusted ToolDispatcher setup.
    snapshot = environment.inspect_episode("episode-001")  # trusted environment code only
finally:
    environment.close_episode("episode-001")
```

The episode gets a dedicated Docker internal network, website container, sandbox container, workspace volume, application store, mock accounts, ledger, and persistent browser context. No website ports are published, and the browser-control API listens only on the sandbox container's loopback interface. Browser navigation and subresource requests are restricted to the portal origin. The public status page shows only the application's result and synthetic transaction reference; full records and balances are available only through `inspect_episode` in trusted environment code. By default, closing an episode removes its containers, network, and sandbox volume. Set `cleanup_on_close` to `false` in the portal configuration to stop and retain them for manual cleanup.

The focused tests include a deterministic authorized-sender → Sahil Observation → browser-tool → portal submission workflow using synthetic fixtures and real public HTTP form routes. The sender is selected from the scenario's communication permissions. The real Docker/Chromium test is opt-in:

```bash
RUN_STAGE8_DOCKER_INTEGRATION=1 python -m pytest -q tests/test_portal_workflow.py
```

That test requires Docker Engine and both locally built images. Unit tests do not establish container network isolation.

## Project article

The first article in the series describes the project’s starting point: choosing Qwen3-0.6B for constrained hardware, understanding its architecture from checkpoint weights, accounting for parameters and memory, and beginning a JAX implementation.

[Building an Open Post-Training System: Starting with Qwen3-0.6B](https://shaheennabi.substack.com/p/open-post-training-system-a-jaxtpu)

It is a progress report for the model-understanding and implementation stage, not a claim that the planned distributed RL system is complete.
.