# Open Post-Training System

## Technical documentation

The [interactive technical guide](docs/index.html) explains the agent contracts, message board, Qwen3 backend integration, persistent context, tool authorization, sandbox, synthetic portal, and episode orchestration. Supporting references are in [`docs/`](docs/README.md), including the [API reference](docs/api-reference.md), [architecture decisions](docs/architecture-decisions.md), [folder inventory](docs/folder-inventory.md), and [Substack Part 2 draft](docs/substack-part-2.md).

An open research codebase exploring how to build post-training infrastructure for long-horizon, multi-agent tasks. The project is being developed from the model layer upward, beginning with a hands-on JAX implementation of Qwen3-0.6B.

## Current status

The Qwen3 model-loading and inference path is the most developed part of the repository. The broader agent, rollout, environment, reward, and learner architecture is being scaffolded; it is not yet a complete end-to-end reinforcement-learning system.

### Implemented so far

- **Qwen3-0.6B forward model:** JAX implementation of the decoder model, including grouped-query attention, RoPE, RMSNorm/QK-Norm, and the gated MLP.
- **Checkpoint loading:** loads local Qwen3 safetensors and stacks transformer-layer weights for the JAX model.
- **Tokenizer and generation:** local Qwen3 tokenizer, autoregressive generation, and a growing KV cache.
- **Pallas experiment:** a standalone flash-attention prototype exists, but is not connected to the Qwen3 forward path.
- **System structure:** initial directories for agents, environments, tasks, rollouts, rewards, algorithms, distributed training, evaluation, and checkpointing.

### Still in progress

- Connecting agents, environments, rollout collection, rewards, and a learner into a training loop.
- Implementing the Countdown environment and supplying its train and held-out task data.
- Implementing training algorithms and validating their gradients and behavior.
- Building distributed execution, checkpointing, and task-specific evaluation.

Directories and files for these planned components are scaffolding, not claims that those components are already implemented.

## Repository layout and folder guides

Each maintained folder has a README explaining its actual contents, place in the system, and callable/configuration interfaces. Start with the [folder inventory](docs/folder-inventory.md), then open that folder's guide for exact inputs and expected results.

| Area | What is implemented here |
| --- | --- |
| core/ | Shared agent contracts; config, protocol, and trajectory modules are placeholders. |
| agents/ | Scenario registry, message board, context manager, one-turn runtime, parser, and sequential episode orchestrator. |
| models/ | Local Qwen3-0.6B inference, tokenizer, KV cache, device selection, and provider-neutral backend contract. |
| tools/ | Tool contracts, schema validation, trusted dispatch, and sandbox/browser adapters. |
| environments/ | Environment protocol, scoped observations, Docker sandbox, and synthetic portal; coding/Countdown areas remain placeholders. |
| tasks/ | Kashmir scenario and prompts; Countdown split files are currently empty; Scam/KYC is a placeholder. |
| configs/ | Qwen, sandbox, browser, and fictional portal settings; training/rollout/environment subfolders are placeholders. |
| evaluation/ | Bounded Stage 12.1 Qwen/browser diagnostic; no general evaluator or task suite. |
| tests/ | Unit, component, and deterministic integration tests; see tests/README.md for boundaries. |
| rollouts/ | Placeholder modules; no connected sample collector or durable trajectory pipeline. |
| rewards/ | Placeholder modules; no verifier/reward API connected to episodes. |
| algorithms/ | Loss module and GRPO/PPO/SFT areas are placeholders; no training loop. |
| distributed/ | Placeholder actor/learner/synchronization modules; no distributed execution path. |
| checkpointing/ | Empty placeholder; no save/restore API. |
| experiments/ | Empty experiment-runner area. |
| notebooks/ | Exploratory notebook. |
| docs/ | Static HTML article, API reference, design notes, and folder guides. |
| .github/ | GitHub funding metadata only. |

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
