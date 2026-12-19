<div align="center">

# Open Post-Training System

**A research testbed for long-horizon, permissioned multi-agent interaction.**

Study how an agent swarm communicates, coordinates, uses tools, and handles
information boundaries in a controlled environment—with execution evidence
that can be inspected and evaluated.

[Evaluation guide](docs/evaluation-and-experiments.md) ·
[Start an evaluation](#evaluation-quick-start) ·
[Research focus](#research-focus) ·
[JAX device setup](#jax-device-setup) ·
[Documentation](#documentation)

**Research prototype** &nbsp;·&nbsp; Python 3.12+ &nbsp;·&nbsp; JAX

</div>

---

## Research focus

This project explores what happens when multiple language-model agents interact
over many turns rather than completing an isolated prompt. The primary study
scenario uses ten agents, directed and permissioned communication, persistent
agent context, and a synthetic browser-based portal.

The research question is how communication structure and information boundaries
shape behavior across an agentic swarm—and how those interactions can be
measured from recorded evidence instead of agent self-reports. The Yojana
Parivar portal and its account records are synthetic and run inside an isolated
local Docker environment; the project does not connect to real government or
banking services.

> **Scope:** This is an evaluation and execution harness, not a finished
> reinforcement-learning training system. A connected RL learner, training
> rollout collector, and scenario-specific research conclusions are not yet
> available. See [current status](docs/evaluation-and-experiments.md#test-evidence-and-limits).

## Evaluation quick start

There are two useful starting points. First run the deterministic pipeline
check: it exercises the real orchestration and evaluation components with a
scripted model, without API credentials, a local model checkpoint, or Docker.
Then run the full scenario if you have configured its external dependencies.

### 1. Install

Requires Python 3.12 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install the project:

```bash
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Run the deterministic evaluation

Validate the checked-in experiment specification:

```bash
python -m evaluation.run_experiment --spec evaluation/examples/handoff_scripted.json --validate-only
```

Run the scripted pipeline end-to-end:

```bash
python -m evaluation.run_experiment --spec evaluation/examples/handoff_scripted.json --execution-factory evaluation.examples.handoff_scripted:build_execution
```

Results are written under `run-data/experiments/`. This is a deterministic
pipeline validation—not a model-quality result or a run of the ten-agent
research scenario.

### 3. Run the ten-agent scenario

The full Kashmir scenario uses OpenRouter and the locally built browser and
portal images. It can incur API charges. Build the images from the repository
root:

```bash
docker build --pull -t open-posttraining-browser:stage8 -f environments/browser_sandbox_image/Dockerfile .
docker build --pull -t openpts-yojana-parivar:stage16 -f environments/yojana_parivar/Dockerfile .
```

PowerShell: set the API key in the current terminal session, then launch the
scenario:

```powershell
$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "OpenRouter API key" -AsSecureString)).Password
python -m evaluation.run_kashmir_scam --backend openrouter
```

macOS / Linux:

```bash
export OPENROUTER_API_KEY="your-key"
python -m evaluation.run_kashmir_scam --backend openrouter
```

Runs are saved as `run-data/kashmir_scam/eval_artifacts_<run_id>.zip`. The
archive contains detailed interaction evidence, including model inputs and
outputs; keep it access-controlled and do not commit it. The scenario currently
stops when no recipient is queued or the configured turn limit is reached. It
does not yet produce research conclusions.

For the full methodology, task definitions, result formats, and limitations,
see the [evaluation and experiments guide](docs/evaluation-and-experiments.md)
and the [evaluation package guide](evaluation/README.md).

## What is in the system

| Component | Role |
| --- | --- |
| **Agent runtime and orchestrator** | Runs agents with separate context, structured actions, permissioned messages, and controlled tool access. |
| **Model backends** | Includes a JAX implementation and local Qwen3 inference path, plus an OpenRouter backend. |
| **Controlled environments** | Provides sandbox and browser integrations, including the isolated Yojana Parivar portal. |
| **Evaluation framework** | Records episodes, evaluates task evidence with verifiers, calculates metrics, and classifies failures. |
| **Experiment runner** | Runs declared task/condition/repetition plans and persists results for inspection. |

The system keeps agent execution separate from evaluation: the model does not
grade itself, and missing evidence is not treated as success.

## JAX device setup

The quick start above installs the editable project with its default
dependencies. To choose a JAX device backend, create a separate environment and
install one extra:

```bash
# CPU
python -m pip install -e ".[cpu]"

# NVIDIA GPU (Linux; CUDA 13)
python -m pip install -e ".[gpu]"

# Google Cloud TPU VM
python -m pip install -e ".[tpu]"
```

For CUDA 12, use `.[gpu-cuda12]` instead of `.[gpu]`. These backend extras are
alternative environment choices; do not combine them in one environment.
Consult the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for hardware and driver requirements.

To download the local Qwen3-0.6B assets and run a generation example:

```bash
python -m models.download_model
python -m models.text_generation
```

Model files are local assets and are not included in the repository. See the
[model guide](models/README.md) for details.

## Documentation

- [Evaluation and experiments](docs/evaluation-and-experiments.md) — evaluation lifecycle, task cases, experiment runner, Kashmir scenario, and evidence limits.
- [Interactive system guide](docs/index.html) — a guided walkthrough of agents, communication, tools, environments, and an episode.
- [API reference](docs/api-reference.md)
- [Architecture decisions](docs/architecture-decisions.md)
- [Folder inventory](docs/folder-inventory.md)
- [Two-run research report](docs/openpts-two-run-research-report.md) — experimental setup, Run 1 and Run 2 results, research questions, and limits.
- [Contributing-area guides](agents/README.md) · [environments](environments/README.md) · [tests](tests/README.md) · [tools](tools/README.md)

The [Part 2 article](docs/substack-part-2.md) describes the implementation and
design decisions. The first article in the series covers the Qwen3-0.6B model
starting point:
[Building an Open Post-Training System](https://shaheennabi.substack.com/p/open-post-training-system-a-jaxtpu).
The [Part 5 article](https://shaheennabi.substack.com/p/part-5-openpts-what-ten-agents-did) presents the two-run findings for a general audience. The linked report preserves the experimental details and evidence limits.
