# Configs: declarative model and environment setup

This folder stores JSON inputs consumed by model and environment loaders. It is data, not a Python package: there are no callables or automatic config discovery.

## What reads each file

| File | Consumer | What it configures |
|---|---|---|
| [model/qwen3_0_6b.json](model/qwen3_0_6b.json) | Qwen3Backend.from_config and load_shared_backend | Local checkpoint, tokenizer, architecture paths, chat template, thinking flag. |
| [sandbox.json](sandbox.json) | DockerSandboxConfig.from_file | Sandbox image, CPU/memory/PID limits, temporary filesystem, timeout/output bounds, cleanup and Docker command. |
| [browser_sandbox.json](browser_sandbox.json) | PortalEnvironment and DockerSandboxConfig | Browser-enabled container image and resource/timeout limits. |
| [fake_government_portal.json](fake_government_portal.json) | PortalEnvironment and fake website services | Website image/ports, synthetic accounts, fictional scheme eligibility/form rules, limits and cleanup. |
| [environments/](environments/README.md) | No loader | Placeholder folder only. |
| [rollout/](rollout/README.md) | No loader | Placeholder folder only. |
| [training/](training/README.md) | No loader | Placeholder folder only. |

~~~mermaid
flowchart LR
  Model[model JSON] --> Backend[Qwen3Backend.from_config]
  Sandbox[sandbox JSON] --> SandboxConfig[DockerSandboxConfig.from_file]
  Portal[portal JSON] --> PortalEnv[PortalEnvironment]
  Browser[browser JSON] --> PortalEnv
  Scenario[tasks/scenarios/kashmir/scenario.json] -. loaded separately .-> Registry[AgentRegistry]
~~~

The agent roster and communication/tool policies are intentionally in tasks/scenarios/, not duplicated here.

## Read and validate a config

~~~python
from environments.docker_sandbox import DockerSandboxConfig

config = DockerSandboxConfig.from_file("configs/sandbox.json")
print(config.image, config.max_output_bytes)
~~~

There is no single load_config function for the whole folder. Each owner reads its file and validates the fields it understands. Relative asset paths in the Qwen config are resolved from the project root derived from the config file location.

## Editing safely

Change a field only after locating its consumer and tests. Keep resource values in the expected JSON types; do not put credentials or real applicant data in the synthetic portal config. A valid JSON parse does not prove that a local Docker image, model checkpoint, or tokenizer file exists. Tests for current consumers include tests/test_docker_sandbox.py, tests/test_portal_environment.py, tests/test_fake_website.py, and model loader coverage in tests/test_agent_runtime.py.

No tests were run for this README update.
