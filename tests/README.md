# Tests: behavior by contract boundary

This folder contains pytest cases for shared records and the implemented agent, model, tool, and environment paths. Many integration tests use deterministic fakes or mocked Docker calls, so they can run without every external service or Qwen inference.

## Run a focused group

~~~powershell
uv run pytest -q tests/test_orchestrator.py tests/test_message_board.py
~~~

Run all configured tests with:

~~~powershell
uv run pytest -q
~~~

Docker paths are opt-in. Read the tests' skip conditions and image requirements before setting RUN_DOCKER_INTEGRATION or RUN_STAGE8_DOCKER_INTEGRATION. A fake backend is not evidence of real model inference.

## Test map

| Area | Test files | Main behavior |
|---|---|---|
| Agent and context | test_agent_runtime.py, test_context_manager.py | Prompt request, output parsing, cross-turn history, result expiry and session behavior. |
| Communication | test_message_board.py | Directional/conditional rules, ordering, unread reads, cursor advancement, idempotency. |
| Episode flow | test_orchestrator.py, test_episode_integration.py | Schedule order, session reuse, dispatch, failures, pending results, cleanup. |
| Tool boundary | test_tools.py, test_browser_tools.py | Schemas, permission enforcement, argument validation, browser adapter behavior. |
| Environment and portal | test_environment.py, test_docker_sandbox.py, test_portal_environment.py, test_fake_website.py, test_portal_workflow.py | Observation isolation, lifecycle, synthetic application and browser flows. |
| Model internals | test_device.py, test_kv_cache.py, test_mask.py | JAX device selection/placement, generation cache and attention masks. |
| Numerical helper | test_loss_grad.py | Gradient behavior for the specific imported helper. |
| Trajectory placeholder | test_trajectory.py | Empty file; no trajectory API coverage. |
| Bounded diagnostic | test_stage12_1_diagnostic.py | Diagnostic evidence checks; read the script and flags before interpreting output. |

## Interpreting results

Read the fixture and assertions in the individual test. A fake runtime makes scheduling deterministic; a fake backend tests adapter behavior; mocked subprocess calls test only the specified host-side command sequence. Synthetic portal services and browser adapters can test integration without proving live browser or Docker behavior. Distinguish those results from a Qwen request executed on target hardware.

## Add tests beside changed behavior

Use synthetic inputs. Prefer focused success and failure cases for identity, permission, serialization, and cleanup. Keep expensive model, Docker, or external-service work explicitly opt-in and document prerequisites. Do not turn tests into production helpers.

No tests were run as part of this documentation update.
