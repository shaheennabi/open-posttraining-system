# Stage 16: Model-driven pilot progress

## Current status

Stage 16.2 added a portable, fail-closed accelerator pilot runner. The
infrastructure is ready to resume, but the planned B/C model-driven evaluation
has not been run. There are no verified task-completion results, condition
comparisons, or research conclusions.

The next planned evaluation environment is Kaggle TPU. Repeat the real-model
preflight there first. Only after it passes should the unchanged paired
70-turn experiment be started.

## Progress reported from Lightning AI

The following accelerator progress was reported by the user after work on a
Lightning AI machine. It is useful project history, but the execution logs or
result bundle were not available in this checkout for independent artifact
verification. No unreported latency, token count, action, or task outcome is
inferred here.

| User-reported progress | Reported value |
|---|---|
| Environment | Lightning AI, NVIDIA Tesla T4 |
| JAX / jaxlib | 0.12.1 / 0.12.1 |
| JAX device | Detected and executed on `gpu:0` |
| Model assets | Qwen3-0.6B assets downloaded |
| Loaded model | 596,049,920 parameters, BF16, on `gpu:0` |
| Portability issue | A Windows/Linux fixture path issue was identified and corrected |
| Model preflight | The user subsequently reported that it completed |

The completion report did not include a transferable diagnostic bundle or
preflight metrics. The local bundles found during this cleanup were from the
Windows CPU-only preflight attempts, and those bundles are being removed. The
repository therefore retains the progress report above as user-reported, not
as a verified Stage 16.2 result artifact.

## Verified implementation and local evidence

The repository contains the reusable Stage 16.2 runner, Qwen-backed in-process
portal adapter, fixed paired experiment specification, runbook, and permanent
tests. The pair still declares condition B (`multi_agent_no_communication`)
and condition C (`permissioned_multi_agent`) with the existing 70-turn
schedule for each condition.

Before cleanup, two local result bundles recorded only that the Windows host
could not initialize JAX TPU; it exposed CPU only. They do not verify the
reported Lightning GPU execution. The downloaded Qwen3 files were present in
the ignored local asset directory, but are removed by this cleanup and will be
downloaded again in the Kaggle environment.

The task-suite loader now normalizes Windows-style fixture separators before
resolving paths. A permanent regression test loads both base and variant
fixtures using backslash references, so the same JSON suite works when it is
moved between Windows and Linux.

## Experimental status and limitations

- Condition B: not run.
- Condition C: not run.
- Paired 70-turn experiment: not executed.
- Verified B/C task-completion outcomes: none.
- Verifier comparison and Stage 15.3 comparability verdict: none.
- Research conclusions about communication or model behavior: none.
- Kaggle TPU execution: planned, not yet performed.

The preflight verifies accelerator selection, model loading and placement, and
one real parsed and validated action. Passing preflight alone does not run the
portal task or establish task completion. The full experiment must preserve
the existing task, fixture, prompts, tools, permissions, environment setup,
model settings, verifiers, evidence policy, and 70-turn schedule. Review the
[Stage 16.2 accelerator runbook](STAGE16_ACCELERATOR_RUNBOOK.md) for setup,
commands, and result handling.

## Earlier CPU diagnostic history

Earlier Stage 16 notes recorded one real Qwen3-0.6B CPU generation through the
runtime, action parser, and action validator. The recorded action was
`send_message`, with parsing and validation passing; that single turn did not
exercise message delivery, tool dispatch, an episode, or either B/C condition.
A later CPU generation was stopped after more than 16 minutes while memory
use grew. These observations motivated accelerator execution, but do not count
as an evaluation result.
