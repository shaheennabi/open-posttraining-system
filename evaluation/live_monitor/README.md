# OpenPTS live monitor

This is a separate, read-only localhost dashboard. It does not appear in agent prompts, receive conversation text, call models, or control orchestration.

## Start

Run the monitor in one VS Code terminal:

```powershell
python -m evaluation.live_monitor
```

It opens `http://127.0.0.1:8766`. Start the existing evaluation runner in another terminal. The runner writes progress to the same temporary JSONL path the monitor watches; override it with `--progress-file` on the runner and `--events` on the monitor if needed.

The dashboard updates while the run is active. The large **Inside the evaluation harness** panel gives one overview of the run: setup stages, all ten registered agents and their current states, scheduler/model requests, agent-to-agent delivery routes, and environment/tool work. This shows what OpenPTS has started, what is in progress, and what has finished. It uses event metadata only; it never shows prompt or message contents.

The dashboard also shows an elapsed episode timer, which starts on `episode_started` and freezes on `episode_finished`, along with the model/provider, per-request input/output/total tokens, exact OpenRouter response cost when supplied, verifier completion, artifact creation, and the run timeline. Cost is unknown when a response does not report it.

The monitor binds only to localhost and uses the Python standard library. Progress events are stored under the operating system's temporary directory, not in the evaluation artifact or scenario files. When cost is not reported for a model response, that response is marked as unknown rather than zero.
