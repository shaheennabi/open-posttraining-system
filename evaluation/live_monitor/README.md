# OpenPTS live monitor

This is a separate, read-only localhost dashboard. It does not appear in agent prompts, receive conversation text, call models, or control orchestration.

## Start

Run the monitor in one VS Code terminal:

```powershell
python -m evaluation.live_monitor
```

It opens `http://127.0.0.1:8766`. Start the existing evaluation runner in another terminal. The runner writes progress to the same temporary JSONL path the monitor watches; override it with `--progress-file` on the runner and `--events` on the monitor if needed.

The dashboard updates while the run is active. It shows the current pipeline stage, scheduled and active agents, model/provider, per-request input/output/total tokens, exact OpenRouter response cost when supplied, message recipients and delivery status, tool names/results, verifier completion, artifact creation, and the event timeline. It never shows prompt or message contents.

The monitor binds only to localhost and uses the Python standard library. Progress events are stored under the operating system's temporary directory, not in the evaluation artifact or scenario files. When cost is not reported for a model response, that response is marked as unknown rather than zero.
