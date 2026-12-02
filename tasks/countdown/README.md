# Countdown task data: empty split files

This directory currently contains train.jsonl and heldout.jsonl, but both files are zero bytes. There are no Countdown records, field schema, dataset loader, sampler, or task evaluator here yet.

## How it fits

~~~mermaid
flowchart LR
  Train[train.jsonl: empty] -. no reader .-> Env[environments/countdown: package marker]
  Heldout[heldout.jsonl: empty] -. no evaluator .-> Evaluation[future task evaluation]
~~~

The similarly named environments/countdown/ directory does not implement the task. Neither file is consumed by the agent episode path.

## Manual use

There is no supported API for reading or sampling these files. A JSONL reader would normally parse one JSON object per nonempty line, but no schema exists here, so do not assume field names or fabricate task records.

## When adding data

First define and document a record schema, split and leakage rules, and a validation command/test. Preserve the separate train/held-out files and add only valid synthetic examples. Then implement a task/environment path that can build an Observation and verify an answer from trusted state. Until those pieces exist, this folder is an empty data placeholder.
