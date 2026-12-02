# Checkpointing: reserved persistence area

This folder contains only .gitkeep. There is currently no checkpoint reader, writer, manager, format, command, or test under this package.

## Position in a future training flow

~~~mermaid
flowchart LR
  Learner[updated parameters and optimizer state] --> Save[checkpoint save]
  Save --> Metadata[versioned config and step metadata]
  Metadata --> Restore[checkpoint restore]
  Restore --> Learner
~~~

This is a planned persistence boundary. The existing models/download_model.py retrieves pretrained assets; it does not save optimizer state or resume training. Local Qwen weights under models/qwen are inference assets, not checkpoints produced by this project.

## Manual call status

There is no supported function to import. No current agent episode, rollout worker, or learner writes through this directory.

## Decisions for a future implementation

Define which state is saved (parameters, optimizer/scheduler, step, RNG, tokenizer/model identity), how schema versions are handled, and how writes remain atomic if interrupted. Restore should reject incompatible or incomplete data rather than silently creating partial state. The first implementation should have a round-trip test, bad-version test, missing-tensor test, and simulated interrupted-write test.
