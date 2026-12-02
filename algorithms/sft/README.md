# SFT: reserved supervised fine-tuning area

This directory reserves a place for supervised fine-tuning code. It is empty today: there is no dataset loader, loss, trainer, config schema, or CLI to call.

## Where supervised data would enter

~~~mermaid
flowchart LR
  Records[validated prompt and response records] --> Tokenizer[model tokenizer and template]
  Tokenizer --> Mask[target-token mask]
  Mask --> Loss[supervised token loss]
  Loss --> Learner[future optimizer update]
~~~

The task assets under tasks/ are not automatically SFT data, and models/ currently provides inference rather than an SFT training loop.

## Manual use

There is no importable API in this folder. Do not infer an SFT command from the directory name.

## Contract needed before implementation

Specify which messages form the prompt and target, how tool-call JSON is represented, where the Qwen chat template is applied, and which tokens the target mask excludes. Define whether loss is averaged per token or example and how padding is handled. A trainer should consume validated records and an explicit training config; it should not mutate the live agent registry or message board. Include a hand-checkable batch, prompt-token masking, padding, malformed-record and gradient tests before calling it implemented.
