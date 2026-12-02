# Local Qwen3 model assets

This folder is the local asset directory referenced by [the model config](../../configs/model/qwen3_0_6b.json). It contains downloaded Qwen3-0.6B weights and tokenizer/architecture files. The large files are local inputs to inference, not source code or training checkpoints.

## Expected files

| File | Use |
|---|---|
| model.safetensors | Pretrained model weights loaded by models.policy.load_model. |
| tokenizer.json | Tokenization vocabulary/merges loaded by Qwen3Tokenizer. |
| tokenizer_config.json | Tokenizer/chat-template metadata. |
| config.json | Architecture metadata validated by Qwen3Backend.from_config. |

The backend checks that the architecture config describes Qwen3 with the expected layer count and hidden size before loading. Keep these files from the same model revision.

## Load from the project

From the repository root, use the existing backend:

~~~python
from models.qwen3_backend import load_shared_backend

backend = load_shared_backend(device_backend="auto")
~~~

The loader reads the asset paths from configs/model/qwen3_0_6b.json and places model parameters on the selected JAX device. This directory alone does not expose a model API.

## Asset and Git handling

The weights are large downloaded artifacts and remain ignored by Git. This README is deliberately tracked so maintainers can see what belongs in the directory without adding the checkpoint/tokenizer binaries to the repository. Use models/download_model.py for asset retrieval and confirm the resulting files match the model config before running inference.
