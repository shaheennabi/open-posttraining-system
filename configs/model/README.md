# Model config: Qwen3-0.6B backend settings

This directory contains the Qwen3-0.6B default selection and explicit Qwen3-4B execution profiles. The files name checkpoint/tokenizer assets and chat formatting flags consumed by the model backends; they do not contain model weights.

## Fields in the JSON

| Field | Current purpose |
|---|---|
| model_name | Must identify the supported Qwen3-0.6B architecture. |
| checkpoint_path | Local safetensors weights path. |
| tokenizer_path | Local tokenizer JSON path. |
| tokenizer_config_path | Local tokenizer configuration path. |
| architecture_config_path | Local model config used to check Qwen3 type, layer count, hidden size, and RoPE settings. |
| use_chat_template | Whether the backend formats the request using the Qwen chat template. |
| enable_thinking | Whether the chat template enables the model's thinking mode. |

The four paths point under models/qwen/ by default. Those downloaded assets are ignored by Git and must exist on the machine that loads the backend.

## Qwen3-4B profiles

| File | Execution target | Precision | Mesh |
|---|---|---|---|
| [qwen3_4b.json](qwen3_4b.json) | TPU | BF16 weights and KV cache | 2 replicas × 4 model shards |
| [qwen3_4b_t4.json](qwen3_4b_t4.json) | Two local GPUs, intended for Tesla T4 | FP16 weights and KV cache, FP32 accumulation for sensitive operations | 1 replica × 2 model shards |

Both profiles point to the same pinned Qwen3-4B checkpoint. The GPU profile requires two local JAX GPUs and does not silently fall back to CPU. Use the existing Kaggle runner with `--device-backend gpu --model-config configs/model/qwen3_4b_t4.json` to select it. A CPU sharding validation is available; it does not claim physical T4 validation.

## Load it

~~~python
from models.qwen3_backend import Qwen3Backend

backend = Qwen3Backend.from_config(
    "configs/model/qwen3_0_6b.json",
    device_backend="auto",
)
~~~

The return is a loaded backend after device selection, model loading, and tokenizer construction. Missing assets raise FileNotFoundError. Malformed JSON, unsupported model identity/architecture, or invalid paths raise ValueError. AgentRuntime normally uses load_shared_backend() so the same weights are reused for later agents.

## Change and verify

Keep paths resolvable relative to the repository root derived from the JSON location. Do not change model_name while leaving checkpoint architecture mismatched. A mocked loader test checks config validation; only an actual generation request confirms that checkpoint and tokenizer work together on the selected hardware. This file selects the current baseline, not a multi-model registry.
