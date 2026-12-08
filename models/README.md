# Models: Qwen3 inference and a provider-neutral boundary

The models package contains the local Qwen3-0.6B implementation plus the provider-neutral generation contract used by agents. Every agent can share one loaded set of weights; each request still carries that agent's independent rendered prompt and context.

## Inference path

~~~mermaid
flowchart LR
  Runtime[AgentRuntime] --> Request[ModelRequest: prompt and options]
  Request --> Interface[ModelBackend.generate]
  Interface --> Qwen[Qwen3Backend]
  Interface --> Qwen4[Qwen3-4B backend (explicit config)]
  Qwen --> Device[resolve_device selects one JAX device]
  Qwen --> Tokenizer[Qwen3Tokenizer]
  Qwen --> Weights[load_model and local safetensors]
  Qwen --> Decode[generate_text and request-local KVCache]
  Decode --> Response[ModelResponse]
  Response --> Runtime
~~~

The model backend does not own agent identity, message history, or episode state. These are rendered by the caller into each ModelRequest. The shared weights and request-local prompt/cache are separate concerns.

## Files

- [adapters.py](adapters.py): GenerationConfig, ModelRequest, ModelResponse, ModelBackend.
- [qwen3_backend.py](qwen3_backend.py): reads the model config, selects a device, loads model/tokenizer, and exposes greedy generation.
- [device.py](device.py): DeviceSelection, resolve_device, place_parameter_tree.
- [policy.py](policy.py): loads safetensors, stacks layers, places the parameter tree, returns a forward callable.
- [qwen3.py](qwen3.py): Qwen3 decoder forward pass and transformer operations.
- [tokenizer.py](tokenizer.py): local tokenizer and chat template.
- [text_generation.py](text_generation.py), [kv_cache.py](kv_cache.py): greedy decoding and one-generation KV storage.
- [reference.py](reference.py): reference comparison helpers.
- [flash_attention.py](flash_attention.py): standalone Pallas experiment; not used in the Qwen3 forward path.
- [download_model.py](download_model.py): downloads pretrained model assets; it is not training checkpoint management.
- qwen/ is the local ignored asset folder. The backend expects files named in configs/model/qwen3_0_6b.json.

## Call the backend

~~~python
from models.adapters import GenerationConfig, ModelRequest
from models.qwen3_backend import load_shared_backend

backend = load_shared_backend(device_backend="auto")
response = backend.generate(
    ModelRequest(
        prompt="Write a short greeting.",
        generation=GenerationConfig(max_new_tokens=32),
    )
)
print(response.generated_text)
print(response.input_tokens, response.output_tokens, response.finish_reason)
~~~

This requires JAX and the local weights/tokenizer/config assets. device_backend may be auto, gpu, tpu, or cpu. auto uses the first device JAX exposes. An explicit unavailable backend raises ValueError instead of falling back. Once loaded, the shared backend stays on that device for the process; restart to switch.

## Main callable contracts

| Call | Input | Output and failure behavior |
|---|---|---|
| GenerationConfig(max_new_tokens=128) | Nonnegative integer token cap | Frozen options; bool, non-int and negative values are rejected. |
| ModelRequest(prompt, generation=...) | Nonempty rendered prompt and GenerationConfig | Frozen model input record. |
| backend.generate(request) | ModelRequest | ModelResponse: generated_text, input/output token counts, finish_reason, scalar metadata. |
| Qwen3Backend.from_config(config_path=..., device_backend="auto") | JSON path plus device selection | Loads one Qwen3 0.6B backend. Missing assets raise FileNotFoundError; invalid or unsupported architecture config raises ValueError. |
| load_shared_backend(device_backend="auto") | Optional selected backend | Process-wide backend reused by later callers. Conflicting explicit device selection raises ValueError. |
| load_shared_backend(device_backend="auto", config_path="configs/model/qwen3_4b.json", replica=0) | Explicit Qwen3-4B config | Loads the separate Instruct-2507 backend; the default config continues to select Qwen3-0.6B. See [Qwen3-4B setup](qwen3-4b/README.md). |
| resolve_device(backend="auto") | auto, gpu, tpu, or cpu | DeviceSelection for the chosen JAX device; unavailable explicit target raises ValueError. |
| place_parameter_tree(params, device) | JAX parameter pytree and target device | Same structure placed through jax.device_put. |
| load_model(model_path, rope_theta=1_000_000, device=None) | Safetensors path, RoPE theta, optional JAX device | Forward callable; auto-selects a device if omitted. |
| generate_text(prompt, model, tokenizer, ...) | Prompt, forward callable, tokenizer, decode flags | Text; with return_metadata=True returns (text, metadata). |
| KVCache(...) | Layer/head dimensions, initial capacity and optional device | Cache with ensure_capacity(T), set_cache(key, value, T), get_kv_cache(). Cache state is per generation, not cross-agent conversation. |

## Tokenizer and asset-download calls

For explicit text handling, construct Qwen3Tokenizer with the local tokenizer_path and optional tokenizer_config_path. encode(text, chat_wrapped=None) returns token IDs; decode(token_ids, skip_special_tokens=False) returns text. apply_chat_template(messages, tools=None, add_generation_prompt=False, enable_thinking=None) returns formatted chat text, while encode_chat(user_msg, add_generation_prompt=True, enable_thinking=False, tools=None) formats and encodes a single chat input. Normal agent use goes through Qwen3Backend rather than manually creating model inputs.

download_model(repo_id="Qwen/Qwen3-0.6B", local_dir=None) retrieves the supported asset files and returns the local download path. The command-line form is uv run python -m models.download_model; it uses the default repository and models/qwen/ destination. This downloads pretrained inference assets and does not save a fine-tuned training checkpoint.

## Hardware boundary

resolve_device selects one device and load_model places the parameter tree there. This is single-device placement, not sharding. DeviceSelection.to_dict() provides diagnostic metadata. A successful selection or fake-backend test does not show that a real generation completed; inspect the actual generation result and device placement on the target machine. Cross-device output comparisons are not automated.

Earlier Stage 16 notes recorded one real `Qwen3-0.6B` CPU generation through
the runtime, parser, and action validator. This was a single runtime-to-action
diagnostic, not an episode or the paired communication experiment. A later CPU
call was stopped after more than 16 minutes as memory use rose. The user later
reported a successful Qwen3 model preflight on a Lightning AI Tesla T4; the
GPU run records are not present here for independent verification. The
[evaluation progress report](../evaluation/stage16_model_pilot.md) separates
that report from verified repository artifacts and documents the next Kaggle
TPU run.

The accelerator pilot entrypoint uses the same backend and can report scalar
parameter count/dtype and the actual parameter, input, logits, and request-local
KV-cache devices. Per-call trajectory records also include the requested and
actual device. These diagnostics do not change decoding or cache behavior;
remote accelerator placement is considered verified only after a real run
records matching device values. See the [accelerator runbook](../evaluation/STAGE16_ACCELERATOR_RUNBOOK.md).

## Tests and changes

Relevant tests include tests/test_device.py, tests/test_kv_cache.py, tests/test_mask.py, and tests/test_loss_grad.py. No tests were run for this README update.

Keep the public boundary as ModelBackend.generate(ModelRequest) -> ModelResponse. The runtime owns agent-specific prompt construction; the model package owns tokenization, forward inference, and decode cache. Update tests and this guide when that call contract changes.

