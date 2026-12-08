# Qwen3-4B-Instruct-2507 JAX backend

The 4B model is an explicitly selected backend. The existing Qwen3-0.6B config and default agent runtime remain unchanged. `configs/model/qwen3_4b.json` points at a local checkpoint directory and pins Hugging Face revision `cdbee75f17c01a7cc42f958dc650907174af0554`. The pinned repository uses three Safetensors shards, an index, and Qwen tokenizer assets. No model assets are downloaded automatically.

The loader reads `config.json` and `model.safetensors.index.json`, checks every required tensor name and shard header shape, then loads only the indexed tensors. It verifies all 36 layers and keeps the embedding as the sole tied LM-head parameter. On CPU the full 4B load is disabled by default. Runtime context and KV capacity are configured separately from the checkpoint's 262,144-token limit; the checked-in defaults are 2,048 tokens for each.

## Select through the existing backend entry point

```python
from models.qwen3_backend import load_shared_backend

backend = load_shared_backend(
    "tpu",
    config_path="configs/model/qwen3_4b.json",
    replica=0,
)
response = backend.generate(request)
```

The tokenizer implementation shared with Qwen3-0.6B reads the selected checkpoint's `tokenizer.json` and `tokenizer_config.json`. The Instruct-2507 template does not have a thinking-mode switch; generation uses its non-thinking format and adds no `<think>` tokens.

## Eight-chip inference

The config makes the execution choice explicit with `execution_mode: "tensor_parallel"` and `mesh_platform: "tpu"`. This target requires eight visible devices and builds the logical mesh `Mesh(devices.reshape(2, 4), ("replica", "model"))`. For an eight-CPU validation process, set `mesh_platform: "cpu"`; set `execution_mode: "single_device"` to instantiate and use one device without constructing a mesh. An optional `logical_device_order` list controls ordering by JAX device ID. Device process ownership and addressability are checked. The mesh records no physical connectivity. Each tensor-parallel backend with `replica=0` or `replica=1` binds to that row's four-device submesh, so two backend instances run on disjoint chips with separate KV state.

Checkpoint-oriented JAX partition specs use:

| Weights | Partition spec | Local dimensions on each of four model chips |
|---|---|---|
| Q/K/V, MLP gate/up | `P("model", None)` | Q `[1024,2560]`, K/V `[256,2560]`, gate/up `[2432,2560]` |
| Attention O, MLP down | `P(None, "model")` | O `[2560,1024]`, down `[2560,2432]` |
| Embedding/LM head | `P("model", None)` | embedding vocabulary shard `[37984,2560]` |
| Norms | `P()` | replicated |

Q/K/V produce local 8 query heads and 2 KV heads per chip. Attention O and MLP down use model-axis `psum` reductions. The vocabulary-parallel lookup masks to local rows and combines hidden vectors with `psum`; the tied output projection retains local vocabulary logits and greedy selection reduces only the maximum score and token ID. Hidden residuals are placed with `P("replica", None, None)`. KV arrays use `P(None, "replica", None, "model", None)`, keeping each row's requests and cache slots distinct.

The optional TPU test compares a complete synthetic transformer block against the unsharded JAX reference. Full-checkpoint block, prefill, decode, and two-row throughput still require the target TPU deployment and checkpoint files. No TPU validation is claimed from the local CPU environment.
