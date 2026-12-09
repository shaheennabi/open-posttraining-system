# Qwen3-4B-Instruct-2507 JAX backend

The 4B model is an explicitly selected backend. The existing Qwen3-0.6B config and default agent runtime remain unchanged. `configs/model/qwen3_4b.json` points at a local checkpoint directory and pins Hugging Face revision `cdbee75f17c01a7cc42f958dc650907174af0554`. The pinned repository uses three Safetensors shards, an index, and Qwen tokenizer assets. No model assets are downloaded automatically.

The loader reads `config.json` and `model.safetensors.index.json`, checks every required tensor name and shard header shape, then loads only the indexed tensors. It verifies all 36 layers and keeps the embedding as the sole tied LM-head parameter. On CPU the full 4B load is disabled by default. Runtime context and KV capacity are configured separately from the checkpoint's 262,144-token limit; the checked-in Qwen3-4B profiles use 8,192 tokens so the original Kashmir agent profiles fit without truncating or rewriting them.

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

## Two Tesla T4 GPUs

`configs/model/qwen3_4b_t4.json` is the two-GPU execution profile. It uses the same pinned checkpoint and tokenizer paths as the TPU profile, with a `(replica=1, model=2)` mesh. It requires exactly two local JAX GPUs in one process; there is no CPU fallback. The profile sets model weights and the KV cache to FP16. FP16 activations use FP32 accumulation for dense products, attention softmax/value accumulation, and the gated MLP product. RMSNorm reductions, tied vocabulary logits, and greedy token selection use FP32.

The target is two Tesla T4 devices (compute capability 7.5). T4 does not provide BF16 Tensor Core execution, so this profile converts the BF16 checkpoint tensors to FP16 as they load. The checkpoint files remain unchanged. Local CPU validation runs the same two-way sharding and compares its outputs and token choices with unsharded JAX; this is a software check, not a substitute for running on two physical T4s.

For a new Linux development environment, the repository provides the `.[gpu]` and `.[gpu-cuda12]` extras; select the extra compatible with the installed driver/runtime. On Kaggle, inspect the preinstalled JAX/jaxlib versions and `nvidia-smi` first. The runner deliberately does not install or upgrade JAX/CUDA; GPU discovery through JAX is the compatibility check and fails with diagnostics when the active build cannot reach the GPUs.

Run the existing runner in smoke mode:

```bash
python scripts/kaggle/run_qwen3_4b_evaluation.py --mode smoke --device-backend gpu --model-config configs/model/qwen3_4b_t4.json
```

Use `--mode full --device-backend gpu --model-config configs/model/qwen3_4b_t4.json` to run both evaluations. Two-way sharding, the model-axis collective, and device topology are checked before loading. The preflight report records JAX package versions, GPU identity/capability, driver and free memory reported by `nvidia-smi`, device ordering, and the collective result. If the checkpoint and tokenizer assets are already complete and validated, disk preflight does not reserve another checkpoint download. The first real T4 execution is still required to validate CUDA/JAX compatibility, memory headroom, compilation, and end-to-end generation on that hardware.

The FP16 weights are approximately 4.02 GB per GPU when evenly sharded (8.045 GB decimal total); the full 8,192-token FP16 KV cache is about 576 MiB per GPU. These are tensor-size estimates, not observed allocations, and exclude activations, compiler temporaries, and allocator overhead. The smoke diagnostics record actual parameter shard-buffer byte counts and point-in-time `nvidia-smi` memory snapshots; they do not claim peak-memory measurements.

For the final eight-device TPU evaluation, use the existing TPU profile and runner:

```bash
python scripts/kaggle/run_qwen3_4b_evaluation.py --mode full --device-backend tpu --model-config configs/model/qwen3_4b.json
```

Validation status: the two-way mesh and FP16-path math are CPU-tested using forced logical JAX CPU devices. No physical T4 GPU or Kaggle TPU hardware run has been performed for this change.
