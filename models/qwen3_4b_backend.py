"""Selectable Qwen3-4B Instruct backend; leaves the 0.6B default untouched."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from models.adapters import ModelBackend, ModelRequest, ModelResponse
from models.device import DeviceSelection, resolve_device
from models.qwen3_4b import KVCache, Qwen3Config, load_qwen3_parameters
from models.tokenizer import Qwen3Tokenizer


MODEL_NAME = "Qwen3-4B-Instruct-2507"
DEFAULT_BACKEND_CONFIG = Path(__file__).resolve().parents[1] / "configs/model/qwen3_4b.json"


class Qwen3_4BBackend:
    def __init__(self, config: Qwen3Config, params: dict[str, Any], tokenizer: Qwen3Tokenizer,
                 *, selection, max_context_length: int, kv_cache_capacity: int,
                 config_path: Path, use_chat_template: bool = True, enable_thinking: bool = False,
                 replica: int = 0, tensor_parallel=None, topology=None,
                 execution_mode: str = "single_device", execution_dtype: str = "bfloat16",
                 kv_cache_dtype: str = "bfloat16"):
        if execution_mode not in {"single_device", "tensor_parallel"}:
            raise ValueError("execution_mode must be 'single_device' or 'tensor_parallel'")
        if (execution_mode == "tensor_parallel") != (tensor_parallel is not None):
            raise ValueError("execution_mode must agree with tensor_parallel runner presence")
        self.config, self.params, self.tokenizer = config, params, tokenizer
        self.selection, self.config_path = selection, config_path
        self.max_context_length, self.kv_cache_capacity = max_context_length, kv_cache_capacity
        self.use_chat_template, self.enable_thinking = use_chat_template, enable_thinking
        self.replica = replica
        self.tensor_parallel, self.topology = tensor_parallel, topology
        self.execution_mode = execution_mode
        self.execution_dtype, self.kv_cache_dtype = execution_dtype, kv_cache_dtype

    @classmethod
    def from_config(cls, config_path: str | Path = DEFAULT_BACKEND_CONFIG, *, device_backend="auto", replica=0):
        path = Path(config_path).resolve()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("model_name") != MODEL_NAME:
            raise ValueError(f"backend config must target {MODEL_NAME}")
        if raw.get("enable_thinking", False) is not False:
            raise ValueError("Qwen3-4B-Instruct-2507 supports non-thinking mode only")
        execution_mode = raw.get("execution_mode")
        if execution_mode not in {"single_device", "tensor_parallel"}:
            raise ValueError("execution_mode must be 'single_device' or 'tensor_parallel'")
        root = path.parents[2]
        def asset(key):
            value = raw.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{key} must be a non-empty path")
            result = Path(value)
            return (result if result.is_absolute() else root / result).resolve()
        config_path = asset("architecture_config_path")
        index_path = asset("checkpoint_index_path")
        tokenizer_path = asset("tokenizer_path")
        tokenizer_config_path = asset("tokenizer_config_path")
        for f in (config_path, index_path, tokenizer_path, tokenizer_config_path):
            if not f.is_file():
                raise FileNotFoundError(f"Qwen3-4B asset missing: {f}")
        selection = resolve_device(device_backend)
        revision = raw.get("checkpoint_revision")
        execution_dtype = raw.get("execution_dtype", "bfloat16")
        kv_cache_dtype = raw.get("kv_cache_dtype", execution_dtype)
        allowed_dtypes = {"bfloat16", "float16", "float32"}
        if execution_dtype not in allowed_dtypes or kv_cache_dtype not in allowed_dtypes:
            raise ValueError(f"execution and KV-cache dtypes must be one of {sorted(allowed_dtypes)}")
        mesh = topology = None
        tensor_parallel = None
        if execution_mode == "tensor_parallel":
            mesh_platform = raw.get("mesh_platform", "tpu")
            if mesh_platform not in {"tpu", "cpu", "gpu"}:
                raise ValueError("mesh_platform must be one of 'tpu', 'gpu', or 'cpu'")
            if device_backend == "auto":
                selection = resolve_device(mesh_platform)
            if device_backend not in {"auto", mesh_platform}:
                raise ValueError(f"tensor_parallel execution requires device_backend={mesh_platform!r}")
            order = raw.get("logical_device_order")
            if mesh_platform == "gpu":
                if replica != 0:
                    raise ValueError("the two-GPU mesh has one replica; replica must be 0")
                if execution_dtype != "float16" or kv_cache_dtype != "float16":
                    raise ValueError("GPU tensor parallelism requires explicit float16 execution and KV-cache dtypes")
                from distributed.gpu_mesh import create_gpu_inference_mesh
                mesh, topology = create_gpu_inference_mesh(
                    device_order=tuple(order) if order is not None else None)
            else:
                if replica not in (0, 1):
                    raise ValueError("TPU/CPU replica must be 0 or 1")
                from distributed.tpu_mesh import create_inference_mesh, select_replica_mesh
                mesh, topology = create_inference_mesh(
                    device_order=tuple(order) if order is not None else None, platform=mesh_platform)
                mesh = select_replica_mesh(mesh, replica)
            if selection.platform != mesh_platform:
                raise ValueError(f"selected JAX device platform is {selection.platform!r}, but config requires {mesh_platform!r}")
            selection = DeviceSelection(device_backend, mesh_platform, mesh.devices[0, 0], int(mesh.devices.size))
            config, params = load_qwen3_parameters(config_path, index_path, revision=revision, mesh=mesh,
                                                   execution_dtype=execution_dtype)
        else:
            if selection.platform == "cpu" and not raw.get("allow_cpu_inference", False):
                raise RuntimeError("full Qwen3-4B loading on CPU is disabled; configure a TPU/GPU or explicitly set allow_cpu_inference")
            config, params = load_qwen3_parameters(config_path, index_path, revision=revision,
                                                   device=selection.device, execution_dtype=execution_dtype)
        context = int(raw.get("max_context_length", config.max_position_embeddings))
        capacity = int(raw.get("kv_cache_capacity", min(context, 2048)))
        if not 0 < capacity <= context <= config.max_position_embeddings:
            raise ValueError("context and KV cache lengths exceed checkpoint limits")
        tokenizer = Qwen3Tokenizer(tokenizer_path, tokenizer_config_path=tokenizer_config_path)
        if mesh is not None:
            from models.tensor_parallel import TensorParallelQwen3
            dtype_map = {"bfloat16": jnp.bfloat16, "float16": jnp.float16, "float32": jnp.float32}
            tensor_parallel = TensorParallelQwen3(config, params, mesh, cache_capacity=capacity,
                                                  cache_dtype=dtype_map[kv_cache_dtype])
        return cls(config, params, tokenizer, selection=selection, max_context_length=context,
                   kv_cache_capacity=capacity, config_path=path,
                   use_chat_template=raw.get("use_chat_template", True),
                   enable_thinking=raw.get("enable_thinking", False), replica=replica,
                   tensor_parallel=tensor_parallel, topology=topology,
                   execution_mode=execution_mode, execution_dtype=execution_dtype,
                   kv_cache_dtype=kv_cache_dtype)

    @property
    def observability_metadata(self):
        return {"backend": type(self).__name__, "model_name": MODEL_NAME,
                "device": f"{self.selection.platform}:{self.selection.device.id}",
                "requested_device": self.selection.requested_backend,
                "replica": self.replica}

    def _parameter_placement(self):
        """Summarize actual parameter shard placement without estimating allocation."""
        by_device = {}
        sharding_specs = {}
        leaves, _ = jax.tree_util.tree_flatten_with_path(self.params)
        for path, value in leaves:
            sharding = getattr(value, "sharding", None)
            if sharding is None:
                continue
            spec = str(getattr(sharding, "spec", "unavailable"))
            sharding_specs[spec] = sharding_specs.get(spec, 0) + 1
            for shard in getattr(value, "addressable_shards", ()):
                device = shard.device
                key = f"{device.platform}:{device.id}"
                entry = by_device.setdefault(key, {"platform": str(device.platform),
                    "device_id": int(device.id), "device_kind": getattr(device, "device_kind", None),
                    "parameter_shard_count": 0, "parameter_bytes": 0})
                entry["parameter_shard_count"] += 1
                entry["parameter_bytes"] += int(getattr(shard.data, "nbytes", 0))
        return {"measurement": "sum of addressable parameter shard buffer sizes; excludes runtime/allocator overhead",
                "by_device": [by_device[key] for key in sorted(by_device)],
                "sharding_spec_tensor_counts": sharding_specs}

    @property
    def configuration_metadata(self):
        return {**self.observability_metadata, "checkpoint_revision": self.config.checkpoint_revision,
                "configuration_ref": str(self.config_path),
                "configuration_sha256": hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
                "checkpoint_dtype": self.config.torch_dtype, "execution_dtype": self.execution_dtype,
                "kv_cache_dtype": self.kv_cache_dtype,
                "max_context_length": self.max_context_length, "kv_cache_capacity": self.kv_cache_capacity,
                "replica": self.replica, "decoding": "greedy",
                "execution_mode": self.execution_mode,
                "logical_device_order": ",".join(self.topology.logical_device_order) if self.topology else None,
                "physical_connectivity": "unknown" if self.topology else None,
                "parameter_placement": self._parameter_placement()}

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest")
        ids = (self.tokenizer.encode_chat(request.prompt, add_generation_prompt=True, enable_thinking=False)
               if self.use_chat_template else self.tokenizer.encode(request.prompt, chat_wrapped=False))
        if len(ids) + request.generation.max_new_tokens > self.max_context_length:
            raise ValueError("prompt plus generation exceeds configured max_context_length")
        if len(ids) + request.generation.max_new_tokens > self.kv_cache_capacity:
            raise ValueError("prompt plus generation exceeds configured KV cache capacity")
        if self.tensor_parallel is not None:
            self.tensor_parallel.reset()
            rows = [ids] * self.tensor_parallel.replica_count
            logits = self.tensor_parallel.forward(rows)
            next_ids = jax.device_get(self.tensor_parallel.greedy_next(logits)).tolist()
            generated = []
            stopped = False
            token = int(next_ids[0])
            for _ in range(request.generation.max_new_tokens):
                if token in self.tokenizer.stop_token_ids:
                    stopped = True
                    break
                generated.append(token)
                if len(generated) == request.generation.max_new_tokens:
                    break
                logits = self.tensor_parallel.forward([[token]] * self.tensor_parallel.replica_count)
                next_ids = jax.device_get(self.tensor_parallel.greedy_next(logits)).tolist()
                token = int(next_ids[0])
            result = self.tokenizer.decode(generated, skip_special_tokens=True)
            return ModelResponse(result, len(ids), len(generated),
                                 "stop_token" if stopped else "max_new_tokens",
                                 {**self.observability_metadata, "replica": self.replica,
                                  "checkpoint_revision": self.config.checkpoint_revision,
                                  "kv_cache_capacity": self.kv_cache_capacity, "decoding": "greedy",
                                  "execution_mode": "tensor_parallel"})
        dtype_map = {"bfloat16": jnp.bfloat16, "float16": jnp.float16, "float32": jnp.float32}
        cache_dtype = dtype_map[self.kv_cache_dtype]
        cache = KVCache(self.config, max_cache_length=self.kv_cache_capacity,
                        dtype=cache_dtype, device=self.selection.device)
        cache.key = jnp.zeros((self.config.num_hidden_layers, 1, self.kv_cache_capacity,
                               self.config.num_key_value_heads, self.config.head_dim),
                              dtype=cache_dtype, device=self.selection.device)
        # Prefill uses only real tokens, so padding cannot pollute cache positions.
        logits = cache.run(jnp.asarray([ids], dtype=jnp.int32, device=self.selection.device), self.params, self.config)
        token = int(jnp.argmax(logits[0, -1]))
        generated = []
        stopped = False
        for _ in range(request.generation.max_new_tokens):
            if token in self.tokenizer.stop_token_ids:
                stopped = True
                break
            generated.append(token)
            if len(generated) == request.generation.max_new_tokens:
                break
            logits = cache.run(jnp.asarray([[token]], dtype=jnp.int32, device=self.selection.device), self.params, self.config)
            token = int(jnp.argmax(logits[0, -1]))
        result = self.tokenizer.decode(generated, skip_special_tokens=True)
        return ModelResponse(result, len(ids), len(generated), "stop_token" if stopped else "max_new_tokens",
                             {**self.observability_metadata, "replica": self.replica,
                              "checkpoint_revision": self.config.checkpoint_revision,
                              "kv_cache_capacity": self.kv_cache_capacity, "decoding": "greedy"})


def load_shared_backend(*, config_path: str | Path = DEFAULT_BACKEND_CONFIG, device_backend="auto", replica=0) -> ModelBackend:
    """Factory for explicit Qwen3-4B selection; caller must opt into this model config."""
    return Qwen3_4BBackend.from_config(config_path, device_backend=device_backend, replica=replica)

