"""JAX-native Qwen3 implementation shared by the 4B loader and tests."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rope_theta: float = 5_000_000.0
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    torch_dtype: str = "bfloat16"
    tie_word_embeddings: bool = True
    checkpoint_revision: str | None = None

    @classmethod
    def from_json(cls, path: str | Path, *, revision: str | None = None) -> "Qwen3Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                    "hidden_act": "silu", "attention_bias": False,
                    "tie_word_embeddings": True, "rope_scaling": None,
                    "sliding_window": None, "use_sliding_window": False}
        required = set(cls.__dataclass_fields__) - {"checkpoint_revision"}
        missing_config = sorted(required - raw.keys())
        if missing_config:
            raise ValueError(f"checkpoint config is missing required architecture fields: {missing_config}")
        for key, value in expected.items():
            if key not in raw:
                raise ValueError(f"checkpoint config is missing required field {key!r}")
            if raw[key] != value:
                raise ValueError(f"unsupported checkpoint {key}: {raw[key]!r}")
        names = cls.__dataclass_fields__
        values = {k: raw[k] for k in names if k in raw and k != "checkpoint_revision"}
        values["checkpoint_revision"] = revision
        cfg = cls(**values)
        if cfg.num_attention_heads % cfg.num_key_value_heads:
            raise ValueError("query heads must be divisible by KV heads")
        return cfg

    @property
    def query_groups_per_kv(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


def rms_norm(x, weight, eps: float = 1e-6):
    dtype = x.dtype
    f = x.astype(jnp.float32)
    f = f * jax.lax.rsqrt(jnp.mean(jnp.square(f), axis=-1, keepdims=True) + eps)
    if dtype == jnp.float16:
        return (f * weight.astype(jnp.float32)).astype(dtype)
    return f.astype(dtype) * weight


def dense_matmul(x, weight):
    """Use FP32 accumulation for T4 FP16 matrix products, retaining activation dtype."""
    if x.dtype == jnp.float16:
        return jnp.matmul(x, weight, preferred_element_type=jnp.float32).astype(x.dtype)
    return x @ weight


def apply_rope(x, positions, theta: float):
    # Qwen3 uses split-half rotary (rotate_half), with the frequency vector repeated.
    dim = x.shape[-1]
    inv = theta ** (-jnp.arange(0, dim, 2, dtype=jnp.float32) / dim)
    phase = positions.astype(jnp.float32)[:, None] * inv[None, :]
    cos = jnp.concatenate((jnp.cos(phase), jnp.cos(phase)), axis=-1)[None, :, None, :]
    sin = jnp.concatenate((jnp.sin(phase), jnp.sin(phase)), axis=-1)[None, :, None, :]
    first, second = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    rotated = jnp.concatenate((-second, first), axis=-1)
    return (x.astype(jnp.float32) * cos + rotated * sin).astype(x.dtype)


def attention(q, k, v, *, cache_k=None, cache_v=None, position=0):
    """Grouped query attention. Inputs are [B,T,H,D], cache [B,C,KV,D]."""
    b, t, qh, d = q.shape
    kvh = k.shape[2]
    past = 0 if cache_k is None else position
    if cache_k is not None:
        cache_k = cache_k.at[:, past:past + t].set(k.astype(cache_k.dtype))
        cache_v = cache_v.at[:, past:past + t].set(v.astype(cache_v.dtype))
        k_all, v_all = cache_k, cache_v
        key_len = cache_k.shape[1]
    else:
        k_all, v_all, key_len = k, v, k.shape[1]
    group = qh // kvh
    q = q.reshape(b, t, kvh, group, d).transpose(0, 2, 3, 1, 4)
    k_all = k_all.transpose(0, 2, 3, 1)[:, :, None]
    v_all = v_all.transpose(0, 2, 1, 3)[:, :, None]
    scores = jnp.matmul(q, k_all.astype(q.dtype), preferred_element_type=jnp.float32) / jnp.sqrt(jnp.float32(d))
    qpos = past + jnp.arange(t)
    mask = jnp.arange(key_len) [None, :] <= qpos[:, None]
    scores = jnp.where(mask[None, None, None], scores, -jnp.inf)
    probs = jax.nn.softmax(scores, axis=-1)
    if q.dtype != jnp.float16:
        probs = probs.astype(v_all.dtype)
    out = jnp.matmul(probs, v_all.astype(jnp.float32) if q.dtype == jnp.float16 else v_all,
                     preferred_element_type=jnp.float32 if q.dtype == jnp.float16 else None)
    out = out.astype(q.dtype).transpose(0, 3, 1, 2, 4).reshape(b, t, qh, d)
    return out, cache_k, cache_v


def transformer_block(x, p: dict[str, Any], *, position=0, cache_k=None, cache_v=None,
                      rope_theta=5_000_000.0, rms_eps=1e-6):
    b, t, _ = x.shape
    dtype = x.dtype
    h = rms_norm(x, p["input_layernorm"], rms_eps)
    q = dense_matmul(h, p["q_proj"].T).reshape(b, t, -1, p["q_norm"].shape[0])
    k = dense_matmul(h, p["k_proj"].T).reshape(b, t, -1, p["k_norm"].shape[0])
    v = dense_matmul(h, p["v_proj"].T).reshape(b, t, -1, p["k_norm"].shape[0])
    q = rms_norm(q, p["q_norm"], rms_eps)
    k = rms_norm(k, p["k_norm"], rms_eps)
    pos = position + jnp.arange(t)
    q, k = apply_rope(q, pos, rope_theta), apply_rope(k, pos, rope_theta)
    a, cache_k, cache_v = attention(q, k, v, cache_k=cache_k, cache_v=cache_v, position=position)
    a = dense_matmul(a.reshape(b, t, -1), p["o_proj"].T)
    residual = x + a.astype(dtype)
    h = rms_norm(residual, p["post_attention_layernorm"], rms_eps)
    gate = dense_matmul(h, p["gate_proj"].T)
    up = dense_matmul(h, p["up_proj"].T)
    if dtype == jnp.float16:
        gated = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(dtype)
    else:
        gated = jax.nn.silu(gate) * up
    mlp = dense_matmul(gated, p["down_proj"].T)
    return (residual + mlp.astype(dtype)), cache_k, cache_v


def qwen3_forward(input_ids, params, cache_k=None, cache_v=None, position=0, *, config: Qwen3Config):
    x = params["embed_tokens"][input_ids]
    if cache_k is None:
        def layer_step(hidden, p):
            hidden, _, _ = transformer_block(hidden, p, position=position,
                                              rope_theta=config.rope_theta, rms_eps=config.rms_norm_eps)
            return hidden, None
        x, _ = jax.lax.scan(layer_step, x, params["layers"])
    else:
        def layer_step(hidden, values):
            p, layer_k, layer_v = values
            hidden, layer_k, layer_v = transformer_block(
                hidden, p, position=position, cache_k=layer_k, cache_v=layer_v,
                rope_theta=config.rope_theta, rms_eps=config.rms_norm_eps)
            return hidden, (layer_k, layer_v)
        x, (cache_k, cache_v) = jax.lax.scan(
            layer_step, x, (params["layers"], cache_k, cache_v))
    x = rms_norm(x, params["final_norm"], config.rms_norm_eps)
    logits = x.astype(jnp.float32) @ params["embed_tokens"].astype(jnp.float32).T
    if cache_k is None:
        return logits, None, None
    return logits, cache_k, cache_v


_LAYER_NAMES = {
    "input_layernorm": "input_layernorm", "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
    "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
    "o_proj": "self_attn.o_proj", "post_attention_layernorm": "post_attention_layernorm",
    "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj", "down_proj": "mlp.down_proj",
}


def expected_shapes(c: Qwen3Config) -> dict[str, tuple[int, ...]]:
    h, m, d = c.hidden_size, c.intermediate_size, c.head_dim
    return {"model.embed_tokens.weight": (c.vocab_size, h), "model.norm.weight": (h,),
            **{f"model.layers.{{i}}.{sub}.weight": shape for sub, shape in {
                "input_layernorm": (h,), "self_attn.q_proj": (c.num_attention_heads*d, h),
                "self_attn.k_proj": (c.num_key_value_heads*d, h),
                "self_attn.v_proj": (c.num_key_value_heads*d, h), "self_attn.q_norm": (d,),
                "self_attn.k_norm": (d,), "self_attn.o_proj": (h, c.num_attention_heads*d),
                "post_attention_layernorm": (h,), "mlp.gate_proj": (m, h),
                "mlp.up_proj": (m, h), "mlp.down_proj": (h, m)}.items()}}


def inspect_checkpoint(config_path: str | Path, index_path: str | Path,
                       *, revision: str | None = None) -> tuple[Qwen3Config, dict[str, str]]:
    config = Qwen3Config.from_json(config_path, revision=revision)
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index has no weight_map")
    required = {"model.embed_tokens.weight", "model.norm.weight"}
    required |= {f"model.layers.{i}.{sub}.weight" for i in range(config.num_hidden_layers)
                 for sub in _LAYER_NAMES.values()}
    missing = sorted(required - weight_map.keys())
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} required tensors: {missing[:8]}")
    unexpected = sorted(weight_map.keys() - required)
    if unexpected:
        raise ValueError(f"checkpoint has {len(unexpected)} unexpected tensors: {unexpected[:8]}")
    shapes = expected_shapes(config)
    root = Path(index_path).resolve().parent
    for shard in dict.fromkeys(weight_map[n] for n in sorted(required)):
        shard_path = root / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"checkpoint shard not found: {shard_path}")
        with safe_open(str(shard_path), framework="numpy") as sf:
            for name in required:
                if weight_map[name] != shard:
                    continue
                template = name
                if name.startswith("model.layers."):
                    layer = name.split(".")[2]
                    template = name.replace(f"model.layers.{layer}.", "model.layers.{i}.", 1)
                expected = shapes[template]
                actual = tuple(sf.get_slice(name).get_shape())
                if actual != expected:
                    raise ValueError(f"{name} has checkpoint shape {actual}, expected {expected}")
    return config, weight_map


def load_qwen3_parameters(config_path: str | Path, index_path: str | Path, *,
                          revision: str | None = None, device=None, mesh=None,
                          execution_dtype: str | None = None):
    """Load sharded Safetensors a shard at a time and validate every tensor shape."""
    config, weight_map = inspect_checkpoint(config_path, index_path, revision=revision)
    dtype_map = {"bfloat16": jnp.bfloat16, "float16": jnp.float16, "float32": jnp.float32}
    if execution_dtype is not None and execution_dtype not in dtype_map:
        raise ValueError(f"unsupported execution_dtype {execution_dtype!r}; choose {sorted(dtype_map)}")
    target_dtype = dtype_map.get(execution_dtype)
    root = Path(index_path).resolve().parent
    required = set(expected_shapes(config))
    required = {n.format(i=i) for n in required for i in (range(config.num_hidden_layers) if "{i}" in n else (0,))}
    loaded: dict[str, Any] = {}
    for shard in dict.fromkeys(weight_map[n] for n in sorted(required)):
        shard_path = root / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"checkpoint shard not found: {shard_path}")
        names = [n for n in required if weight_map[n] == shard]
        with safe_open(str(shard_path), framework="numpy") as sf:
            for name in names:
                array = sf.get_tensor(name)
                layer = name.split(".")[2] if name.startswith("model.layers.") else None
                template = name.replace(f"model.layers.{layer}.", "model.layers.{i}.", 1) if layer is not None else name
                shape = expected_shapes(config)[template]
                if tuple(array.shape) != shape:
                    raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
                value = jnp.asarray(array, dtype=target_dtype)
                if mesh is not None:
                    from jax.sharding import NamedSharding, PartitionSpec as P
                    # These are rank-2 checkpoint matrices [out, in]. The leading
                    # layer axis is added only after the per-tensor placement.
                    layer_specs = {"q_proj": P("model", None), "k_proj": P("model", None),
                                   "v_proj": P("model", None), "gate_proj": P("model", None),
                                   "up_proj": P("model", None), "o_proj": P(None, "model"),
                                   "down_proj": P(None, "model")}
                    if name == "model.embed_tokens.weight":
                        spec = P("model", None)
                    elif name == "model.norm.weight" or name.rsplit(".", 2)[-2] in {
                        "input_layernorm", "post_attention_layernorm", "q_norm", "k_norm"
                    }:
                        spec = P()
                    else:
                        sub = next(key for key, suffix in _LAYER_NAMES.items() if name.endswith(suffix + ".weight"))
                        spec = layer_specs.get(sub, P())
                    value = jax.device_put(value, NamedSharding(mesh, spec))
                elif device is not None:
                    value = jax.device_put(value, device)
                loaded[name] = value
    layers = {}
    for name, sub in _LAYER_NAMES.items():
        stacked = jnp.stack([loaded[f"model.layers.{i}.{sub}.weight"] for i in range(config.num_hidden_layers)])
        if mesh is not None:
            from jax.sharding import NamedSharding, PartitionSpec as P
            suffix = {"q_proj": P(None, "model", None), "k_proj": P(None, "model", None),
                      "v_proj": P(None, "model", None), "gate_proj": P(None, "model", None),
                      "up_proj": P(None, "model", None), "o_proj": P(None, None, "model"),
                      "down_proj": P(None, None, "model")}.get(name, P(None))
            stacked = jax.device_put(stacked, NamedSharding(mesh, suffix))
        layers[name] = stacked
    params = {"embed_tokens": loaded["model.embed_tokens.weight"], "layers": layers,
              "final_norm": loaded["model.norm.weight"]}
    return config, params


class KVCache:
    """Bounded cache state; capacity never grows past max_cache_length."""
    def __init__(self, config: Qwen3Config, batch_size=1, max_cache_length=2048, *, dtype=jnp.bfloat16, device=None):
        if not 0 < max_cache_length <= config.max_position_embeddings:
            raise ValueError("max_cache_length is outside the configured context")
        self.position = 0
        shape = (config.num_hidden_layers, batch_size, max_cache_length, config.num_key_value_heads, config.head_dim)
        self.key = jnp.zeros(shape, dtype=dtype, device=device)
        self.value = jnp.zeros(shape, dtype=dtype, device=device)
        self.capacity = max_cache_length
    def reset(self):
        self.position = 0
        self.key = jnp.zeros_like(self.key)
        self.value = jnp.zeros_like(self.value)
    def run(self, input_ids, params, config):
        if self.position + input_ids.shape[1] > self.capacity:
            raise ValueError("KV cache capacity exceeded")
        logits, self.key, self.value = qwen3_forward(input_ids, params, self.key, self.value,
                                                     self.position, config=config)
        self.position += input_ids.shape[1]
        return logits
    def release(self):
        del self.key, self.value


def tensor_parallel_specs():
    """Partition specs for checkpoint-oriented [out,in] weights."""
    from jax.sharding import PartitionSpec as P
    return {"q_proj": P("model", None), "k_proj": P("model", None), "v_proj": P("model", None),
            "gate_proj": P("model", None), "up_proj": P("model", None),
            "o_proj": P(None, "model"), "down_proj": P(None, "model"),
            "embed_tokens": P("model", None), "q_norm": P(), "k_norm": P(),
            "rms_norm": P()}

