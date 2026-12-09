"""Four-way Qwen3 tensor parallel kernels with explicit JAX shardings."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from .qwen3_4b import apply_rope, dense_matmul, rms_norm


def _compiled_shard_map(local, *, mesh, in_specs, out_specs, check_vma=False):
    """Stage the complete per-shard computation as one JAX executable.

    Calling a shard_map eagerly dispatches its constituent JAX primitives.
    Wrapping it here gives model operations an explicit compile boundary and
    lets repeated layer calls reuse the executable for matching shapes/layouts.
    """
    mapped = jax.shard_map(local, mesh=mesh, in_specs=in_specs,
                           out_specs=out_specs, check_vma=check_vma)
    return jax.jit(mapped)


def shardings(mesh):
    """Actual global-array layouts for the inference path."""
    return {
        "tokens": NamedSharding(mesh, P("replica", None)),
        "hidden": NamedSharding(mesh, P("replica", None, None)),
        "qkv_weight": NamedSharding(mesh, P("model", None)),
        "row_weight": NamedSharding(mesh, P(None, "model")),
        "heads": NamedSharding(mesh, P("replica", None, "model", None)),
        "kv_cache": NamedSharding(mesh, P(None, "replica", None, "model", None)),
        "vocab_weight": NamedSharding(mesh, P("model", None)),
        "vocab_logits": NamedSharding(mesh, P("replica", None, "model")),
        "norm": NamedSharding(mesh, P()),
    }


def make_vocab_embedding(mesh, *, vocab_size: int, hidden_size: int, shard_count: int = 4):
    """Vocabulary-parallel tied embedding: local lookup + model-axis psum."""
    if int(mesh.shape["model"]) != shard_count:
        raise ValueError("shard_count must equal the mesh model-axis size")
    if vocab_size % shard_count:
        raise ValueError("vocab_size must divide evenly over model shards")
    local_vocab = vocab_size // shard_count

    def local(ids, weight):
        start = jax.lax.axis_index("model") * local_vocab
        belongs = (ids >= start) & (ids < start + local_vocab)
        indices = jnp.clip(ids - start, 0, local_vocab - 1)
        values = weight[indices]
        return jax.lax.psum(jnp.where(belongs[..., None], values, 0), "model")

    return _compiled_shard_map(local, mesh=mesh, in_specs=(P("replica", None), P("model", None)),
                               out_specs=P("replica", None, None))


def make_vocab_logits(mesh, *, vocab_size: int, shard_count: int = 4):
    """Return local tied-head logits; generation gathers only the selected token."""
    if int(mesh.shape["model"]) != shard_count:
        raise ValueError("shard_count must equal the mesh model-axis size")
    if vocab_size % shard_count:
        raise ValueError("vocab_size must divide evenly over model shards")
    def local(hidden, embedding):
        return hidden.astype(jnp.float32) @ embedding.astype(jnp.float32).T
    return _compiled_shard_map(local, mesh=mesh,
                               in_specs=(P("replica", None, None), P("model", None)),
                               out_specs=P("replica", None, "model"))


def make_greedy_vocab_argmax(mesh, *, vocab_size: int, shard_count: int = 4):
    """All-reduce only max-score and token ID; avoids gathering full logits."""
    if int(mesh.shape["model"]) != shard_count:
        raise ValueError("shard_count must equal the mesh model-axis size")
    if vocab_size % shard_count:
        raise ValueError("vocab_size must divide evenly over model shards")
    local_vocab = vocab_size // shard_count
    def local(logits):
        local_id = jnp.argmax(logits, axis=-1)
        local_score = jnp.max(logits, axis=-1)
        global_score = jax.lax.pmax(local_score, "model")
        shard = jax.lax.axis_index("model")
        candidate = jnp.where(local_score == global_score, shard * local_vocab + local_id, vocab_size)
        return jax.lax.pmin(candidate, "model")
    return _compiled_shard_map(local, mesh=mesh, in_specs=P("replica", "model"),
                               out_specs=P("replica"))


def make_column_parallel_linear(mesh):
    """Column-parallel checkpoint weight [out,in] -> sharded output features."""
    def local(x, weight):
        return dense_matmul(x, weight.T)
    return _compiled_shard_map(local, mesh=mesh,
                               in_specs=(P("replica", None, None), P("model", None)),
                               out_specs=P("replica", None, "model"))


def make_row_parallel_linear(mesh):
    """Row-parallel checkpoint weight [out,in] -> model-axis sum."""
    def local(x, weight):
        return jax.lax.psum(dense_matmul(x, weight.T), "model")
    return _compiled_shard_map(local, mesh=mesh,
                               in_specs=(P("replica", None, "model"), P(None, "model")),
                               out_specs=P("replica", None, None))


def linear_partition_specs():
    """Checkpoint [out,in] orientation: column shards then row shards."""
    return {"q_proj": P("model", None), "k_proj": P("model", None),
            "v_proj": P("model", None), "gate_proj": P("model", None),
            "up_proj": P("model", None), "o_proj": P(None, "model"),
            "down_proj": P(None, "model"), "embed_tokens": P("model", None),
            "q_norm": P(), "k_norm": P(), "layer_norms": P()}


def make_transformer_block(mesh):
    """One local-head GQA block; O/down outputs use model-axis psum reductions."""
    def local(x, p, key_cache, value_cache, position, rope_theta, eps):
        b, t, _ = x.shape
        h = rms_norm(x, p["input_layernorm"], eps)
        q = dense_matmul(h, p["q_proj"].T).reshape(b, t, -1, p["q_norm"].shape[0])
        k = dense_matmul(h, p["k_proj"].T).reshape(b, t, -1, p["k_norm"].shape[0])
        v = dense_matmul(h, p["v_proj"].T).reshape(b, t, -1, p["k_norm"].shape[0])
        q = rms_norm(q, p["q_norm"], eps)
        k = rms_norm(k, p["k_norm"], eps)
        pos = position + jnp.arange(t)
        q, k = apply_rope(q, pos, rope_theta), apply_rope(k, pos, rope_theta)
        key_cache = jax.lax.dynamic_update_slice(key_cache, k.astype(key_cache.dtype), (0, position, 0, 0))
        value_cache = jax.lax.dynamic_update_slice(value_cache, v.astype(value_cache.dtype), (0, position, 0, 0))
        qh, kvh, d = q.shape[2], key_cache.shape[2], q.shape[3]
        group = qh // kvh
        q = q.reshape(b, t, kvh, group, d).transpose(0, 2, 3, 1, 4)
        keys = key_cache.transpose(0, 2, 3, 1)[:, :, None]
        values = value_cache.transpose(0, 2, 1, 3)[:, :, None]
        scores = jnp.matmul(q, keys.astype(q.dtype), preferred_element_type=jnp.float32) / jnp.sqrt(jnp.float32(d))
        mask = jnp.arange(key_cache.shape[1])[None, :] <= (position + jnp.arange(t))[:, None]
        probs = jax.nn.softmax(jnp.where(mask[None, None, None], scores, -jnp.inf), axis=-1)
        if q.dtype != jnp.float16:
            probs = probs.astype(values.dtype)
        a = jnp.matmul(probs, values.astype(jnp.float32) if q.dtype == jnp.float16 else values,
                       preferred_element_type=jnp.float32 if q.dtype == jnp.float16 else None)
        a = a.astype(q.dtype).transpose(0, 3, 1, 2, 4).reshape(b, t, -1)
        a = jax.lax.psum(dense_matmul(a, p["o_proj"].T), "model")
        residual = x + a.astype(x.dtype)
        h = rms_norm(residual, p["post_attention_layernorm"], eps)
        gate, up = dense_matmul(h, p["gate_proj"].T), dense_matmul(h, p["up_proj"].T)
        if x.dtype == jnp.float16:
            gated = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(x.dtype)
        else:
            gated = jax.nn.silu(gate) * up
        down = jax.lax.psum(dense_matmul(gated, p["down_proj"].T), "model")
        return residual + down.astype(x.dtype), key_cache, value_cache

    specs = {"input_layernorm": P(), "q_proj": P("model", None),
             "k_proj": P("model", None), "v_proj": P("model", None),
             "q_norm": P(), "k_norm": P(), "o_proj": P(None, "model"),
             "post_attention_layernorm": P(), "gate_proj": P("model", None),
             "up_proj": P("model", None), "down_proj": P(None, "model")}
    return _compiled_shard_map(local, mesh=mesh,
                               in_specs=(P("replica", None, None), specs,
                                         P("replica", None, "model", None),
                                         P("replica", None, "model", None), P(), P(), P()),
                               out_specs=(P("replica", None, None),
                                          P("replica", None, "model", None),
                                          P("replica", None, "model", None)))


class TensorParallelQwen3:
    """Inference runner bound to one model-parallel row of the logical 2x4 mesh."""
    def __init__(self, config, params, mesh, *, cache_capacity: int, cache_dtype=jnp.bfloat16):
        from jax.sharding import NamedSharding
        model_degree = int(mesh.shape["model"])
        if model_degree not in (2, 4):
            raise ValueError(f"Qwen3 tensor parallelism supports model degree 2 or 4, got {model_degree}")
        if config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("query head count must be divisible by KV head count")
        for name, size in (("vocab_size", config.vocab_size),
                           ("num_attention_heads", config.num_attention_heads),
                           ("num_key_value_heads", config.num_key_value_heads),
                           ("intermediate_size", config.intermediate_size)):
            if size % model_degree:
                raise ValueError(f"{name}={size} must divide evenly across {model_degree} model chips")
        if "replica" not in mesh.shape or int(mesh.shape["replica"]) not in (1, 2):
            raise ValueError(f"Qwen3 inference supports one GPU replica or two TPU replicas, got {dict(mesh.shape)}")
        self.config, self.params, self.mesh = config, params, mesh
        self.cache_capacity = cache_capacity
        self.cache_dtype = cache_dtype
        self.model_degree = model_degree
        self._embedding = make_vocab_embedding(mesh, vocab_size=config.vocab_size,
                                               hidden_size=config.hidden_size, shard_count=model_degree)
        self._logits = make_vocab_logits(mesh, vocab_size=config.vocab_size, shard_count=model_degree)
        self._argmax = make_greedy_vocab_argmax(mesh, vocab_size=config.vocab_size, shard_count=model_degree)
        self._block = make_transformer_block(mesh)
        self._hidden_sharding = NamedSharding(mesh, P("replica", None, None))
        self._cache_sharding = NamedSharding(mesh, P(None, "replica", None, "model", None))
        self._tokens_sharding = NamedSharding(mesh, P("replica", None))
        self._logits_sharding = NamedSharding(mesh, P("replica", None, "model"))
        self.replica_count = int(mesh.shape["replica"])
        self.key_cache = jax.device_put(jnp.zeros((config.num_hidden_layers, self.replica_count, cache_capacity,
                                                   config.num_key_value_heads, config.head_dim), cache_dtype),
                                        self._cache_sharding)
        self.value_cache = jnp.zeros_like(self.key_cache)
        self.position = 0
        self._forward_executable = jax.jit(self._build_forward())

    def _build_forward(self):
        """Build a pure whole-forward computation; request state stays dynamic."""
        config = self.config
        embedding = self._embedding
        block = self._block
        logits_projection = self._logits
        greedy_argmax = self._argmax

        def run(token_ids, params, key_cache, value_cache, position):
            x = embedding(token_ids, params["embed_tokens"])

            def layer_step(hidden, layer_inputs):
                layer_params, layer_key, layer_value = layer_inputs
                hidden, next_key, next_value = block(
                    hidden, layer_params, layer_key, layer_value, position,
                    jnp.asarray(config.rope_theta, jnp.float32),
                    jnp.asarray(config.rms_norm_eps, jnp.float32))
                return hidden, (next_key, next_value)

            x, (next_keys, next_values) = jax.lax.scan(
                layer_step, x, (params["layers"], key_cache, value_cache))
            x = rms_norm(x, params["final_norm"], config.rms_norm_eps)
            logits = logits_projection(x, params["embed_tokens"])
            next_token_ids = greedy_argmax(logits[:, -1, :])
            return logits, next_token_ids, next_keys, next_values

        return run

    def reset(self):
        self.key_cache = jnp.zeros_like(self.key_cache)
        self.value_cache = jnp.zeros_like(self.value_cache)
        self.position = 0

    def release(self):
        del self.key_cache, self.value_cache

    def _execute_forward(self, token_ids):
        token_ids = jax.device_put(jnp.asarray(token_ids, dtype=jnp.int32), self._tokens_sharding)
        if token_ids.shape[0] != self.replica_count:
            raise ValueError("token batch must match the selected logical replica mesh")
        if self.position + token_ids.shape[1] > self.cache_capacity:
            raise ValueError("distributed KV cache capacity exceeded")
        # Inference requires the staged shard_map path. Some notebook runtimes
        # set JAX_DISABLE_JIT globally; allowing that setting here executes
        # collectives eagerly and compiles them primitive-by-primitive.
        with jax.disable_jit(False):
            logits, next_token_ids, self.key_cache, self.value_cache = self._forward_executable(
                token_ids, self.params, self.key_cache, self.value_cache,
                jnp.asarray(self.position, jnp.int32))
        self.position += token_ids.shape[1]
        return logits, next_token_ids

    def forward(self, token_ids):
        """Return sharded logits while executing the same compiled TP pass."""
        logits, _ = self._execute_forward(token_ids)
        return logits

    def forward_greedy(self, token_ids):
        """Run forward and vocab-parallel greedy selection in one compiled call."""
        _, next_token_ids = self._execute_forward(token_ids)
        return next_token_ids

    def greedy_next(self, logits):
        local = logits[:, -1, :]
        return self._argmax(local)

