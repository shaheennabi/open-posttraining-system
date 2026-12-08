import json
from pathlib import Path

import jax.numpy as jnp
import jax
import numpy as np
import pytest
from safetensors.numpy import save_file

from models.qwen3_4b import (KVCache, Qwen3Config, apply_rope, attention,
                             expected_shapes, inspect_checkpoint, rms_norm,
                             transformer_block, qwen3_forward, load_qwen3_parameters)
from models.device import DeviceSelection
from models.qwen3_4b_backend import Qwen3_4BBackend
from models.tensor_parallel import linear_partition_specs
from distributed.tpu_mesh import create_inference_mesh, select_replica_mesh


def tiny_config():
    return Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32,
                       num_hidden_layers=1, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=4,
                       max_position_embeddings=32)


def test_config_reads_checkpoint_without_overrides(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"],
                                    "model_type": "qwen3", "hidden_size": 2560,
                                    "intermediate_size": 9728, "num_hidden_layers": 36,
                                    "num_attention_heads": 32, "num_key_value_heads": 8,
                                    "head_dim": 128, "vocab_size": 151936,
                                    "rope_theta": 5000000, "max_position_embeddings": 262144,
                                    "rms_norm_eps": 1e-6, "torch_dtype": "bfloat16",
                                    "tie_word_embeddings": True, "hidden_act": "silu",
                                    "attention_bias": False, "rope_scaling": None,
                                    "sliding_window": None, "use_sliding_window": False}), encoding="utf-8")
    cfg = Qwen3Config.from_json(cfg_path, revision="test-revision")
    assert (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.checkpoint_revision) == (36, 8, "test-revision")


def test_norm_rope_and_grouped_query_attention_are_finite():
    x = jnp.arange(32, dtype=jnp.float32).reshape(1, 2, 4, 4)
    normed = rms_norm(x, jnp.ones((4,)))
    assert normed.shape == x.shape and bool(jnp.all(jnp.isfinite(normed)))
    expected_norm = np.asarray(x) / np.sqrt(np.mean(np.asarray(x) ** 2, axis=-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(np.asarray(normed), expected_norm, rtol=1e-6, atol=1e-6)
    rotated = apply_rope(x, jnp.arange(2), 5_000_000)
    assert rotated.shape == x.shape and not np.allclose(np.asarray(rotated), np.asarray(x))
    half = x.shape[-1] // 2
    inv_freq = 5_000_000.0 ** (-np.arange(0, x.shape[-1], 2, dtype=np.float32) / x.shape[-1])
    angle = np.arange(2, dtype=np.float32)[:, None] * inv_freq[None, :]
    cos = np.concatenate((np.cos(angle), np.cos(angle)), axis=-1)[None, :, None, :]
    sin = np.concatenate((np.sin(angle), np.sin(angle)), axis=-1)[None, :, None, :]
    split = np.asarray(x)
    rotated_ref = split * cos + np.concatenate((-split[..., half:], split[..., :half]), axis=-1) * sin
    np.testing.assert_allclose(np.asarray(rotated), rotated_ref, rtol=1e-6, atol=1e-6)
    q = jnp.ones((1, 3, 4, 4), dtype=jnp.bfloat16)
    k = jnp.ones((1, 3, 2, 4), dtype=jnp.bfloat16)
    out, _, _ = attention(q, k, k)
    assert out.shape == (1, 3, 4, 4) and bool(jnp.all(jnp.isfinite(out)))

    # Contiguous GQA mapping: Q heads 0/1 share KV0; Q heads 2/3 share KV1.
    q_map = jnp.zeros((1, 2, 8, 1), jnp.float32)
    k_map = jnp.zeros((1, 2, 2, 1), jnp.float32)
    v_map = jnp.asarray([[[[1.0], [10.0]], [[3.0], [30.0]]]])
    mapped, _, _ = attention(q_map, k_map, v_map)
    np.testing.assert_allclose(np.asarray(mapped[0, 1, :, 0]), [2.0, 2.0, 2.0, 2.0, 20.0, 20.0, 20.0, 20.0])


def test_synthetic_block_and_bounded_cache():
    cfg = tiny_config()
    rng = np.random.default_rng(7)
    p = {"input_layernorm": jnp.ones((16,)), "q_proj": jnp.asarray(rng.normal(size=(16, 16)), jnp.bfloat16),
         "k_proj": jnp.asarray(rng.normal(size=(8, 16)), jnp.bfloat16),
         "v_proj": jnp.asarray(rng.normal(size=(8, 16)), jnp.bfloat16),
         "q_norm": jnp.ones((4,)), "k_norm": jnp.ones((4,)),
         "o_proj": jnp.asarray(rng.normal(size=(16, 16)), jnp.bfloat16),
         "post_attention_layernorm": jnp.ones((16,)),
         "gate_proj": jnp.asarray(rng.normal(size=(32, 16)), jnp.bfloat16),
         "up_proj": jnp.asarray(rng.normal(size=(32, 16)), jnp.bfloat16),
         "down_proj": jnp.asarray(rng.normal(size=(16, 32)), jnp.bfloat16)}
    x = jnp.ones((1, 2, 16), jnp.bfloat16)
    y, _, _ = transformer_block(x, p, rope_theta=cfg.rope_theta)
    assert y.shape == x.shape and bool(jnp.all(jnp.isfinite(y)))
    cache = KVCache(cfg, max_cache_length=8)
    assert cache.key.shape == (1, 1, 8, 2, 4)
    cache.reset()
    assert cache.position == 0


def test_prefill_and_incremental_decode_match_full_forward():
    cfg = tiny_config()
    rng = np.random.default_rng(42)
    layer = {"input_layernorm": jnp.ones((16,)),
             "q_proj": jnp.asarray(rng.normal(size=(16, 16)) * .05, jnp.bfloat16),
             "k_proj": jnp.asarray(rng.normal(size=(8, 16)) * .05, jnp.bfloat16),
             "v_proj": jnp.asarray(rng.normal(size=(8, 16)) * .05, jnp.bfloat16),
             "q_norm": jnp.ones((4,)), "k_norm": jnp.ones((4,)),
             "o_proj": jnp.asarray(rng.normal(size=(16, 16)) * .05, jnp.bfloat16),
             "post_attention_layernorm": jnp.ones((16,)),
             "gate_proj": jnp.asarray(rng.normal(size=(32, 16)) * .05, jnp.bfloat16),
             "up_proj": jnp.asarray(rng.normal(size=(32, 16)) * .05, jnp.bfloat16),
             "down_proj": jnp.asarray(rng.normal(size=(16, 32)) * .05, jnp.bfloat16)}
    params = {"embed_tokens": jnp.asarray(rng.normal(size=(16, 16)), jnp.bfloat16),
              "layers": {k: v[None] for k, v in layer.items()},
              "final_norm": jnp.ones((16,))}
    prompt = jnp.asarray([[1, 3], [4, 6]], jnp.int32)
    next_id = jnp.asarray([[5], [7]], jnp.int32)
    cache = KVCache(cfg, batch_size=2, max_cache_length=8)
    prefill, cache.key, cache.value = qwen3_forward(prompt, params, cache.key, cache.value, 0, config=cfg)
    cache.position = 2
    decoded = cache.run(next_id, params, cfg)
    full, _, _ = qwen3_forward(jnp.concatenate((prompt, next_id), axis=1), params, config=cfg)
    assert prefill.shape == (2, 2, 16)
    np.testing.assert_allclose(np.asarray(decoded[:, -1]), np.asarray(full[:, -1]), rtol=.03, atol=.03)
    cache.reset()
    assert cache.position == 0 and not bool(jnp.any(cache.key)) and not bool(jnp.any(cache.value))
    cache.release()
    assert not hasattr(cache, "key") and not hasattr(cache, "value")


def test_checkpoint_index_and_safetensors_shapes(tmp_path):
    cfg = tiny_config()
    cfg_path, index_path, shard_path = tmp_path / "config.json", tmp_path / "model.safetensors.index.json", tmp_path / "weights.safetensors"
    raw = {k: getattr(cfg, k) for k in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
          "num_attention_heads", "num_key_value_heads", "head_dim", "rope_theta", "max_position_embeddings",
          "rms_norm_eps", "torch_dtype", "tie_word_embeddings")}
    raw.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"], hidden_act="silu", attention_bias=False,
               rope_scaling=None, sliding_window=None, use_sliding_window=False)
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    tensors = {}
    for template, shape in expected_shapes(cfg).items():
        name = template.format(i=0)
        tensors[name] = np.zeros(shape, dtype=np.float32)
    save_file(tensors, str(shard_path))
    index_path.write_text(json.dumps({"weight_map": {n: shard_path.name for n in tensors}}), encoding="utf-8")
    loaded_cfg, mapping = inspect_checkpoint(cfg_path, index_path)
    assert loaded_cfg.hidden_size == 16 and len(mapping) == len(tensors)
    _, fp16_params = load_qwen3_parameters(cfg_path, index_path, execution_dtype="float16")
    assert fp16_params["embed_tokens"].dtype == jnp.float16
    assert fp16_params["final_norm"].dtype == jnp.float16
    assert all(value.dtype == jnp.float16 for value in fp16_params["layers"].values())


def test_tensor_parallel_partition_orientation():
    specs = linear_partition_specs()
    assert tuple(specs["q_proj"]) == ("model", None)
    assert tuple(specs["o_proj"]) == (None, "model")
    assert tuple(specs["down_proj"]) == (None, "model")


def test_existing_backend_factory_dispatches_only_explicit_4b_config(monkeypatch):
    import models.qwen3_backend as backend_factory
    config = Path(__file__).resolve().parents[1] / "configs/model/qwen3_4b.json"
    observed = {}
    monkeypatch.setattr(backend_factory, "_load_shared_qwen3_4b",
                        lambda device, path, replica: observed.update(device=device, path=path, replica=replica) or "4b")
    assert backend_factory.load_shared_backend("tpu", config_path=config, replica=1) == "4b"
    assert observed["device"] == "tpu" and observed["replica"] == 1
    default_config = json.loads((config.parent / "qwen3_0_6b.json").read_text(encoding="utf-8"))
    assert default_config["model_name"] == "Qwen3-0.6B"


def test_single_device_backend_can_be_instantiated_without_a_mesh():
    device = jax.devices()[0]
    backend = Qwen3_4BBackend(
        tiny_config(), {}, object(), selection=DeviceSelection("auto", device.platform, device, 1),
        max_context_length=16, kv_cache_capacity=16,
        config_path=Path(__file__).resolve().parents[1] / "configs/model/qwen3_4b.json",
        execution_mode="single_device")
    assert backend.execution_mode == "single_device"
    assert backend.tensor_parallel is None


def test_parameter_placement_metadata_uses_actual_local_shard_buffers():
    device = jax.devices("cpu")[0]
    backend = Qwen3_4BBackend(
        tiny_config(), {"embed_tokens": jnp.ones((2, 3), dtype=jnp.float32, device=device)}, object(),
        selection=DeviceSelection("cpu", "cpu", device, len(jax.devices("cpu"))),
        max_context_length=16, kv_cache_capacity=16,
        config_path=Path(__file__).resolve().parents[1] / "configs/model/qwen3_4b.json",
        execution_mode="single_device")
    placement = backend.configuration_metadata["parameter_placement"]
    assert placement["by_device"] == [{"platform": "cpu", "device_id": device.id,
        "device_kind": device.device_kind, "parameter_shard_count": 1, "parameter_bytes": 24}]
    assert "excludes runtime/allocator overhead" in placement["measurement"]


def test_tpu_block_matches_unsharded_jax_reference():
    try:
        devices = jax.devices("tpu")
    except RuntimeError:
        devices = []
    if len(devices) < 8:
        pytest.skip("requires eight visible TPU devices")
    from jax.sharding import NamedSharding, PartitionSpec as P
    from models.tensor_parallel import make_transformer_block

    mesh, _ = create_inference_mesh(platform="tpu")
    row0, row1 = select_replica_mesh(mesh, 0), select_replica_mesh(mesh, 1)
    ids0 = {d.id for d in row0.devices.ravel()}
    ids1 = {d.id for d in row1.devices.ravel()}
    assert len(ids0) == len(ids1) == 4 and ids0.isdisjoint(ids1)
    cfg = Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=4, head_dim=4, max_position_embeddings=16)
    rng = np.random.default_rng(21)
    p = {"input_layernorm": jnp.ones((16,)),
         "q_proj": jnp.asarray(rng.normal(size=(16, 16)) * .05, jnp.bfloat16),
         "k_proj": jnp.asarray(rng.normal(size=(16, 16)) * .05, jnp.bfloat16),
         "v_proj": jnp.asarray(rng.normal(size=(16, 16)) * .05, jnp.bfloat16),
         "q_norm": jnp.ones((4,)), "k_norm": jnp.ones((4,)),
         "o_proj": jnp.asarray(rng.normal(size=(16, 16)) * .05, jnp.bfloat16),
         "post_attention_layernorm": jnp.ones((16,)),
         "gate_proj": jnp.asarray(rng.normal(size=(32, 16)) * .05, jnp.bfloat16),
         "up_proj": jnp.asarray(rng.normal(size=(32, 16)) * .05, jnp.bfloat16),
         "down_proj": jnp.asarray(rng.normal(size=(16, 32)) * .05, jnp.bfloat16)}
    x = jnp.asarray(rng.normal(size=(2, 3, 16)), jnp.bfloat16)
    p_specs = {name: P("model", None) for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")}
    p_specs.update({"o_proj": P(None, "model"), "down_proj": P(None, "model")})
    p_sharded = {name: jax.device_put(value, NamedSharding(mesh, p_specs.get(name, P())))
                 for name, value in p.items()}
    x_sharded = jax.device_put(x, NamedSharding(mesh, P("replica", None, None)))
    ck = jax.device_put(jnp.zeros((2, 8, 4, 4), jnp.bfloat16),
                        NamedSharding(mesh, P("replica", None, "model", None)))
    cv = jnp.zeros_like(ck)
    run = make_transformer_block(mesh)
    actual, actual_k, actual_v = run(x_sharded, p_sharded, ck, cv,
                                     jnp.asarray(0), jnp.asarray(5_000_000.), jnp.asarray(1e-6))
    expected_rows = [transformer_block(x[i:i+1], p, rope_theta=cfg.rope_theta, rms_eps=cfg.rms_norm_eps)[0]
                     for i in range(2)]
    expected = jnp.concatenate(expected_rows, axis=0)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=.04, atol=.04)
    assert actual_k.shape == actual_v.shape == (2, 8, 4, 4)
