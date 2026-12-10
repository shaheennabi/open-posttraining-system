"""Child-process CPU multi-device integration check. Run with eight forced CPU devices."""

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import json
import os
from pathlib import Path
import sys
import tempfile
from safetensors.numpy import save_file

# When executed as a file, Python places tests/ rather than the checkout root
# on sys.path. Ensure local distributed/ wins over unrelated site packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from distributed.tpu_mesh import create_inference_mesh, select_replica_mesh
from models.qwen3_4b import Qwen3Config, load_qwen3_parameters, qwen3_forward
from models.qwen3_4b_backend import Qwen3_4BBackend
from models.tensor_parallel import (
    TensorParallelQwen3,
    make_column_parallel_linear,
    make_greedy_vocab_argmax,
    make_row_parallel_linear,
    make_vocab_embedding,
    make_vocab_logits,
)


def validate_model_axis_collective(mesh):
    """Check a local two-device model-axis collective in this CPU test process."""
    expected_spec = P("replica", "model")
    if dict(mesh.shape) != {"replica": 1, "model": 2}:
        raise RuntimeError(f"model-axis collective requires mesh (1,2), got {dict(mesh.shape)}")
    values = jax.device_put(jnp.asarray([[0.0, 1.0]], dtype=jnp.float32), NamedSharding(mesh, expected_spec))
    if values.shape != (1, 2) or tuple(values.sharding.spec) != tuple(expected_spec):
        raise RuntimeError(f"collective input has shape {values.shape} and sharding {values.sharding.spec}; "
                           "expected shape (1,2) with P('replica','model')")
    input_shards = list(values.addressable_shards)
    input_by_device = {f"{shard.device.platform}:{shard.device.id}": jax.device_get(shard.data).tolist()
                       for shard in input_shards}
    input_local_shapes = {f"{shard.device.platform}:{shard.device.id}": list(shard.data.shape)
                          for shard in input_shards}
    if len(input_shards) != 2 or len(input_by_device) != 2:
        raise RuntimeError(f"collective input did not shard across two distinct devices: {input_by_device}")
    if any(shape != [1, 1] for shape in input_local_shapes.values()):
        raise RuntimeError(f"expected a (1,1) input tile on each model device, got {input_local_shapes}")
    input_values = [part[0][0] for part in input_by_device.values() if len(part) == 1 and len(part[0]) == 1]
    if sorted(input_values) != [0.0, 1.0]:
        raise RuntimeError(f"model-axis devices did not receive distinct collective inputs: {input_by_device}")
    collective = jax.shard_map(lambda shard: jax.lax.psum(shard, "model")[:, 0], mesh=mesh,
                               in_specs=expected_spec, out_specs=P("replica"), check_vma=False)
    sums = jax.jit(collective)(values)
    sums.block_until_ready()
    observed_array = jax.device_get(sums)
    observed = observed_array.tolist()
    output_shards = list(sums.addressable_shards)
    output_by_device = {f"{shard.device.platform}:{shard.device.id}": jax.device_get(shard.data).tolist()
                        for shard in output_shards}
    output_local_shapes = {f"{shard.device.platform}:{shard.device.id}": list(shard.data.shape)
                           for shard in output_shards}
    if observed_array.shape != (1,) or observed != [1.0]:
        raise RuntimeError(f"model-axis collective returned shape {observed_array.shape} value {observed}; expected [1.0]")
    if (len(output_shards) != 2 or set(output_by_device) != set(input_by_device)
            or any(shape != [1] for shape in output_local_shapes.values())
            or any(part != [1.0] for part in output_by_device.values())):
        raise RuntimeError(f"collective result was not replicated on both model devices: {output_by_device}")
    return {"collective_input_shape": list(values.shape), "collective_input_sharding": str(values.sharding.spec),
            "collective_input_local_shapes": input_local_shapes, "collective_input_by_device": input_by_device,
            "collective_output_shape": list(observed_array.shape),
            "collective_output_sharding": str(sums.sharding.spec),
            "collective_output_local_shapes": output_local_shapes, "collective_output_by_device": output_by_device,
            "collective_model_sum": observed}


def sharded_params(mesh, config, source):
    result = {}
    for name, value in source.items():
        if name == "embed_tokens":
            spec = P("model", None)
        elif name == "final_norm":
            spec = P()
        else:
            key = name.split(".", 1)[1]
            if key in {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}:
                spec = P(None, "model", None)
            elif key in {"o_proj", "down_proj"}:
                spec = P(None, None, "model")
            else:
                spec = P(None)
        result[name] = jax.device_put(value, NamedSharding(mesh, spec))
    layers = {key.removeprefix("layers."): value for key, value in result.items() if key.startswith("layers.")}
    result = {"embed_tokens": result["embed_tokens"], "final_norm": result["final_norm"], "layers": layers}
    return result


def synthetic_source(config, seed=9):
    rng = np.random.default_rng(seed)
    def weight(shape):
        return jnp.asarray(rng.normal(size=shape) * .07, jnp.bfloat16)
    layer = {
        "input_layernorm": jnp.ones((config.hidden_size,), jnp.bfloat16),
        "q_proj": weight((config.num_attention_heads * config.head_dim, config.hidden_size)),
        "k_proj": weight((config.num_key_value_heads * config.head_dim, config.hidden_size)),
        "v_proj": weight((config.num_key_value_heads * config.head_dim, config.hidden_size)),
        "q_norm": jnp.ones((config.head_dim,), jnp.bfloat16),
        "k_norm": jnp.ones((config.head_dim,), jnp.bfloat16),
        "o_proj": weight((config.hidden_size, config.num_attention_heads * config.head_dim)),
        "post_attention_layernorm": jnp.ones((config.hidden_size,), jnp.bfloat16),
        "gate_proj": weight((config.intermediate_size, config.hidden_size)),
        "up_proj": weight((config.intermediate_size, config.hidden_size)),
        "down_proj": weight((config.hidden_size, config.intermediate_size)),
    }
    return {"embed_tokens": weight((config.vocab_size, config.hidden_size)),
            "final_norm": jnp.ones((config.hidden_size,), jnp.bfloat16),
            **{f"layers.{name}": value[None, ...] for name, value in layer.items()}}, layer


def main():
    devices = jax.devices("cpu")
    assert len(devices) >= 8, f"expected eight forced CPU devices, got {len(devices)}"
    mesh, topology = create_inference_mesh(platform="cpu")
    assert mesh.devices.shape == (2, 4)
    assert mesh.axis_names == ("replica", "model")
    assert len(topology.logical_device_order) == 8
    config = Qwen3Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=32,
                         num_key_value_heads=8, head_dim=2,
                         max_position_embeddings=32)
    source, layer = synthetic_source(config)
    reference_params = {"embed_tokens": source["embed_tokens"], "final_norm": source["final_norm"],
                        "layers": layer_to_stacked(layer)}
    # The GPU configuration is a single replica across two model devices. Run
    # that exact model degree on two forced CPU devices, without TPU hardware.
    gpu_mesh = Mesh(np.asarray(devices[:2], dtype=object).reshape(1, 2),
                    axis_names=("replica", "model"))
    collective_report = validate_model_axis_collective(gpu_mesh)
    assert collective_report["collective_input_shape"] == [1, 2]
    assert collective_report["collective_output_shape"] == [1]
    assert sorted(part[0][0] for part in collective_report["collective_input_by_device"].values()) == [0.0, 1.0]
    assert len(collective_report["collective_output_by_device"]) == 2
    assert all(part == [1.0] for part in collective_report["collective_output_by_device"].values())
    gpu_params = sharded_params(gpu_mesh, config, source)
    gpu_runner = TensorParallelQwen3(config, gpu_params, gpu_mesh, cache_capacity=12,
                                     cache_dtype=jnp.float16)
    assert all(hasattr(operation, "lower") for operation in
               (gpu_runner._embedding, gpu_runner._logits, gpu_runner._argmax, gpu_runner._block)), \
        "tensor-parallel shard_map operations must expose a jitted compilation boundary"
    block_params = {name: value[0] for name, value in gpu_runner.params["layers"].items()}
    block_hidden = jax.device_put(jnp.ones((1, 2, config.hidden_size), jnp.float16),
                                  NamedSharding(gpu_mesh, P("replica", None, None)))
    staged_block = gpu_runner._block.lower(
        block_hidden, block_params, gpu_runner.key_cache[0], gpu_runner.value_cache[0],
        jnp.asarray(0, jnp.int32), jnp.asarray(config.rope_theta, jnp.float32),
        jnp.asarray(config.rms_norm_eps, jnp.float32))
    stablehlo = str(staged_block.compiler_ir(dialect="stablehlo"))
    assert "stablehlo.dot_general" in stablehlo, "block body was not lowered as staged matrix operations"
    assert "stablehlo.all_reduce" in stablehlo, "staged block omitted its tensor-parallel collectives"
    staged_forward = gpu_runner._forward_executable.lower(
        jnp.asarray([[2, 5, 7]], jnp.int32), gpu_runner.params,
        gpu_runner.key_cache, gpu_runner.value_cache, jnp.asarray(0, jnp.int32))
    forward_hlo = str(staged_forward.compiler_ir(dialect="stablehlo"))
    assert "stablehlo.while" in forward_hlo, "forward must stage the layer loop as a scan, not Python dispatches"
    assert "stablehlo.dot_general" in forward_hlo and "stablehlo.all_reduce" in forward_hlo, \
        "staged forward must include tensor-parallel math and collectives"
    gpu_ids = jnp.asarray([[2, 5, 7]], jnp.int32)
    gpu_logits = gpu_runner.forward(gpu_ids)
    gpu_reference = qwen3_forward(gpu_ids, reference_params, config=config)[0]
    np.testing.assert_allclose(np.asarray(gpu_logits), np.asarray(gpu_reference),
                               rtol=.06, atol=.06,
                               err_msg="two-way FP16-cache tensor parallel versus dense reference")
    gpu_runner.reset()
    selected = gpu_runner.forward_greedy(gpu_ids)
    np.testing.assert_array_equal(np.asarray(selected),
                                  np.asarray(jnp.argmax(gpu_reference[:, -1], axis=-1)))
    gpu_runner.reset()
    cache_size_before_disabled_context = gpu_runner._forward_executable._cache_size()
    jit_override_ids = jnp.asarray([[2, 5, 7, 8]], jnp.int32)
    with jax.disable_jit(True):
        override_selected = gpu_runner.forward_greedy(jit_override_ids)
    assert gpu_runner._forward_executable._cache_size() > cache_size_before_disabled_context, \
        "tensor-parallel inference must stage a new shape even if the outer runtime disables JIT"
    override_reference = qwen3_forward(jit_override_ids, reference_params, config=config)[0]
    np.testing.assert_array_equal(np.asarray(override_selected),
                                  np.asarray(jnp.argmax(override_reference[:, -1], axis=-1)))
    gpu_runner.reset()
    assert gpu_runner.key_cache.dtype == jnp.float16
    gpu_runner.reset()
    assert gpu_runner.position == 0 and not bool(jnp.any(gpu_runner.key_cache))
    gpu_runner.release()

    backend = load_synthetic_checkpoint(mesh, config, source, layer)
    assert backend.execution_mode == "tensor_parallel"
    assert backend.tensor_parallel is not None and backend.replica == 1
    assert backend.selection.device.id == 4
    params = sharded_params(mesh, config, source)
    assert "lm_head" not in params
    # Exercise each projection and the model-axis row reduction against dense JAX.
    rng = np.random.default_rng(17)
    x = jnp.asarray(rng.normal(size=(2, 3, config.hidden_size)), jnp.bfloat16)
    token_ids_for_embedding = jnp.asarray([[1, 7], [3, 12]], jnp.int32)
    embedded = make_vocab_embedding(mesh, vocab_size=config.vocab_size,
                                    hidden_size=config.hidden_size)(
        jax.device_put(token_ids_for_embedding, NamedSharding(mesh, P("replica", None))),
        params["embed_tokens"])
    expected_embedded = source["embed_tokens"][token_ids_for_embedding]
    np.testing.assert_allclose(np.asarray(embedded), np.asarray(expected_embedded), rtol=.01, atol=.01,
                               err_msg="vocabulary-parallel local embedding and model-axis sum")
    vocab_hidden = jnp.asarray(rng.normal(size=(2, 2, config.hidden_size)), jnp.bfloat16)
    local_logits = make_vocab_logits(mesh, vocab_size=config.vocab_size)(
        jax.device_put(vocab_hidden, NamedSharding(mesh, P("replica", None, None))),
        params["embed_tokens"])
    expected_vocab_logits = vocab_hidden.astype(jnp.float32) @ source["embed_tokens"].astype(jnp.float32).T
    np.testing.assert_allclose(np.asarray(local_logits), np.asarray(expected_vocab_logits), rtol=.01, atol=.01,
                               err_msg="vocabulary-parallel tied LM head")
    column = make_column_parallel_linear(mesh)
    row = make_row_parallel_linear(mesh)
    assert hasattr(column, "lower") and hasattr(row, "lower"), \
        "linear shard_map operations must be staged JAX computations"
    for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
        full = source[f"layers.{name}"][0]
        weight_spec = P("model", None)
        sw = jax.device_put(full, NamedSharding(mesh, weight_spec))
        got = column(jax.device_put(x, NamedSharding(mesh, P("replica", None, None))), sw)
        expected = x @ full.T
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=.025, atol=.025,
                                   err_msg=f"column projection {name}")
    for name, width in (("o_proj", config.num_attention_heads * config.head_dim),
                        ("down_proj", config.intermediate_size)):
        local_input = jnp.asarray(rng.normal(size=(2, 3, width)), jnp.bfloat16)
        full = source[f"layers.{name}"][0]
        sw = jax.device_put(full, NamedSharding(mesh, P(None, "model")))
        sx = jax.device_put(local_input, NamedSharding(mesh, P("replica", None, "model")))
        got = row(sx, sw)
        expected = local_input @ full.T
        np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=.025, atol=.025,
                                   err_msg=f"row projection {name}")

    # Both rows carry different requests. The real TP runner must match each dense row.
    token_ids = jnp.asarray([[1, 2, 3], [7, 8, 9]], jnp.int32)
    runner = TensorParallelQwen3(config, params, mesh, cache_capacity=12)
    logits = runner.forward(token_ids)
    expected_logits = jnp.concatenate([
        qwen3_forward(token_ids[row:row+1], reference_params, config=config)[0]
        for row in range(2)
    ], axis=0)
    np.testing.assert_allclose(np.asarray(logits), np.asarray(expected_logits), rtol=.04, atol=.04,
                               err_msg="TP transformer block and tied vocabulary projection")
    routed = backend.tensor_parallel.forward(token_ids[1:2])
    np.testing.assert_allclose(np.asarray(routed)[0], np.asarray(expected_logits)[1], rtol=.04, atol=.04,
                               err_msg="backend config routes replica 1 to the second CPU row")
    selected = runner.greedy_next(logits)
    np.testing.assert_array_equal(np.asarray(selected), np.asarray(jnp.argmax(expected_logits[:, -1], axis=-1)))
    row_caches = np.asarray(runner.key_cache)
    assert not np.allclose(row_caches[:, 0], row_caches[:, 1]), "replica KV rows unexpectedly share state"
    next_ids = jnp.asarray([[4], [5]], jnp.int32)
    decoded_logits = runner.forward(next_ids)
    full_ids = jnp.concatenate((token_ids, next_ids), axis=1)
    expected_decode = jnp.concatenate([
        qwen3_forward(full_ids[row:row+1], reference_params, config=config)[0][:, -1:]
        for row in range(2)
    ], axis=0)
    np.testing.assert_allclose(np.asarray(decoded_logits), np.asarray(expected_decode), rtol=.04, atol=.04,
                               err_msg="incremental decode position/cache update")
    assert runner.position == 4

    # Explicit row meshes must route to disjoint four-device sets and match the full-mesh rows.
    row_runners = []
    for replica in (0, 1):
        row_mesh = select_replica_mesh(mesh, replica)
        assert row_mesh.devices.shape == (1, 4)
        local_params = sharded_params(row_mesh, config, source)
        local_runner = TensorParallelQwen3(config, local_params, row_mesh, cache_capacity=12)
        local_logits = local_runner.forward(token_ids[replica:replica+1])
        np.testing.assert_allclose(np.asarray(local_logits)[0], np.asarray(logits)[replica], rtol=.025, atol=.025)
        row_runners.append(local_runner)
    row0_devices = {d.id for d in select_replica_mesh(mesh, 0).devices.ravel()}
    row1_devices = {d.id for d in select_replica_mesh(mesh, 1).devices.ravel()}
    assert len(row0_devices) == len(row1_devices) == 4 and row0_devices.isdisjoint(row1_devices)
    row1_before = np.asarray(row_runners[1].key_cache).copy()
    row_runners[0].reset()
    np.testing.assert_array_equal(np.asarray(row_runners[1].key_cache), row1_before)
    row_runners[0].release()
    assert not hasattr(row_runners[0], "key_cache")

    # Distributed argmax tie across shards must choose the lowest global token ID.
    tied = jnp.zeros((2, config.vocab_size), jnp.float32)
    tied = tied.at[0, 3].set(5).at[0, 6].set(5).at[1, 7].set(4).at[1, 11].set(4)
    stied = jax.device_put(tied, NamedSharding(mesh, P("replica", "model")))
    ids = make_greedy_vocab_argmax(mesh, vocab_size=config.vocab_size)(stied)
    np.testing.assert_array_equal(np.asarray(ids), np.asarray([3, 7]))
    print("CPU mesh validation passed: 8 devices, 2x4 mesh, loader, projections, collectives, block, vocab, argmax, replicas")


def layer_to_stacked(layer):
    return {name: value[None, ...] for name, value in layer.items()}


def load_synthetic_checkpoint(mesh, config, source, layer):
    temp_root = os.environ.get("OPENPTS_VALIDATION_TEMP")
    if not temp_root:
        raise RuntimeError("OPENPTS_VALIDATION_TEMP must point to the custom writable test temp directory")
    with tempfile.TemporaryDirectory(dir=temp_root, prefix="qwen3-tp-loader-") as folder:
        root = Path(folder)
        config_path, shard_path, index_path = root / "config.json", root / "model.safetensors", root / "model.safetensors.index.json"
        architecture = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
                        "hidden_act": "silu", "attention_bias": False,
                        "vocab_size": config.vocab_size, "hidden_size": config.hidden_size,
                        "intermediate_size": config.intermediate_size,
                        "num_hidden_layers": config.num_hidden_layers,
                        "num_attention_heads": config.num_attention_heads,
                        "num_key_value_heads": config.num_key_value_heads,
                        "head_dim": config.head_dim, "rope_theta": config.rope_theta,
                        "max_position_embeddings": config.max_position_embeddings,
                        "rms_norm_eps": config.rms_norm_eps, "torch_dtype": "bfloat16",
                        "tie_word_embeddings": True, "rope_scaling": None,
                        "sliding_window": None, "use_sliding_window": False}
        config_path.write_text(json.dumps(architecture), encoding="utf-8")
        checkpoint = {"model.embed_tokens.weight": np.asarray(source["embed_tokens"], dtype=np.float32),
                      "model.norm.weight": np.asarray(source["final_norm"], dtype=np.float32)}
        for short, tensor in layer.items():
            checkpoint[f"model.layers.0.{_checkpoint_name(short)}.weight"] = np.asarray(tensor, dtype=np.float32)
        save_file(checkpoint, str(shard_path))
        index_path.write_text(json.dumps({"weight_map": {name: shard_path.name for name in checkpoint}}), encoding="utf-8")
        loaded_config, params = load_qwen3_parameters(config_path, index_path, mesh=mesh)
        assert loaded_config.num_hidden_layers == 1
        assert tuple(params["embed_tokens"].sharding.spec) == ("model", None)
        assert tuple(params["layers"]["q_proj"].sharding.spec) == (None, "model", None)
        assert tuple(params["layers"]["k_proj"].sharding.spec) == (None, "model", None)
        assert tuple(params["layers"]["v_proj"].sharding.spec) == (None, "model", None)
        assert tuple(params["layers"]["o_proj"].sharding.spec) == (None, None, "model")
        assert tuple(params["layers"]["gate_proj"].sharding.spec) == (None, "model", None)
        assert tuple(params["layers"]["up_proj"].sharding.spec) == (None, "model", None)
        assert tuple(params["layers"]["down_proj"].sharding.spec) == (None, None, "model")
        assert tuple(params["layers"]["q_norm"].sharding.spec) == (None,)
        tokenizer_path = root / "tokenizer.json"
        token_config_path = root / "tokenizer_config.json"
        added = [{"content": "<|endoftext|>", "id": 0, "special": True},
                 {"content": "<|im_start|>", "id": 1, "special": True},
                 {"content": "<|im_end|>", "id": 2, "special": True}]
        tokenizer_path.write_text(json.dumps({"model": {"vocab": {"<|endoftext|>": 0,
            "<|im_start|>": 1, "<|im_end|>": 2, "a": 3}, "merges": []},
            "added_tokens": added}), encoding="utf-8")
        token_config_path.write_text(json.dumps({"eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>", "add_bos_token": False, "add_eos_token": False,
            "chat_template": "{{ '' }}"}), encoding="utf-8")
        backend_config_path = root / "backend.json"
        backend_config_path.write_text(json.dumps({"model_name": "Qwen3-4B-Instruct-2507",
            "checkpoint_path": str(root), "architecture_config_path": str(config_path),
            "checkpoint_index_path": str(index_path), "tokenizer_path": str(tokenizer_path),
            "tokenizer_config_path": str(token_config_path), "checkpoint_revision": "synthetic",
            "max_context_length": 12, "kv_cache_capacity": 12,
            "execution_mode": "tensor_parallel", "mesh_platform": "cpu",
            "logical_device_order": None, "use_chat_template": False,
            "enable_thinking": False}), encoding="utf-8")
        backend = Qwen3_4BBackend.from_config(backend_config_path, device_backend="cpu", replica=1)
        return backend


def _checkpoint_name(short):
    return {"input_layernorm": "input_layernorm", "q_proj": "self_attn.q_proj",
            "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
            "q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm",
            "o_proj": "self_attn.o_proj", "post_attention_layernorm": "post_attention_layernorm",
            "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj",
            "down_proj": "mlp.down_proj"}[short]


if __name__ == "__main__":
    main()
