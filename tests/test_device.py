import jax.numpy as jnp
import pytest

import models.device as device_module
from models.device import place_parameter_tree, resolve_device
from models.kv_cache import KVCache


class FakeDevice:
    def __init__(self, platform, device_id=0):
        self.platform = platform
        self.device_kind = f"test-{platform}"
        self.id = device_id
        self.process_index = 0


def test_auto_selection_reports_the_default_jax_device(monkeypatch):
    gpu = FakeDevice("gpu")
    monkeypatch.setattr(device_module.jax, "devices", lambda backend=None: [gpu])

    selection = resolve_device("auto")

    assert selection.requested_backend == "auto"
    assert selection.platform == "gpu"
    assert selection.device is gpu
    assert selection.device_count == 1
    assert selection.to_dict()["device_kind"] == "test-gpu"


def test_explicit_unavailable_backend_fails_without_fallback(monkeypatch):
    def devices(backend=None):
        if backend == "tpu":
            raise RuntimeError("TPU client is not installed")
        return [FakeDevice("cpu")]

    monkeypatch.setattr(device_module.jax, "devices", devices)

    with pytest.raises(ValueError, match="requested JAX backend 'tpu' is unavailable"):
        resolve_device("tpu")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="auto, gpu, tpu, cpu"):
        resolve_device("cuda")


def test_parameter_tree_and_kv_cache_are_placed_on_cpu():
    selection = resolve_device("cpu")
    params = place_parameter_tree({"weight": jnp.ones((2, 3))}, selection.device)
    cache = KVCache(
        n_layers=1, batch_size=1, num_kv_heads=1, head_dim=2,
        initial_capacity=4, device=selection.device,
    )

    assert params["weight"].device == selection.device
    assert cache.key_cache.device == selection.device
    assert cache.value_cache.device == selection.device


def test_cpu_input_array_creation_is_available():
    selection = resolve_device("cpu")
    values = jnp.asarray([[1, 2, 3]], dtype=jnp.int32, device=selection.device)

    assert values.device == selection.device
    assert values.device.platform == "cpu"
