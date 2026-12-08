"""CPU-mocked GPU discovery and two-way mesh validation."""
from types import SimpleNamespace

import pytest

import distributed.gpu_mesh as gpu_mesh


def _device(device_id, *, platform="gpu", process_index=0, kind="Tesla T4", capability=(7, 5)):
    return SimpleNamespace(id=device_id, platform=platform, process_index=process_index,
                           device_kind=kind, compute_capability=capability)


def _install(monkeypatch, devices, *, local=None, current_process=0):
    def devices_for(platform=None):
        if platform == "gpu":
            return devices
        return devices
    monkeypatch.setattr(gpu_mesh.jax, "devices", devices_for)
    monkeypatch.setattr(gpu_mesh.jax, "local_devices", lambda backend=None: list(local if local is not None else devices))
    monkeypatch.setattr(gpu_mesh.jax, "process_index", lambda: current_process)
    monkeypatch.setattr(gpu_mesh.jax, "process_count", lambda: 1)


def test_discovery_records_two_t4_devices_and_capability(monkeypatch):
    devices = [_device(0), _device(1)]
    _install(monkeypatch, devices)
    topology = gpu_mesh.discover_gpu_topology()
    assert topology.inventory.device_count == 2
    assert topology.inventory.available_platforms == ("gpu",)
    assert topology.logical_device_order == ("gpu:0:0", "gpu:0:1")
    assert [d.compute_capability for d in topology.inventory.devices] == ["7.5", "7.5"]


@pytest.mark.parametrize("count", [0, 1, 3])
def test_discovery_rejects_gpu_count_other_than_two(monkeypatch, count):
    devices = [_device(i) for i in range(count)]
    _install(monkeypatch, devices)
    with pytest.raises(RuntimeError, match="exactly two addressable local JAX GPUs"):
        gpu_mesh.discover_gpu_topology()


def test_discovery_rejects_wrong_platform_and_remote_gpu(monkeypatch):
    _install(monkeypatch, [_device(0, platform="cpu"), _device(1, platform="cpu")])
    with pytest.raises(RuntimeError, match="unsupported platforms"):
        gpu_mesh.discover_gpu_topology()
    _install(monkeypatch, [_device(0), _device(1, process_index=1)], current_process=0)
    with pytest.raises(RuntimeError, match="process owners"):
        gpu_mesh.discover_gpu_topology()


def test_gpu_mesh_has_replica_one_model_two_and_honors_device_order(monkeypatch):
    devices = [_device(0), _device(1)]
    _install(monkeypatch, devices)

    class FakeMesh:
        def __init__(self, values, axis_names):
            self.devices = values
            self.axis_names = axis_names
            self.shape = dict(zip(axis_names, values.shape))

    monkeypatch.setattr(gpu_mesh, "Mesh", FakeMesh)
    mesh, topology = gpu_mesh.create_gpu_inference_mesh(device_order=(1, 0))
    assert mesh.shape == {"replica": 1, "model": 2}
    assert mesh.axis_names == ("replica", "model")
    assert [d.id for d in mesh.devices.ravel()] == [1, 0]
    assert topology.logical_device_order == ("gpu:0:1", "gpu:0:0")


def test_gpu_mesh_rejects_invalid_explicit_order(monkeypatch):
    _install(monkeypatch, [_device(0), _device(1)])
    with pytest.raises(ValueError, match="exactly two unique"):
        gpu_mesh.discover_gpu_topology(device_order=(0, 0))
    with pytest.raises(ValueError, match="unavailable"):
        gpu_mesh.discover_gpu_topology(device_order=(0, 7))
