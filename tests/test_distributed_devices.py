import pytest

import distributed.discovery as discovery_module
from distributed import (
    DeviceDiscoveryConfig,
    DeviceDiscoveryError,
    DeviceTopology,
    discover_devices,
)


class FakeDevice:
    def __init__(self, platform="cpu", device_id=0, process_index=0, **attributes):
        self.platform = platform
        self.id = device_id
        self.process_index = process_index
        self.device_kind = attributes.pop("device_kind", f"test-{platform}")
        for name, value in attributes.items():
            setattr(self, name, value)


def install_devices(monkeypatch, devices, *, process_count=1):
    def jax_devices(platform=None):
        if platform is None:
            return devices
        matches = [device for device in devices if device.platform == platform]
        if not matches:
            raise RuntimeError(f"backend {platform!r} is not available")
        return matches

    monkeypatch.setattr(discovery_module.jax, "devices", jax_devices)
    monkeypatch.setattr(discovery_module.jax, "process_count", lambda: process_count)


def test_cpu_device_discovery_uses_jax_and_records_process(monkeypatch):
    cpu = FakeDevice("cpu", 0)
    install_devices(monkeypatch, [cpu])

    inventory = discover_devices(DeviceDiscoveryConfig(preferred_platform="cpu"))

    assert inventory.device_count == 1
    assert inventory.available_platforms == ("cpu",)
    assert inventory.devices[0].identity == "cpu:0:0"
    assert inventory.devices[0].device_kind == "test-cpu"
    assert inventory.process_count == 1


def test_automatic_discovery_uses_default_jax_device_list(monkeypatch):
    gpu = FakeDevice("gpu", 4)
    install_devices(monkeypatch, [gpu])

    inventory = discover_devices()

    assert inventory.requested_platform is None
    assert inventory.available_platforms == ("gpu",)
    assert [device.device_id for device in inventory.devices] == [4]


def test_explicit_device_selection_preserves_requested_order(monkeypatch):
    devices = [FakeDevice("cpu", index) for index in range(4)]
    install_devices(monkeypatch, devices)

    inventory = discover_devices(
        DeviceDiscoveryConfig(device_ids=(3, 1), automatic=False)
    )

    assert [device.device_id for device in inventory.devices] == [3, 1]


def test_requested_device_count_limits_inventory_in_jax_order(monkeypatch):
    install_devices(monkeypatch, [FakeDevice("cpu", index) for index in range(4)])

    inventory = discover_devices(DeviceDiscoveryConfig(requested_device_count=2))

    assert [device.device_id for device in inventory.devices] == [0, 1]


def test_invalid_device_ids_are_reported(monkeypatch):
    install_devices(monkeypatch, [FakeDevice("cpu", 0), FakeDevice("cpu", 2)])

    with pytest.raises(ValueError, match=r"requested device IDs \[1\].*available IDs: \[0, 2\]"):
        discover_devices(DeviceDiscoveryConfig(device_ids=(1,), automatic=False))


def test_requested_count_cannot_exceed_available_devices(monkeypatch):
    install_devices(monkeypatch, [FakeDevice("cpu", 0)])

    with pytest.raises(ValueError, match="requested 2 devices, but only 1 are available"):
        discover_devices(DeviceDiscoveryConfig(requested_device_count=2))


def test_missing_accelerator_has_useful_error(monkeypatch):
    install_devices(monkeypatch, [FakeDevice("cpu", 0)])

    with pytest.raises(DeviceDiscoveryError, match="platform 'tpu'.*not available"):
        discover_devices(DeviceDiscoveryConfig(preferred_platform="tpu"))


def test_empty_discovery_is_reported(monkeypatch):
    install_devices(monkeypatch, [])

    with pytest.raises(DeviceDiscoveryError, match="returned no devices"):
        discover_devices()


def test_multiple_process_inventory_and_topology_do_not_invent_links(monkeypatch):
    devices = [
        FakeDevice("tpu", 0, process_index=0, coords=(0, 0), core_on_chip=0),
        FakeDevice("tpu", 1, process_index=0, coords=(0, 1), core_on_chip=0),
        FakeDevice("tpu", 2, process_index=1, coords=(1, 0), core_on_chip=0),
    ]
    install_devices(monkeypatch, devices, process_count=2)

    inventory = discover_devices(DeviceDiscoveryConfig(preferred_platform="tpu"))
    topology = DeviceTopology.from_inventory(inventory)

    assert [len(group) for group in topology.devices_by_process.values()] == [2, 1]
    assert topology.logical_device_order == tuple(device.identity for device in inventory.devices)
    assert topology.inventory.devices[0].coords == (0, 0)
    assert topology.physical_connectivity is None
    assert topology.to_dict()["connectivity_status"] == "unknown"


def test_discovery_failure_is_wrapped_with_platform_context(monkeypatch):
    def fail(_platform=None):
        raise RuntimeError("client init failed")

    monkeypatch.setattr(discovery_module.jax, "devices", fail)

    with pytest.raises(DeviceDiscoveryError, match="default.*client init failed"):
        discover_devices()


def test_discovery_config_rejects_inconsistent_selection():
    with pytest.raises(ValueError, match="requires explicit device_ids"):
        DeviceDiscoveryConfig(automatic=False)

    with pytest.raises(ValueError, match="must match"):
        DeviceDiscoveryConfig(device_ids=(0, 1), requested_device_count=1)
