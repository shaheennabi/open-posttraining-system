"""Logical replica-by-model mesh for Qwen inference (physical links stay unknown)."""

from __future__ import annotations

import numpy as np
import jax
from jax.sharding import Mesh

from .discovery import DeviceDiscoveryConfig, discover_devices
from .inventory import DeviceTopology


def create_inference_mesh(*, device_order: tuple[int, ...] | None = None,
                          platform: str | None = "tpu", require_local_process: bool = True) -> tuple[Mesh, DeviceTopology]:
    """Construct the explicit 2x4 logical mesh after validating observed devices."""
    inventory = discover_devices(DeviceDiscoveryConfig(
        preferred_platform=platform, device_ids=device_order,
        requested_device_count=8, automatic=device_order is None,
    ))
    devices = list(jax.devices(platform) if platform else jax.devices())
    if device_order is not None:
        by_id = {d.id: d for d in devices}
        missing = set(device_order) - by_id.keys()
        if missing:
            raise ValueError(f"logical device IDs unavailable: {sorted(missing)}")
        ordered = [by_id[i] for i in device_order]
    else:
        ordered = devices[:8]
    if len(ordered) != 8:
        raise ValueError(f"2x4 mesh needs eight devices, observed {len(ordered)}")
    processes = {int(d.process_index) for d in ordered}
    if require_local_process and (len(processes) != 1 or next(iter(processes)) != jax.process_index()):
        raise ValueError(f"all eight devices must be addressable by this process; observed process owners {sorted(processes)}")
    mesh = Mesh(np.asarray(ordered, dtype=object).reshape(2, 4), axis_names=("replica", "model"))
    return mesh, DeviceTopology.from_inventory(inventory)


def select_replica_mesh(mesh: Mesh, replica: int) -> Mesh:
    """Bind one inference backend and its cache to one disjoint logical row."""
    if "replica" not in mesh.axis_names or "model" not in mesh.axis_names:
        raise ValueError("mesh must have replica and model axes")
    if isinstance(replica, bool) or not isinstance(replica, int) or not 0 <= replica < mesh.shape["replica"]:
        raise ValueError(f"replica must be in [0, {mesh.shape['replica'] - 1}]")
    return Mesh(mesh.devices[replica:replica + 1, :], axis_names=mesh.axis_names)

