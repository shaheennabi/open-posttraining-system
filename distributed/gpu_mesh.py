"""Strict local two-GPU mesh discovery for Qwen3 tensor parallel inference."""

from __future__ import annotations

import numpy as np
import jax
from jax.sharding import Mesh

from .inventory import DeviceInfo, DeviceInventory, DeviceTopology


def discover_gpu_topology(*, device_order: tuple[int, int] | None = None) -> DeviceTopology:
    """Discover exactly two visible, local JAX GPU devices; never fall back to CPU."""
    try:
        devices = list(jax.devices("gpu"))
    except Exception as exc:
        try:
            visible = [(str(d.platform), int(d.id), getattr(d, "device_kind", None)) for d in jax.devices()]
        except Exception:
            visible = []
        raise RuntimeError(
            f"GPU backend discovery failed: {exc}; expected exactly two local JAX GPU devices; "
            f"other JAX-visible devices: {visible}. Install a JAX CUDA build compatible with the host driver."
        ) from exc
    try:
        local_devices = list(jax.local_devices(backend="gpu"))
    except Exception as exc:
        raise RuntimeError(f"JAX cannot address local GPU devices: {exc}; expected two local GPUs") from exc
    visible = [(str(d.platform), int(d.id), getattr(d, "device_kind", None)) for d in devices]
    if any(str(device.platform) != "gpu" for device in devices):
        raise RuntimeError(f"GPU discovery returned unsupported platforms: {visible}; expected platform 'gpu'")
    if len(devices) != 2 or len(local_devices) != 2:
        raise RuntimeError(
            f"two-GPU Qwen3 configuration requires exactly two addressable local JAX GPUs; "
            f"detected {len(devices)} visible and {len(local_devices)} local: {visible}"
        )
    current_process = int(jax.process_index())
    process_ids = {int(device.process_index) for device in devices}
    if len(process_ids) != 1 or process_ids != {current_process}:
        raise RuntimeError(
            f"two-GPU Qwen3 requires both devices on the current process {current_process}; "
            f"detected process owners {sorted(process_ids)}: {visible}"
        )
    local_ids = {int(device.id) for device in local_devices}
    if local_ids != {int(device.id) for device in devices}:
        raise RuntimeError(f"visible GPU devices are not both addressable locally: visible={visible}, local_ids={sorted(local_ids)}")
    if device_order is not None:
        if len(device_order) != 2 or len(set(device_order)) != 2:
            raise ValueError("GPU logical_device_order must contain exactly two unique JAX device IDs")
        by_id = {int(device.id): device for device in devices}
        missing = [device_id for device_id in device_order if device_id not in by_id]
        if missing:
            raise ValueError(f"requested GPU IDs {missing} are unavailable; detected devices: {visible}")
        ordered = [by_id[device_id] for device_id in device_order]
    else:
        ordered = devices
    inventory = DeviceInventory(tuple(DeviceInfo.from_jax_device(device) for device in ordered),
                                requested_platform="gpu", process_count=int(jax.process_count()))
    return DeviceTopology.from_inventory(inventory)


def create_gpu_inference_mesh(*, device_order: tuple[int, int] | None = None) -> tuple[Mesh, DeviceTopology]:
    """Build (replica=1, model=2) after strict GPU topology validation."""
    topology = discover_gpu_topology(device_order=device_order)
    by_id = {int(device.id): device for device in jax.devices("gpu")}
    devices = [by_id[info.device_id] for info in topology.inventory.devices]
    mesh = Mesh(np.asarray(devices, dtype=object).reshape(1, 2), axis_names=("replica", "model"))
    if dict(mesh.shape) != {"replica": 1, "model": 2}:
        raise RuntimeError(f"invalid two-GPU mesh shape: {dict(mesh.shape)}")
    return mesh, topology
