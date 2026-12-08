"""Single-device selection shared by model loading and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import jax


RequestedBackend = Literal["auto", "gpu", "tpu", "cpu"]


@dataclass(frozen=True)
class DeviceSelection:
    requested_backend: RequestedBackend
    platform: str
    device: Any
    device_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "platform": self.platform,
            "device_kind": self.device.device_kind,
            "device_id": self.device.id,
            "process_index": self.device.process_index,
            "device_count": self.device_count,
        }


def resolve_device(backend: str = "auto") -> DeviceSelection:
    """Select one JAX device, failing instead of falling back for explicit requests."""
    if backend not in {"auto", "gpu", "tpu", "cpu"}:
        raise ValueError("backend must be one of: auto, gpu, tpu, cpu")

    try:
        available = jax.devices() if backend == "auto" else jax.devices(backend)
    except Exception as exc:
        raise ValueError(f"requested JAX backend {backend!r} is unavailable: {exc}") from exc
    if not available:
        requested = jax.default_backend() if backend == "auto" else backend
        raise ValueError(f"requested JAX backend {requested!r} has no available devices")

    device = available[0]
    platform = device.platform
    try:
        device_count = len(jax.devices(platform))
    except Exception:
        device_count = len(available)
    return DeviceSelection(backend, platform, device, device_count)


def resolve_execution_backend(backend: str = "auto") -> str:
    """Resolve auto to an explicitly supported TPU-8 or local GPU-2 platform."""
    if backend not in {"auto", "gpu", "tpu"}:
        raise ValueError("execution backend must be one of: auto, gpu, tpu")
    if backend != "auto":
        return backend
    try:
        devices = list(jax.devices())
    except Exception as exc:
        raise RuntimeError(f"automatic accelerator discovery failed in JAX: {exc}; expected TPU-8 or GPU-2") from exc
    if not devices:
        raise RuntimeError("automatic accelerator discovery found no JAX devices; expected TPU-8 or GPU-2")
    platform = str(devices[0].platform)
    if any(str(device.platform) != platform for device in devices):
        raise RuntimeError(f"automatic accelerator discovery returned mixed platforms: {[d.platform for d in devices]}")
    if platform == "gpu":
        try:
            local = list(jax.local_devices(backend="gpu"))
        except Exception as exc:
            raise RuntimeError(f"JAX detected GPU devices but cannot address local GPUs: {exc}") from exc
        if len(devices) != 2 or len(local) != 2:
            raise RuntimeError(f"auto detected platform gpu with {len(devices)} visible/{len(local)} local devices; expected exactly two")
        process_owners = {int(device.process_index) for device in devices}
        if process_owners != {int(jax.process_index())}:
            raise RuntimeError(f"auto detected GPUs across process owners {sorted(process_owners)}; both must be local")
        return "gpu"
    if platform == "tpu":
        return "tpu"
    raise RuntimeError(f"auto detected unsupported JAX platform {platform!r}; expected TPU-8 or GPU-2, not CPU fallback")


def place_parameter_tree(params: Any, device: Any) -> Any:
    """Place every parameter leaf on the selected device."""
    return jax.device_put(params, device=device)
