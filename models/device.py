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


def place_parameter_tree(params: Any, device: Any) -> Any:
    """Place every parameter leaf on the selected device."""
    return jax.device_put(params, device=device)
