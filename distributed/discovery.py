"""JAX-backed hardware discovery and device selection validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax

from .inventory import DeviceInfo, DeviceInventory


class DeviceDiscoveryError(RuntimeError):
    """Raised when JAX cannot satisfy a hardware discovery request."""


@dataclass(frozen=True)
class DeviceDiscoveryConfig:
    """Selection options for discovery, independent of models and execution."""

    preferred_platform: str | None = None
    device_ids: tuple[int, ...] | None = None
    requested_device_count: int | None = None
    automatic: bool = True

    def __post_init__(self) -> None:
        if self.preferred_platform is not None and not self.preferred_platform.strip():
            raise ValueError("preferred_platform must be a non-empty platform name")
        if self.requested_device_count is not None and self.requested_device_count < 1:
            raise ValueError("requested_device_count must be positive")
        if self.device_ids is not None:
            if not self.device_ids:
                raise ValueError("device_ids must contain at least one device ID")
            if len(set(self.device_ids)) != len(self.device_ids):
                raise ValueError("device_ids must not contain duplicates")
            if any(not isinstance(device_id, int) or device_id < 0 for device_id in self.device_ids):
                raise ValueError("device_ids must contain non-negative integers")
        if not self.automatic and self.device_ids is None:
            raise ValueError("automatic=False requires explicit device_ids")
        if (
            self.device_ids is not None
            and self.requested_device_count is not None
            and len(self.device_ids) != self.requested_device_count
        ):
            raise ValueError("requested_device_count must match the number of explicit device_ids")


def discover_devices(config: DeviceDiscoveryConfig | None = None) -> DeviceInventory:
    """Discover JAX devices, then apply validated platform/ID/count selection.

    With no preferred platform, JAX's default ``devices()`` query is used.
    ``available_platforms`` describes platforms in the returned inventory; JAX
    does not expose a stable public API to enumerate every installed backend.
    """
    config = config or DeviceDiscoveryConfig()
    platform = config.preferred_platform
    try:
        raw_devices = list(jax.devices() if platform is None else jax.devices(platform))
    except Exception as exc:
        requested = platform or "default"
        raise DeviceDiscoveryError(
            f"JAX device discovery failed for platform {requested!r}: {exc}"
        ) from exc

    if not raw_devices:
        requested = platform or "default"
        raise DeviceDiscoveryError(
            f"JAX returned no devices for platform {requested!r}; check the installed backend"
        )

    available = [DeviceInfo.from_jax_device(device) for device in raw_devices]
    if config.device_ids is not None:
        by_id = {device.device_id: device for device in available}
        missing = [device_id for device_id in config.device_ids if device_id not in by_id]
        if missing:
            raise ValueError(
                f"requested device IDs {missing} are unavailable on platform "
                f"{platform or available[0].platform!r}; available IDs: {list(by_id)}"
            )
        selected = [by_id[device_id] for device_id in config.device_ids]
    else:
        selected = available

    if config.requested_device_count is not None:
        count = config.requested_device_count
        if count > len(selected):
            raise ValueError(
                f"requested {count} devices, but only {len(selected)} are available"
            )
        selected = selected[:count]

    try:
        process_count = int(jax.process_count())
    except Exception:
        process_count = None

    return DeviceInventory(
        devices=tuple(selected),
        requested_platform=platform,
        process_count=process_count,
    )
