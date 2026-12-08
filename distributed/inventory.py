"""Immutable records for devices returned by JAX discovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DeviceInfo:
    """Portable description of one JAX device, without a runtime dependency."""

    platform: str
    device_id: int
    process_index: int
    device_kind: str | None = None
    coords: tuple[int, ...] | None = None
    core_on_chip: int | None = None
    slice_index: int | None = None
    is_addressable: bool | None = None
    compute_capability: str | None = None

    @property
    def identity(self) -> str:
        return f"{self.platform}:{self.process_index}:{self.device_id}"

    @classmethod
    def from_jax_device(cls, device: Any) -> "DeviceInfo":
        """Copy documented/common JAX device attributes when they are exposed."""
        coords = _optional_attribute(device, "coords")
        return cls(
            platform=str(device.platform),
            device_id=int(device.id),
            process_index=int(device.process_index),
            device_kind=_optional_string(device, "device_kind"),
            coords=tuple(int(value) for value in coords) if coords is not None else None,
            core_on_chip=_optional_int(device, "core_on_chip"),
            slice_index=_optional_int(device, "slice_index"),
            is_addressable=_optional_bool(device, "is_addressable"),
            compute_capability=_optional_compute_capability(device),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "platform": self.platform,
            "device_kind": self.device_kind,
            "device_id": self.device_id,
            "process_index": self.process_index,
            "coords": self.coords,
            "core_on_chip": self.core_on_chip,
            "slice_index": self.slice_index,
            "is_addressable": self.is_addressable,
            "compute_capability": self.compute_capability,
        }


@dataclass(frozen=True)
class DeviceInventory:
    """The devices discovered for one JAX query and their observed platforms."""

    devices: tuple[DeviceInfo, ...]
    requested_platform: str | None = None
    process_count: int | None = None

    @property
    def device_count(self) -> int:
        return len(self.devices)

    @property
    def available_platforms(self) -> tuple[str, ...]:
        """Platforms represented by this inventory, not an exhaustive backend scan."""
        return tuple(dict.fromkeys(device.platform for device in self.devices))

    def by_process(self) -> dict[int, tuple[DeviceInfo, ...]]:
        grouped: dict[int, list[DeviceInfo]] = {}
        for device in self.devices:
            grouped.setdefault(device.process_index, []).append(device)
        return {index: tuple(devices) for index, devices in grouped.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "devices": [device.to_dict() for device in self.devices],
            "device_count": self.device_count,
            "available_platforms": self.available_platforms,
            "requested_platform": self.requested_platform,
            "process_count": self.process_count,
        }


@dataclass(frozen=True)
class DeviceTopology:
    """Observed device/process relationships plus an explicit logical ordering.

    JAX device enumeration order is recorded as logical order. Physical
    connectivity is left unknown unless a future caller supplies observed data;
    coordinates are retained on each DeviceInfo but are not converted into links.
    """

    inventory: DeviceInventory
    logical_device_order: tuple[str, ...]
    physical_connectivity: tuple[tuple[str, str], ...] | None = None

    @classmethod
    def from_inventory(cls, inventory: DeviceInventory) -> "DeviceTopology":
        return cls(
            inventory=inventory,
            logical_device_order=tuple(device.identity for device in inventory.devices),
        )

    @property
    def devices_by_process(self) -> dict[int, tuple[DeviceInfo, ...]]:
        return self.inventory.by_process()

    def to_dict(self) -> dict[str, Any]:
        return {
            "devices": [device.to_dict() for device in self.inventory.devices],
            "devices_by_process": {
                index: [device.identity for device in devices]
                for index, devices in self.devices_by_process.items()
            },
            "logical_device_order": self.logical_device_order,
            "physical_connectivity": self.physical_connectivity,
            "connectivity_status": (
                "known" if self.physical_connectivity is not None else "unknown"
            ),
        }


def _optional_attribute(value: Any, name: str) -> Any | None:
    try:
        result = getattr(value, name, None)
    except Exception:
        return None
    return result if result is not None else None


def _optional_string(value: Any, name: str) -> str | None:
    result = _optional_attribute(value, name)
    return str(result) if result is not None else None


def _optional_int(value: Any, name: str) -> int | None:
    result = _optional_attribute(value, name)
    return int(result) if result is not None else None


def _optional_bool(value: Any, name: str) -> bool | None:
    result = _optional_attribute(value, name)
    return bool(result) if result is not None else None


def _optional_compute_capability(value: Any) -> str | None:
    result = _optional_attribute(value, "compute_capability")
    if result is None:
        return None
    if isinstance(result, (tuple, list)) and len(result) == 2:
        return f"{result[0]}.{result[1]}"
    return str(result)
