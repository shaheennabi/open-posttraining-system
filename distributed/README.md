# Distributed device foundation

Phase 1 discovers JAX devices and represents their inventory and observed
process relationships. It does not create a mesh or decide model sharding,
weight placement, episode allocation, or training behavior.

## Discovery flow

1. `DeviceDiscoveryConfig` expresses a preferred platform, explicit JAX device
   IDs, a requested count, and whether selection is automatic.
2. `discover_devices` queries `jax.devices()` for JAX's default platform or
   `jax.devices(platform)` for an explicit platform.
3. The discovery module validates requested IDs and counts against the JAX
   result, then copies device identity and optional metadata into `DeviceInfo`
   records.
4. `DeviceInventory` reports the selected devices, their observed platform(s),
   and process count. `DeviceTopology.from_inventory` preserves JAX enumeration
   as logical device order and groups devices by process.

`available_platforms` means platforms present in that inventory; it is not a
claim that every installed JAX backend was enumerated. JAX does not provide a
stable public API for listing all installed backends. When hardware coordinates
or slice metadata are exposed, they are recorded as metadata. They are not
converted into a connectivity graph. Physical connectivity remains unknown
unless it is explicitly supplied from a trusted source.

## Example

```python
from distributed import DeviceDiscoveryConfig, DeviceTopology, discover_devices

inventory = discover_devices(
    DeviceDiscoveryConfig(preferred_platform="tpu", requested_device_count=8)
)
topology = DeviceTopology.from_inventory(inventory)
print(inventory.to_dict())
print(topology.to_dict())
```

This request succeeds only when JAX reports at least eight TPU devices. Device
count is not hardcoded in discovery, and the same API accepts other platform
names supported by JAX. A requested count selects the first devices in JAX
enumeration order; an explicit `device_ids` tuple can specify a different
logical order.

The existing `models.device.resolve_device` API remains the single-device
selection interface for current model execution. This package provides the
inventory-level API needed by future distributed runtimes.

## Place in the future system

The broader distributed design still has separate actors, communication,
learner, and synchronization concerns:

~~~mermaid
flowchart LR
  Actor[episode or generation actors] --> Transport[request and result transport]
  Transport --> Learner[learner consumes prepared batches]
  Learner --> Sync[versioned parameter synchronization]
  Sync --> Actor
~~~

That remains an architectural sketch. These device modules do not add an actor
class, RPC call, queue, parameter broadcast, worker lifecycle API, or distributed
state to the currently synchronous local runtime. Device inventory is groundwork
for those later decisions, not a choice of mesh axes, sharding, or scheduling.
