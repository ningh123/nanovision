"""Built-in rule family evaluators and specs.

``register_all(registry)`` registers every built-in family; it is invoked by
``nanovision.rules.registry.register_builtin_families()`` on the engine/store
import path. Modules group the families by category:

- ``zones``: intrusion, line_crossing, region_entrance, region_exit
- ``behavior``: loitering, dwell
- ``capacity``: crowd_density, absence
- ``health``: camera_offline
- ``presence``: presence
- ``metrics``: zone_count, counting, hotspot (metric-only)
- ``objects``: object_left, object_removed
- ``vehicle``: no_parking
- ``labels``: label_rule
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import behavior, capacity, health, labels, metrics, objects, presence, vehicle, zones

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..registry import FamilyRegistry

__all__ = ["register_all", "SPECS"]


def register_all(registry: FamilyRegistry) -> None:
    """Register every built-in family spec with ``registry`` (in order)."""
    for module in (zones, behavior, capacity, health, presence, metrics, objects, vehicle, labels):
        for spec in module.SPECS:
            registry.add(spec)


SPECS = (
    zones.SPECS
    + behavior.SPECS
    + capacity.SPECS
    + health.SPECS
    + presence.SPECS
    + metrics.SPECS
    + objects.SPECS
    + vehicle.SPECS
    + labels.SPECS
)
