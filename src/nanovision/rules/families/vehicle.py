"""Vehicle family: no_parking (first-class parking-mentor rule).

A vehicle (per ``params.objects``, default car classes) dwelling inside the
zone for ``dwell_seconds`` opens a per-track alarm until it has been gone
for ``clear_after_seconds``. Distinct from ``intrusion``: vehicle class
scope, dwell-based trigger and a ``dwell`` payload field.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import (
    FamilyEvaluator,
    area_zones,
    f_param,
    index_zones,
    labels_param,
    prune_stale,
)
from .zones import _presence_map

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..engine import FamilyContext

__all__ = [
    "NO_PARKING_DWELL_SECONDS",
    "NO_PARKING_CLEAR_AFTER_SECONDS",
    "NoParkingEvaluator",
    "SPECS",
]

NO_PARKING_DWELL_SECONDS = 60.0
NO_PARKING_CLEAR_AFTER_SECONDS = 10.0
DEFAULT_VEHICLE_CLASSES = ("car",)

_MIN_AREA = dict(
    kind="float",
    min=0.0,
    default=None,
    title="Min area",
    help="Ignore tracks whose bbox area is below this normalized value.",
)
_MAX_AREA = dict(
    kind="float",
    min=0.0,
    default=None,
    title="Max area",
    help="Ignore tracks whose bbox area is above this normalized value.",
)


class NoParkingEvaluator(FamilyEvaluator):
    """Per-vehicle dwell alarm (latched until the vehicle leaves)."""

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._since: dict[int, float] = {}
        self._absent_since: dict[int, float] = {}
        self._raised: set[int] = set()

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        zones = area_zones(ctx.zones)
        if not zones:
            return
        dwell_seconds = f_param(params, "dwell_seconds", NO_PARKING_DWELL_SECONDS)
        clear_after = f_param(params, "clear_after_seconds", NO_PARKING_CLEAR_AFTER_SECONDS)
        wanted = labels_param(params, "objects")
        vehicles = [t for t in ctx.tracks if not wanted or t.label in wanted]
        present = _presence_map(vehicles, index_zones(zones), self._since, self._absent_since, now)
        prune_stale(self._absent_since, now, self._since)

        # Clear/reset vehicles absent for the clear window.
        for tid, absent_at in list(self._absent_since.items()):
            if now - absent_at < clear_after:
                continue
            ev = ctx.track_open_event(tid)
            if ev is not None:
                ctx.end_event(ev)
            self._raised.discard(tid)
            self._since.pop(tid, None)

        for t in vehicles:
            tid = t.track_id
            _t, hits = present[tid]
            if not hits:
                continue
            ctx.track_conditions.add(tid)
            since = self._since.get(tid)
            if since is None or now - since < dwell_seconds:
                continue
            if tid in self._raised or ctx.track_open_event(tid) is not None:
                continue
            payload: dict[str, Any] = {
                "dwell": round(now - since, 6),
                "dwell_seconds": dwell_seconds,
                "clear_after_seconds": clear_after,
                "params": dict(params),
            }
            raised = ctx.emit(
                None,
                "",
                zones=ctx.zone_names([(t, hits)]),
                confidence=t.confidence,
                track_ids=[tid],
                payload=payload,
                started_at=since,
                subject_track_id=tid,
                allow_when_open=True,
                track_slot=True,
            )
            if raised.event is not None:
                self._raised.add(tid)


def _build_specs():
    """Family spec for no_parking."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="no_parking",
            name="No Parking",
            category="vehicle",
            description="Vehicle dwelling in the zone for the configured dwell time raises "
            "an alarm until it leaves for the clear window.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1, max_count=8),
            params={
                "objects": ParamSpec(
                    kind="str_list",
                    default=list(DEFAULT_VEHICLE_CLASSES),
                    title="Vehicle classes",
                    help="Class names treated as vehicles (empty = use the rule's objects).",
                ),
                "dwell_seconds": ParamSpec(
                    kind="seconds",
                    min=1.0,
                    default=NO_PARKING_DWELL_SECONDS,
                    title="Dwell seconds",
                ),
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=NO_PARKING_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=NoParkingEvaluator,
        ),
    ]


SPECS = _build_specs()
