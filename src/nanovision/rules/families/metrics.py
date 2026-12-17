"""Metric-only families: zone_count, counting, hotspot.

These families NEVER emit events (``emits_events=False`` in their specs; the
engine's ``ctx.emit`` refuses to raise for them). They produce metrics via
``ctx.metric(key, value, accumulate=...)`` once per ``interval_seconds``
while the camera ticks. With no metric sink configured the engine's
``ctx.metric`` is a no-op, so these families are pure bookkeeping then.

Metric contract:

- gauge keys (``accumulate=False``) carry absolute values per emission;
- counter keys (``accumulate=True``) carry the INCREMENT since the last
  emission; the sink sums increments into a cumulative total.
- ``hotspot.cells`` value is a ``list[int]`` of ``grid*grid`` cell counts
  (row-major); the metrics sink/serialization layer owns flattening it.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from .common import (
    FamilyEvaluator,
    LineTracker,
    area_zones,
    f_param,
    index_zones,
    inside_zones,
    line_zones,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...models import Track, Zone
    from ..engine import FamilyContext

__all__ = [
    "COUNTING_RATE_WINDOW_SECONDS",
    "HOTSPOT_GRIDS",
    "ZONE_COUNT_INTERVAL_SECONDS",
    "CountingEvaluator",
    "HotspotEvaluator",
    "ZoneCountEvaluator",
    "SPECS",
]

ZONE_COUNT_INTERVAL_SECONDS = 1.0
COUNTING_RATE_WINDOW_SECONDS = 60.0
HOTSPOT_GRIDS = (8, 16)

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


class _MetricEvaluator(FamilyEvaluator):
    """Shared interval scheduling for metric-only families."""

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._next_ts: float | None = None

    def _due(self, now: float, interval: float) -> bool:
        """True when this tick should emit metrics (first tick emits at once)."""
        if self._next_ts is None or now >= self._next_ts:
            self._next_ts = now + max(interval, 0.05)
            return True
        return False


class ZoneCountEvaluator(_MetricEvaluator):
    """Occupancy gauges for a zone (or the full frame when zone-less).

    Metrics per interval: ``zone.count`` (gauge), ``zone.count.<class>``
    per present class when ``per_class`` is on, and ``zone.dwell_max``
    (longest continuous in-zone stay among currently-inside tracks, 0.0
    when the zone is empty).
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._zone_since: dict[int, float] = {}

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        per_class = params.get("per_class")
        per_class = per_class if isinstance(per_class, bool) else True
        interval = f_param(params, "interval_seconds", ZONE_COUNT_INTERVAL_SECONDS)
        zones = area_zones(ctx.zones)
        live_ids = {t.track_id for t in ctx.tracks}
        inside: list[Track] = []
        if zones:
            indexed = index_zones(zones)
            for t in ctx.tracks:
                hits = inside_zones(_bottom_center(t), indexed)
                if hits:
                    self._zone_since.setdefault(t.track_id, now)
                    inside.append(t)
                else:
                    self._zone_since.pop(t.track_id, None)
        else:
            # 0 zones => full frame: every qualifying track counts.
            inside = list(ctx.tracks)
            for t in ctx.tracks:
                self._zone_since.setdefault(t.track_id, now)
        for tid in list(self._zone_since):
            if tid not in live_ids:
                self._zone_since.pop(tid, None)

        if not self._due(now, interval):
            return
        ctx.metric("zone.count", float(len(inside)))
        if per_class:
            counts: dict[str, int] = {}
            for t in inside:
                counts[t.label] = counts.get(t.label, 0) + 1
            for label in sorted(counts):
                ctx.metric(f"zone.count.{label}", float(counts[label]))
        dwell_max = max((now - self._zone_since[t.track_id] for t in inside), default=0.0)
        ctx.metric("zone.dwell_max", round(dwell_max, 6))


def _bottom_center(t: Track) -> tuple[float, float]:
    return ((t.bbox[0] + t.bbox[2]) / 2.0, t.bbox[3])


class CountingEvaluator(_MetricEvaluator):
    """Tripwire counting without alarms (``counting``).

    Line semantics are identical to ``line_crossing`` (bbox center reference,
    band width, 5 s out-of-band latch reset, direction gate). Each gated
    crossing increments the per-direction cumulative counters; emissions are
    increments (``accumulate=True``) so the sink can sum them:

    - ``counting.count_in``: a_to_b crossings (increment)
    - ``counting.count_out``: b_to_a crossings (increment)
    - ``counting.count_net``: in - out delta (increment)
    - ``counting.rate_per_min``: crossings within the last 60 s (gauge)

    ``params.direction`` filters which crossings count (``both`` default).
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._tracker = LineTracker()
        self._count_in = 0
        self._count_out = 0
        self._emitted_in = 0
        self._emitted_out = 0
        self._events: deque[float] = deque()  # crossing timestamps (rate window)

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        zones = line_zones(ctx.zones)
        if not zones:
            return
        interval = f_param(params, "interval_seconds", ZONE_COUNT_INTERVAL_SECONDS)
        live_ids = {t.track_id for t in ctx.tracks}
        self._tracker.forget(live_ids, now)
        self._tracker.prune(now)
        for _track, _zone, direction in self._tracker.crossings(ctx.tracks, zones, now, params):
            if direction == "a_to_b":
                self._count_in += 1
            elif direction == "b_to_a":
                self._count_out += 1
            self._events.append(now)
        while self._events and now - self._events[0] > COUNTING_RATE_WINDOW_SECONDS:
            self._events.popleft()

        if not self._due(now, interval):
            return
        delta_in = self._count_in - self._emitted_in
        delta_out = self._count_out - self._emitted_out
        self._emitted_in = self._count_in
        self._emitted_out = self._count_out
        if delta_in:
            ctx.metric("counting.count_in", float(delta_in), accumulate=True)
        if delta_out:
            ctx.metric("counting.count_out", float(delta_out), accumulate=True)
        if delta_in or delta_out:
            ctx.metric("counting.count_net", float(delta_in - delta_out), accumulate=True)
        ctx.metric("counting.rate_per_min", float(len(self._events)))


class HotspotEvaluator(_MetricEvaluator):
    """Grid heatmap counters (``hotspot``).

    The zone (or full frame) is divided into ``grid x grid`` cells. Each tick
    every qualifying track registers its bbox center cell; a cell's value is
    the number of DISTINCT tracks seen in it within ``window_seconds``
    (entries expire with the window). Emitted per interval:

    - ``hotspot.cells``: ``[count]*grid*grid`` row-major (gauge, list value)
    - ``hotspot.peak``: max cell count (gauge)
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._cells: dict[int, dict[int, float]] = {}

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        grid = params.get("grid")
        grid = grid if grid in HOTSPOT_GRIDS else HOTSPOT_GRIDS[0]
        window = f_param(params, "window_seconds", 600.0)
        interval = f_param(params, "interval_seconds", 5.0)
        bounds = _zone_bounds(area_zones(ctx.zones))
        width = max(bounds[2] - bounds[0], 1e-9)
        height = max(bounds[3] - bounds[1], 1e-9)

        for t in ctx.tracks:
            cx = (t.bbox[0] + t.bbox[2]) / 2.0
            cy = (t.bbox[1] + t.bbox[3]) / 2.0
            # Epsilon absorbs float drift so a point at an exact cell boundary
            # (e.g. the center of an 8-wide zone) lands in the intended cell;
            # the clamp below keeps edge points inside the grid.
            col = int((cx - bounds[0]) / width * grid + 1e-9)
            row = int((cy - bounds[1]) / height * grid + 1e-9)
            col = min(max(col, 0), grid - 1)  # boundary cells clamp into the grid
            row = min(max(row, 0), grid - 1)
            cell = row * grid + col
            self._cells.setdefault(cell, {})[t.track_id] = now

        # Window expiry: drop per-track sightings older than the window.
        cutoff = now - window
        for cell, visitors in list(self._cells.items()):
            for tid, ts in list(visitors.items()):
                if ts < cutoff:
                    visitors.pop(tid, None)
            if not visitors:
                self._cells.pop(cell, None)

        if not self._due(now, interval):
            return
        counts = [float(len(self._cells.get(cell, ()))) for cell in range(grid * grid)]
        ctx.metric("hotspot.cells", counts)
        ctx.metric("hotspot.peak", max(counts, default=0.0))


def _zone_bounds(zones: list[Zone]) -> tuple[float, float, float, float]:
    """Union bounding box of the area zones; full frame when zone-less."""
    if not zones:
        return (0.0, 0.0, 1.0, 1.0)
    xs: list[float] = []
    ys: list[float] = []
    for zone in zones:
        for p in zone.points:
            xs.append(p.x)
            ys.append(p.y)
    if not xs:
        return (0.0, 0.0, 1.0, 1.0)
    return (min(xs), min(ys), max(xs), max(ys))


def _build_specs():
    """Family specs for the metric-only families."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    interval = lambda default: ParamSpec(  # noqa: E731 - spec helper
        kind="seconds",
        min=0.1,
        max=3600.0,
        default=default,
        title="Interval seconds",
        help="Seconds between metric emissions (camera ticks drive evaluation).",
    )
    return [
        FamilySpec(
            type="zone_count",
            name="Zone Count",
            category="metric",
            description="Occupancy gauges for an area (or the full frame): total count, "
            "per-class counts and the longest current dwell. Never raises events.",
            zones=ZoneSpec(
                kinds=frozenset({"polygon", "rectangle"}),
                min_count=0,
                max_count=8,
                full_frame_when_empty=True,
            ),
            params={
                "per_class": ParamSpec(
                    kind="bool",
                    default=True,
                    title="Per class",
                    help="Also emit zone.count.<class> gauges.",
                ),
                "interval_seconds": interval(ZONE_COUNT_INTERVAL_SECONDS),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            emits_events=False,
            metric_keys=("zone.count", "zone.count.<class>", "zone.dwell_max"),
            factory=ZoneCountEvaluator,
        ),
        FamilySpec(
            type="counting",
            name="Counting",
            category="metric",
            description="Tripwire counting without alarms: per-direction cumulative "
            "in/out/net counters plus a rolling per-minute crossing rate.",
            zones=ZoneSpec(kinds=frozenset({"line"}), min_count=1, max_count=8),
            params={
                "direction": ParamSpec(
                    kind="enum",
                    choices=("both", "a_to_b", "b_to_a"),
                    default="both",
                    title="Direction",
                    help="Only count crossings in this direction.",
                ),
                "interval_seconds": interval(ZONE_COUNT_INTERVAL_SECONDS),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            emits_events=False,
            metric_keys=(
                "counting.count_in",
                "counting.count_out",
                "counting.count_net",
                "counting.rate_per_min",
            ),
            factory=CountingEvaluator,
        ),
        FamilySpec(
            type="hotspot",
            name="Hotspot",
            category="metric",
            description="Heatmap counters: divides the zone (or frame) into grid x grid "
            "cells and reports per-cell distinct-track counts over a sliding window.",
            zones=ZoneSpec(
                kinds=frozenset({"polygon", "rectangle"}),
                min_count=0,
                max_count=1,
                full_frame_when_empty=True,
            ),
            params={
                "grid": ParamSpec(
                    kind="enum",
                    choices=HOTSPOT_GRIDS,
                    default=8,
                    title="Grid",
                    help="Grid resolution (8x8 or 16x16 cells).",
                ),
                "window_seconds": ParamSpec(
                    kind="seconds",
                    min=1.0,
                    default=600.0,
                    title="Window seconds",
                    help="Cell sightings older than this expire.",
                ),
                "interval_seconds": interval(5.0),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            emits_events=False,
            metric_keys=("hotspot.cells", "hotspot.peak"),
            factory=HotspotEvaluator,
        ),
    ]


SPECS = _build_specs()
