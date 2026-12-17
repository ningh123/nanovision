"""Shared helpers for built-in rule family evaluators.

Everything here is pure (no I/O, no threads) and operates on the models from
``nanovision.models``. Evaluators keep their per-episode state on ``self``;
one evaluator instance exists per (camera, rule) binding and is rebuilt by
the engine when the camera/rule resets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..geometry import (
    crossing_direction,
    distance,
    point_in_polygon,
    point_in_rect,
    point_segment_distance,
    segment_crossed,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...models import Rule, Track, Zone

__all__ = [
    "AREA_KINDS",
    "LINE_BAND_RESET_SECONDS",
    "TRACK_STATE_TTL_SECONDS",
    "DirectionLatch",
    "FamilyEvaluator",
    "LineTracker",
    "area_zones",
    "b_param",
    "direction_gate",
    "f_param",
    "i_param",
    "index_zones",
    "inside_zones",
    "labels_param",
    "line_zones",
    "normalize_direction",
    "primary_track",
    "prune_stale",
    "zone_names_for",
]

# Zone kinds considered "area" (presence-style, reference point = feet).
AREA_KINDS = frozenset({"polygon", "rectangle"})
# Out-of-band time that resets per-direction line latches (line_crossing and
# counting share this constant: identical tripwire semantics).
LINE_BAND_RESET_SECONDS = 5.0
# Engine + evaluator prune absent per-track state after this much silence.
TRACK_STATE_TTL_SECONDS = 1800.0  # 30 minutes

_DIRECTIONS = ("both", "a_to_b", "b_to_a")


# --------------------------------------------------------------- param reads
def f_param(params: dict[str, Any], key: str, default: float) -> float:
    """Read a float param, falling back to ``default`` on bad values."""
    try:
        value = params.get(key)
        return float(value) if value is not None else float(default)
    except (TypeError, ValueError):
        return float(default)


def i_param(params: dict[str, Any], key: str, default: int) -> int:
    """Read an int param, falling back to ``default`` on bad values."""
    try:
        value = params.get(key)
        return int(value) if value is not None else int(default)
    except (TypeError, ValueError):
        return int(default)


def b_param(params: dict[str, Any], key: str, default: bool) -> bool:
    """Read a bool param, falling back to ``default`` on bad values."""
    value = params.get(key)
    return value if isinstance(value, bool) else default


def labels_param(params: dict[str, Any], key: str) -> list[str]:
    """Read a string-list param defensively (missing/None => empty list)."""
    value = params.get(key)
    if not isinstance(value, (list, tuple)):
        return []
    return [str(v) for v in value if isinstance(v, str) and v]


def normalize_direction(value: Any, default: str = "both") -> str:
    """Coerce a direction value into the enum (fallback ``default``)."""
    return value if value in _DIRECTIONS else default


def direction_gate(zone: Zone, params: dict[str, Any]) -> str:
    """Effective direction gate for a line zone.

    Precedence: ``params.direction`` wins when it is
    explicitly set to a valid direction (including ``"both"``, which disables
    gating); otherwise the zone's own ``direction`` applies.
    """
    from_params = params.get("direction")
    if from_params in _DIRECTIONS:
        return from_params
    return normalize_direction(getattr(zone, "direction", None))


# ------------------------------------------------------------------ geometry
def index_zones(zones: list[Zone]) -> list[tuple[Zone, list[tuple[float, float]]]]:
    """Pre-convert zone point models into plain tuples (once per tick)."""
    return [(z, [(p.x, p.y) for p in z.points]) for z in zones]


def inside_zones(
    ref: tuple[float, float],
    indexed: list[tuple[Zone, list[tuple[float, float]]]],
) -> list[Zone]:
    """Zones containing ``ref``; dispatches by kind over pre-indexed points."""
    hits: list[Zone] = []
    for zone, pts in indexed:
        if zone.kind == "polygon":
            ok = point_in_polygon(ref, pts)
        elif zone.kind == "rectangle":
            ok = len(pts) == 2 and point_in_rect(ref, pts[0], pts[1])
        elif zone.kind == "point":
            ok = len(pts) == 1 and distance(ref, pts[0]) <= zone.radius
        else:  # area families never receive line zones
            ok = False
        if ok:
            hits.append(zone)
    return hits


def area_zones(zones: list[Zone]) -> list[Zone]:
    """Zones with an area kind (polygon/rectangle)."""
    return [z for z in zones if z.kind in AREA_KINDS]


def line_zones(zones: list[Zone]) -> list[Zone]:
    """Zones with kind ``line``."""
    return [z for z in zones if z.kind == "line"]


def primary_track(tracks: list[Track]) -> Track | None:
    """Pick the cooldown/subject anchor: highest confidence, then lowest id."""
    if not tracks:
        return None
    best = tracks[0]
    for t in tracks[1:]:
        if (t.confidence, -t.track_id) > (best.confidence, -best.track_id):
            best = t
    return best


def zone_names_for(rule: Rule, entries: list[tuple[Track, list[Zone]]]) -> list[str]:
    """Names of rule zones containing at least one contributing track."""
    names: list[str] = []
    hit_ids: set[str] = set()
    for _t, hits in entries:
        hit_ids.update(z.id for z in hits)
    for z in rule.zones:
        if z.id in hit_ids and z.name not in names:
            names.append(z.name)
    return names


def prune_stale(
    last_seen: dict[int, float],
    now: float,
    *dicts: dict,
    ttl: float = TRACK_STATE_TTL_SECONDS,
) -> None:
    """Drop per-track entries not observed for ``ttl`` (bounded memory).

    ``last_seen`` maps track id -> last observation unix time; every ``dicts``
    entry keyed by the same track ids is pruned alongside it.
    """
    stale = [tid for tid, ts in last_seen.items() if now - ts > ttl]
    for tid in stale:
        last_seen.pop(tid, None)
        for d in dicts:
            d.pop(tid, None)


# --------------------------------------------------------------- line latches
@dataclass
class DirectionLatch:
    """Per (track, line zone) latch state shared by line_crossing/counting."""

    triggered: set[str] = field(default_factory=set)  # directions already fired
    out_since: float | None = None  # start of the current out-of-band period


class LineTracker:
    """Crossing detection shared by ``line_crossing`` and ``counting``.

    Implements the exact tripwire semantics of the legacy engine: reference
    point is the bbox CENTER, a crossing requires a segment intersection, the
    direction gate comes from :func:`direction_gate`, and per-direction
    latches reset after ``LINE_BAND_RESET_SECONDS`` out of the band.
    """

    def __init__(self) -> None:
        self._points: dict[int, tuple[tuple[float, float], float]] = {}
        self._latches: dict[int, dict[str, DirectionLatch]] = {}

    def forget(self, live_ids: set[int], now: float) -> None:
        """Reset per-track movement state for tracks absent this tick."""
        for tid in list(self._points):
            if tid not in live_ids:
                self._points.pop(tid, None)
                self._latches.pop(tid, None)

    def prune(self, now: float, ttl: float = TRACK_STATE_TTL_SECONDS) -> None:
        """Drop state of tracks not seen for ``ttl`` (bounded memory)."""
        stale = [tid for tid, (_pt, ts) in self._points.items() if now - ts > ttl]
        for tid in stale:
            self._points.pop(tid, None)
            self._latches.pop(tid, None)

    def crossings(
        self,
        tracks: list[Track],
        zones: list[Zone],
        now: float,
        gate_params: dict[str, Any],
        *,
        latch_per_direction: bool = True,
    ) -> list[tuple[Track, Zone, str]]:
        """Detect gated line crossings for one tick.

        Returns ``(track, zone, direction)`` tuples. When
        ``latch_per_direction`` is False (line_crossing ``per_crossing``
        mode) every crossing fires regardless of previous directions.
        """
        fired: list[tuple[Track, Zone, str]] = []
        for t in tracks:
            tid = t.track_id
            cur = (
                (t.bbox[0] + t.bbox[2]) / 2.0,
                (t.bbox[1] + t.bbox[3]) / 2.0,
            )
            latches = self._latches.setdefault(tid, {})
            for zone in zones:
                if len(zone.points) < 2:
                    continue
                a = (zone.points[0].x, zone.points[0].y)
                b = (zone.points[1].x, zone.points[1].y)
                latch = latches.setdefault(zone.id, DirectionLatch())
                prev = self._points.get(tid, (None, None))[0]
                if prev is not None and segment_crossed(prev, cur, a, b):
                    direction = crossing_direction(prev, cur, a, b)
                    gate = direction_gate(zone, gate_params)
                    if direction and gate in ("both", direction):
                        already = latch_per_direction and direction in latch.triggered
                        if not already:
                            fired.append((t, zone, direction))
                            if latch_per_direction:
                                latch.triggered.add(direction)
                # Band tracking: leaving the band for a while resets latches.
                if point_segment_distance(cur, a, b) <= zone.width:
                    latch.out_since = None
                elif latch.out_since is None:
                    latch.out_since = now
                elif now - latch.out_since >= LINE_BAND_RESET_SECONDS:
                    latch.triggered.clear()
                    latch.out_since = None
            self._points[tid] = (cur, now)
        return fired


# ---------------------------------------------------------------- base class
class FamilyEvaluator:
    """Base class for family evaluators (hooks are optional no-ops).

    Constructor convention (matches the registry ``factory`` contract):
    evaluators are built as ``factory(rule, ctx)`` once per (camera, rule)
    binding; both arguments are optional so tests can construct evaluators
    directly. Evaluators read the CURRENT rule from ``ctx.rule`` each tick.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        self._init_rule = rule
        self._init_ctx = ctx

    def evaluate(self, ctx) -> None:
        """Evaluate one tick; use ctx.emit/ctx.end_event/ctx.metric."""
        raise NotImplementedError

    def on_camera_reset(self) -> None:
        """Called when the engine forgets this camera's state."""

    def on_rule_reset(self) -> None:
        """Called when the engine forgets this rule's state."""
