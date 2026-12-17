"""Perimeter zone families: intrusion, line_crossing, region_entrance/exit.

These evaluators are exact ports of the legacy ``RuleEngine._eval_*``
methods (identical trigger, clear, cooldown, merge and payload semantics);
only the state ownership moved from engine-level ``_TrackState`` slots into
per-binding evaluator instances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..geometry import bbox_bottom_center
from .common import (
    FamilyEvaluator,
    LineTracker,
    area_zones,
    f_param,
    index_zones,
    inside_zones,
    line_zones,
    primary_track,
    prune_stale,
    zone_names_for,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...models import Track, Zone
    from ..engine import FamilyContext

__all__ = [
    "INTRUSION_CLEAR_AFTER_SECONDS",
    "LINE_CROSSING_COUNT_MODES",
    "DIRECTIONS",
    "IntrusionEvaluator",
    "LineCrossingEvaluator",
    "RegionEvaluator",
    "SPECS",
]

INTRUSION_CLEAR_AFTER_SECONDS = 2.0
REGION_CLEAR_AFTER_SECONDS = 2.0  # whitelisted param (unused by evaluators, legacy parity)
LINE_CROSSING_COUNT_MODES = ("per_track", "per_crossing")
DIRECTIONS = ("both", "a_to_b", "b_to_a")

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


def _presence_map(
    tracks: list[Track],
    indexed: list[tuple[Zone, list[tuple[float, float]]]],
    since: dict[int, float],
    absent_since: dict[int, float],
    now: float,
) -> dict[int, tuple[Track, list[Zone]]]:
    """Update per-track presence timers; return ``{track_id: (track, zones)}``.

    Port of the legacy ``_sync_area_tracks`` bookkeeping for evaluators that
    only need ``since`` / ``absent_since``. Covers every track present this
    tick (``zones`` is empty when the track is outside all zones).
    """
    present: dict[int, tuple[Track, list[Zone]]] = {}
    present_ids: set[int] = set()
    for t in tracks:
        tid = t.track_id
        present_ids.add(tid)
        hits = inside_zones(bbox_bottom_center(t.bbox), indexed)
        if hits:
            absent_since.pop(tid, None)
            if tid not in since:
                since[tid] = now
        else:
            since.pop(tid, None)
            absent_since.setdefault(tid, now)
        present[tid] = (t, hits)
    for tid in list(since):
        if tid not in present_ids:
            since.pop(tid, None)
            absent_since.setdefault(tid, now)
    return present


class IntrusionEvaluator(FamilyEvaluator):
    """Raise while any qualifying track stays inside >= min_duration.

    Clear: zone empty for ``clear_after_seconds`` ends the rule-level event.
    ``started_at`` is always the first qualifying observation.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._since: dict[int, float] = {}
        self._absent_since: dict[int, float] = {}
        self._clear_since: float | None = None

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        zones = area_zones(ctx.zones)
        if not zones:
            return
        clear_after = f_param(params, "clear_after_seconds", INTRUSION_CLEAR_AFTER_SECONDS)
        min_dur = max(0.0, float(rule.min_duration_seconds))
        indexed = index_zones(zones)
        present = _presence_map(ctx.tracks, indexed, self._since, self._absent_since, now)
        inside = [(t, hits) for t, hits in present.values() if hits]
        prune_stale(self._absent_since, now, self._since)

        qualifying = [
            (t, hits) for t, hits in inside if now - self._since.get(t.track_id, now) >= min_dur
        ]
        if qualifying:
            primary = primary_track([t for t, _ in qualifying])
            track_ids = sorted(t.track_id for t, _ in qualifying)
            started_at = min(self._since[t.track_id] for t, _ in qualifying)
            durations = {
                str(t.track_id): round(now - self._since[t.track_id], 6) for t, _ in qualifying
            }
            payload: dict[str, Any] = {
                "track_count": len(inside),
                "durations": durations,
                "clear_after_seconds": clear_after,
                "params": dict(params),
            }
            ctx.emit(
                None,
                "",
                zones=zone_names_for(rule, qualifying),
                confidence=max(t.confidence for t, _ in qualifying),
                track_ids=track_ids,
                payload=payload,
                started_at=started_at,
                subject_track_id=primary.track_id if primary else None,
                allow_when_open=False,
            )

        if ctx.open_event is not None:
            if inside:
                self._clear_since = None
                ctx.condition_holds = True
            else:
                if self._clear_since is None:
                    self._clear_since = now
                if now - self._clear_since >= clear_after:
                    ctx.end_event(ctx.open_event)
                    self._clear_since = None


class LineCrossingEvaluator(FamilyEvaluator):
    """Transient events when a track center segment crosses a line zone.

    Direction precedence: ``params.direction`` when explicitly set, else the
    zone direction (see :func:`~nanovision.rules.families.common.direction_gate`).
    ``count_mode="per_track"`` latches per direction until the track leaves
    the band for 5 s; ``per_crossing`` fires on every crossing.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._tracker = LineTracker()

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        zones = line_zones(ctx.zones)
        if not zones:
            return
        count_mode = params.get("count_mode", "per_track")
        live_ids = {t.track_id for t in ctx.tracks}
        self._tracker.forget(live_ids, now)
        self._tracker.prune(now)
        latch = count_mode != "per_crossing"
        for track, zone, direction in self._tracker.crossings(
            ctx.tracks, zones, now, params, latch_per_direction=latch
        ):
            payload = {
                "direction": direction,
                "count_mode": count_mode,
                "transient": True,
                "params": dict(params),
            }
            ctx.emit(
                None,
                "",
                zones=[zone.name],
                confidence=track.confidence,
                track_ids=[track.track_id],
                payload=payload,
                started_at=now,
                subject_track_id=track.track_id,
                transient=True,
                allow_when_open=True,
            )


class RegionEvaluator(FamilyEvaluator):
    """Shared inside/outside transition detection (entrance/exit families).

    ``entrance=True`` fires once when a track moves outside -> inside;
    ``entrance=False`` fires when a track that stayed inside >= the rule's
    ``min_duration_seconds`` moves inside -> outside. Both events are
    transient (raised and ended in the same tick).
    """

    def __init__(self, rule=None, ctx=None, *, entrance: bool) -> None:
        super().__init__(rule, ctx)
        self.entrance = entrance
        self._last_inside: dict[int, bool] = {}
        self._since: dict[int, float] = {}

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        zones = area_zones(ctx.zones)
        if not zones:
            return
        min_dur = 0.0 if self.entrance else max(0.0, float(rule.min_duration_seconds))
        indexed = index_zones(zones)
        live_ids = {t.track_id for t in ctx.tracks}
        for tid in list(self._last_inside):
            if tid not in live_ids:
                self._last_inside.pop(tid, None)
                self._since.pop(tid, None)
        prune_stale(self._since, now, self._last_inside)
        for t in ctx.tracks:
            tid = t.track_id
            hits = inside_zones(bbox_bottom_center(t.bbox), indexed)
            inside = bool(hits)
            was = self._last_inside.get(tid)
            if self.entrance:
                if was is False and inside:
                    payload: dict[str, Any] = {"transient": True, "params": dict(params)}
                    ctx.emit(
                        None,
                        "",
                        zones=zone_names_for(rule, [(t, hits)]),
                        confidence=t.confidence,
                        track_ids=[tid],
                        payload=payload,
                        started_at=now,
                        subject_track_id=tid,
                        transient=True,
                        allow_when_open=True,
                    )
            elif was is True and not inside:
                duration = (now - self._since[tid]) if tid in self._since else 0.0
                if duration >= min_dur:
                    payload = {
                        "inside_duration": round(duration, 6),
                        "transient": True,
                        "params": dict(params),
                    }
                    ctx.emit(
                        None,
                        "",
                        zones=[z.name for z in zones],
                        confidence=t.confidence,
                        track_ids=[tid],
                        payload=payload,
                        started_at=now,
                        subject_track_id=tid,
                        transient=True,
                        allow_when_open=True,
                    )
            if inside:
                if tid not in self._since:
                    self._since[tid] = now
            else:
                self._since.pop(tid, None)
            self._last_inside[tid] = inside


class RegionEntranceEvaluator(RegionEvaluator):
    """Transient event when a track transitions outside -> inside."""

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx, entrance=True)


class RegionExitEvaluator(RegionEvaluator):
    """Transient event when a track transitions inside -> outside."""

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx, entrance=False)


def _spec():  # pragma: no cover - import-time helper (avoids circular import)
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return FamilySpec, ParamSpec, ZoneSpec


def _build_specs() -> list[Any]:
    """Family specs for the four perimeter zone families."""
    FamilySpec, ParamSpec, ZoneSpec = _spec()
    clear_after = lambda default: ParamSpec(  # noqa: E731 - tiny spec helper
        kind="seconds",
        min=0.0,
        default=default,
        title="Clear after seconds",
        help="Seconds the zone must stay empty before the event is ended.",
    )
    return [
        FamilySpec(
            type="intrusion",
            name="Intrusion",
            category="perimeter",
            description="Alarm while an object stays inside a protected area for the "
            "configured minimum duration.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1),
            params={
                "clear_after_seconds": clear_after(INTRUSION_CLEAR_AFTER_SECONDS),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=IntrusionEvaluator,
        ),
        FamilySpec(
            type="line_crossing",
            name="Line Crossing",
            category="perimeter",
            description="Transient alarm each time an object crosses a drawn tripwire "
            "line, optionally filtered by crossing direction.",
            zones=ZoneSpec(kinds=frozenset({"line"}), min_count=1),
            params={
                "count_mode": ParamSpec(
                    kind="enum",
                    choices=LINE_CROSSING_COUNT_MODES,
                    default="per_track",
                    title="Count mode",
                    help="per_track fires once per direction until the track leaves the "
                    "band for 5 s; per_crossing fires on every crossing.",
                ),
                "direction": ParamSpec(
                    kind="enum",
                    choices=DIRECTIONS,
                    default="both",
                    title="Direction",
                    help="Overrides the zone direction when explicitly set.",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            metric_keys=(),
            factory=LineCrossingEvaluator,
        ),
        FamilySpec(
            type="region_entrance",
            name="Region Entrance",
            category="perimeter",
            description="Transient alarm the moment an object enters the region from outside.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1),
            params={
                "clear_after_seconds": clear_after(REGION_CLEAR_AFTER_SECONDS),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=RegionEntranceEvaluator,
        ),
        FamilySpec(
            type="region_exit",
            name="Region Exit",
            category="perimeter",
            description="Transient alarm when an object that stayed in the region leaves it.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1),
            params={
                "clear_after_seconds": clear_after(REGION_CLEAR_AFTER_SECONDS),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=RegionExitEvaluator,
        ),
    ]


SPECS = _build_specs()
