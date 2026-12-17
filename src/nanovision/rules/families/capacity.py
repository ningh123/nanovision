"""Capacity families: crowd_density and absence.

Exact ports of the legacy ``_eval_crowd_density`` / ``_eval_absence`` engine
methods (rule-level open events, threshold/emptiness timers, clear windows).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import (
    FamilyEvaluator,
    area_zones,
    f_param,
    index_zones,
    primary_track,
    prune_stale,
)
from .zones import _presence_map

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..engine import FamilyContext

__all__ = [
    "CROWD_COUNT_THRESHOLD",
    "CROWD_CLEAR_AFTER_SECONDS",
    "ABSENCE_MIN_DURATION_SECONDS",
    "ABSENCE_CLEAR_AFTER_SECONDS",
    "CrowdDensityEvaluator",
    "AbsenceEvaluator",
    "SPECS",
]

CROWD_COUNT_THRESHOLD = 3
CROWD_CLEAR_AFTER_SECONDS = 10.0
ABSENCE_MIN_DURATION_SECONDS = 60.0
ABSENCE_CLEAR_AFTER_SECONDS = 5.0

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


class CrowdDensityEvaluator(FamilyEvaluator):
    """Raise while the qualifying track count inside stays above threshold.

    Rule-level event: one open crowd event at a time; ends when the count
    stays below the threshold for ``clear_after_seconds``.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._track_since: dict[int, float] = {}
        self._track_absent: dict[int, float] = {}
        self._since: float | None = None  # sustained threshold start
        self._clear_since: float | None = None

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        zones = area_zones(ctx.zones)
        if not zones:
            return
        threshold = int(f_param(params, "count_threshold", CROWD_COUNT_THRESHOLD))
        min_dur = max(0.0, float(rule.min_duration_seconds))
        clear_after = f_param(params, "clear_after_seconds", CROWD_CLEAR_AFTER_SECONDS)
        present = _presence_map(
            ctx.tracks, index_zones(zones), self._track_since, self._track_absent, now
        )
        prune_stale(self._track_absent, now, self._track_since)
        inside = [(t, hits) for t, hits in present.values() if hits]
        count = len(inside)

        if count >= threshold:
            self._clear_since = None
            if self._since is None:
                self._since = now
            ctx.condition_holds = True
            if now - self._since >= min_dur:
                primary = primary_track([t for t, _ in inside])
                payload: dict[str, Any] = {
                    "count": count,
                    "threshold": threshold,
                    "clear_after_seconds": clear_after,
                    "params": dict(params),
                }
                ctx.emit(
                    None,
                    "",
                    zones=ctx.zone_names(inside),
                    confidence=max(t.confidence for t, _ in inside),
                    track_ids=sorted(t.track_id for t, _ in inside),
                    payload=payload,
                    started_at=self._since,
                    subject_track_id=primary.track_id if primary else None,
                    allow_when_open=False,
                )
        else:
            self._since = None
            if ctx.open_event is not None:
                if self._clear_since is None:
                    self._clear_since = now
                if now - self._clear_since >= clear_after:
                    ctx.end_event(ctx.open_event)
                    self._clear_since = None
            else:
                self._clear_since = None


class AbsenceEvaluator(FamilyEvaluator):
    """Raise when no qualifying track is inside for min_duration.

    The event stays open until a qualifying track returns (no fixed clear
    window on the empty side); ``started_at`` is when emptiness began.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._track_since: dict[int, float] = {}
        self._track_absent: dict[int, float] = {}
        self._last_seen_at: float | None = None
        self._empty_since: float | None = None
        self._clear_since: float | None = None

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        zones = [z for z in ctx.zones if z.kind in ("polygon", "rectangle", "point")]
        if not zones:
            return
        min_dur = float(rule.min_duration_seconds)
        if min_dur <= 0:
            min_dur = ABSENCE_MIN_DURATION_SECONDS
        clear_after = f_param(params, "clear_after_seconds", ABSENCE_CLEAR_AFTER_SECONDS)
        present = _presence_map(
            ctx.tracks, index_zones(zones), self._track_since, self._track_absent, now
        )
        prune_stale(self._track_absent, now, self._track_since)
        inside = [(t, hits) for t, hits in present.values() if hits]

        if inside:
            self._last_seen_at = now
            self._empty_since = None
            if ctx.open_event is not None:
                if self._clear_since is None:
                    self._clear_since = now
                if now - self._clear_since >= clear_after:
                    ctx.end_event(ctx.open_event)
                    self._clear_since = None
            else:
                self._clear_since = None
            return

        self._clear_since = None
        if ctx.open_event is not None:
            ctx.condition_holds = True
            return  # stay open until a qualifying track returns
        if self._empty_since is None:
            self._empty_since = now
        if now - self._empty_since >= min_dur:
            payload: dict[str, Any] = {
                "last_seen_at": self._last_seen_at if self._last_seen_at is not None else 0.0,
                "clear_after_seconds": clear_after,
                "params": dict(params),
            }
            ctx.emit(
                None,
                "",
                zones=[z.name for z in zones],
                confidence=0.0,
                track_ids=[],
                payload=payload,
                started_at=self._empty_since,
                subject_track_id=None,
                allow_when_open=False,
            )


def _build_specs():
    """Family specs for crowd_density and absence."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="crowd_density",
            name="Crowd Density",
            category="capacity",
            description="Alarm when the number of objects inside an area reaches the "
            "configured count, e.g. queue overflow or occupancy limits.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1),
            params={
                "count_threshold": ParamSpec(
                    kind="float",
                    min=2.0,
                    default=CROWD_COUNT_THRESHOLD,
                    title="Count threshold",
                    help="Trigger while at least this many qualifying objects are inside.",
                ),
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=CROWD_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=CrowdDensityEvaluator,
        ),
        FamilySpec(
            type="absence",
            name="Absence",
            category="capacity",
            description="Alarm when no expected object is detected inside an area for the "
            "configured time, e.g. an unattended stall or an empty post.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle", "point"}), min_count=1),
            params={
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=ABSENCE_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=AbsenceEvaluator,
        ),
    ]


SPECS = _build_specs()
