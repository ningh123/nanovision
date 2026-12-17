"""Object lifecycle families: object_left (unattended) and object_removed.

``object_left``: a NEW track (first seen after the camera/rule's
``ignore_existing_seconds`` startup window) that enters the zone and stays
for ``min_duration_seconds`` opens a per-track alarm until it has been
absent for ``clear_after_seconds``.

``object_removed``: a monitored object that was present in the zone during
the ``baseline_seconds`` startup window and then disappears for
``min_duration_seconds`` opens a per-track alarm; it resolves when the
object returns or after ``rearm_seconds``, after which the object re-arms
through a fresh baseline window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import (
    FamilyEvaluator,
    area_zones,
    f_param,
    index_zones,
    inside_zones,
    prune_stale,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...models import Track, Zone
    from ..engine import FamilyContext

__all__ = [
    "OBJECT_LEFT_MIN_DURATION_SECONDS",
    "OBJECT_LEFT_CLEAR_AFTER_SECONDS",
    "OBJECT_LEFT_IGNORE_EXISTING_SECONDS",
    "OBJECT_REMOVED_BASELINE_SECONDS",
    "OBJECT_REMOVED_MIN_DURATION_SECONDS",
    "OBJECT_REMOVED_REARM_SECONDS",
    "ObjectLeftEvaluator",
    "ObjectRemovedEvaluator",
    "SPECS",
]

OBJECT_LEFT_MIN_DURATION_SECONDS = 10.0
OBJECT_LEFT_CLEAR_AFTER_SECONDS = 5.0
OBJECT_LEFT_IGNORE_EXISTING_SECONDS = 60.0
OBJECT_REMOVED_BASELINE_SECONDS = 30.0
OBJECT_REMOVED_MIN_DURATION_SECONDS = 5.0
OBJECT_REMOVED_REARM_SECONDS = 300.0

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


class _ZonePresence:
    """Per-tick zone presence helper (bbox bottom-center reference)."""

    @staticmethod
    def inside_map(tracks: list[Track], zones: list[Zone]) -> dict[int, list[Zone]]:
        indexed = index_zones(zones)
        return {t.track_id: inside_zones(_feet(t), indexed) for t in tracks}


def _feet(t: Track) -> tuple[float, float]:
    return ((t.bbox[0] + t.bbox[2]) / 2.0, t.bbox[3])


class ObjectLeftEvaluator(FamilyEvaluator):
    """Unattended-object alarm for NEW tracks that linger inside a zone.

    Tracks first seen during the initial ``ignore_existing_seconds`` of the
    binding are treated as pre-existing scenery and never trigger (their ids
    are latched for the evaluator's lifetime). The window boundary is
    inclusive: a track whose FIRST sighting happens exactly at
    ``born_at + ignore_existing_seconds`` is new and eligible.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._born_at: float | None = None
        self._first_seen: dict[int, float] = {}
        self._ignored: set[int] = set()
        self._since: dict[int, float] = {}  # zone-entry start
        self._absent_since: dict[int, float] = {}
        self._raised: set[int] = set()

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        zones = area_zones(ctx.zones)
        if not zones:
            return
        min_dur = f_param(params, "min_duration_seconds", OBJECT_LEFT_MIN_DURATION_SECONDS)
        clear_after = f_param(params, "clear_after_seconds", OBJECT_LEFT_CLEAR_AFTER_SECONDS)
        ignore = f_param(params, "ignore_existing_seconds", OBJECT_LEFT_IGNORE_EXISTING_SECONDS)
        if self._born_at is None:
            self._born_at = now
        hits_map = _ZonePresence.inside_map(ctx.tracks, zones)

        for t in ctx.tracks:
            tid = t.track_id
            if tid not in self._first_seen:
                self._first_seen[tid] = now
                if now - self._born_at < ignore:
                    self._ignored.add(tid)
            if not hits_map[tid]:
                self._since.pop(tid, None)
                self._absent_since.setdefault(tid, now)
            else:
                self._absent_since.pop(tid, None)
                self._since.setdefault(tid, now)

        # Clear/reset tracks absent for the clear window (ends their event).
        for tid, absent_at in list(self._absent_since.items()):
            if now - absent_at < clear_after:
                continue
            ev = ctx.track_open_event(tid)
            if ev is not None:
                ctx.end_event(ev)
            self._raised.discard(tid)
            self._since.pop(tid, None)
        prune_stale(self._absent_since, now, self._first_seen, self._since)

        for t in ctx.tracks:
            tid = t.track_id
            if tid in self._ignored:
                continue
            if self._since.get(tid) is not None:
                # inside this tick -> open event (if any) condition-backed
                ctx.track_conditions.add(tid)
            if tid in self._raised:
                continue
            since = self._since.get(tid)
            if since is None or now - since < min_dur:
                continue
            if ctx.track_open_event(tid) is not None:
                continue
            payload: dict[str, Any] = {
                "dwell": round(now - since, 6),
                "min_duration_seconds": min_dur,
                "clear_after_seconds": clear_after,
                "ignore_existing_seconds": ignore,
                "params": dict(params),
            }
            raised = ctx.emit(
                None,
                "",
                zones=ctx.zone_names([(t, hits_map[tid])]),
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


class ObjectRemovedEvaluator(FamilyEvaluator):
    """Missing-object alarm for baselined static objects.

    Lifecycle per monitored track:

    1. *baseline*: during the first ``baseline_seconds`` of the binding,
       every matching track observed inside the zone becomes a candidate;
    2. *armed* (after baseline): a candidate absent for
       ``min_duration_seconds`` opens a per-track event
       (``started_at`` = when the absence began, mirroring ``absence``);
    3. *resolve*: the object returns (event ends immediately) or the event
       has been open for ``rearm_seconds`` (event ends, timeout path);
    4. *re-arm*: after a resolve the object must be present again for a full
       ``baseline_seconds`` window before it is monitored once more.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._born_at: float | None = None
        self._candidates: set[int] = set()
        self._monitored: set[int] = set()
        self._last_present: dict[int, float] = {}
        self._rearm_since: dict[int, float] = {}
        self._raised: set[int] = set()

    def evaluate(self, ctx: FamilyContext) -> None:
        now, params = ctx.now, ctx.rule.params
        zones = area_zones(ctx.zones)
        if not zones:
            return
        baseline = f_param(params, "baseline_seconds", OBJECT_REMOVED_BASELINE_SECONDS)
        min_dur = f_param(params, "min_duration_seconds", OBJECT_REMOVED_MIN_DURATION_SECONDS)
        rearm = f_param(params, "rearm_seconds", OBJECT_REMOVED_REARM_SECONDS)
        if self._born_at is None:
            self._born_at = now
        in_baseline_window = now - self._born_at < baseline
        baseline_over = now - self._born_at >= baseline
        hits_map = _ZonePresence.inside_map(ctx.tracks, zones)
        live_ids = set(hits_map)

        # Presence recording + re-arm completion (present objects only).
        for t in ctx.tracks:
            tid = t.track_id
            if not hits_map[tid]:
                continue
            self._last_present[tid] = now
            if in_baseline_window:
                self._candidates.add(tid)
            rearming_since = self._rearm_since.get(tid)
            if rearming_since is not None and now - rearming_since >= baseline:
                self._rearm_since.pop(tid, None)
                self._monitored.add(tid)
                self._last_present[tid] = now

        # Initial arming: candidates become monitored once the baseline window
        # has passed (including candidates already absent at that point).
        if baseline_over:
            for tid in self._candidates:
                if tid not in self._monitored and tid not in self._rearm_since:
                    self._monitored.add(tid)

        # Re-arm restart: a re-arming object that vanished mid-window loses
        # its timer; a fresh full baseline window starts on its return.
        for tid in list(self._rearm_since):
            if tid not in live_ids:
                self._rearm_since.pop(tid, None)

        # Resolve path 1: a monitored object returned.
        for t in ctx.tracks:
            tid = t.track_id
            if tid in self._monitored and hits_map[tid]:
                ev = ctx.track_open_event(tid)
                if ev is not None:
                    ctx.end_event(ev)
                    self._raised.discard(tid)
                    self._monitored.discard(tid)
                    self._rearm_since[tid] = now

        # Resolve path 2: rearm timeout for still-open events.
        for tid in list(self._raised):
            ev = ctx.track_open_event(tid)
            if ev is not None and now - ev.started_at >= rearm:
                ctx.end_event(ev)
                self._raised.discard(tid)
                self._monitored.discard(tid)
                self._rearm_since[tid] = now

        self._prune(now, live_ids)

        # Raise: monitored objects absent >= min_duration. Absent objects are
        # never in ctx.tracks, hence the iteration over the monitored set and
        # the absence-family confidence convention (0.0).
        for tid in sorted(self._monitored):
            if tid in self._raised or tid in live_ids:
                continue
            last = self._last_present.get(tid)
            if last is None or now - last < min_dur:
                continue
            if ctx.track_open_event(tid) is not None:
                continue
            payload: dict[str, Any] = {
                "absent_seconds": round(now - last, 6),
                "baseline_seconds": baseline,
                "min_duration_seconds": min_dur,
                "rearm_seconds": rearm,
                "params": dict(params),
            }
            raised = ctx.emit(
                None,
                "",
                zones=[z.name for z in zones],
                confidence=0.0,
                track_ids=[tid],
                payload=payload,
                started_at=last,
                subject_track_id=tid,
                allow_when_open=True,
                track_slot=True,
            )
            if raised.event is not None:
                self._raised.add(tid)
            ctx.track_conditions.add(tid)

    def _prune(self, now: float, live_ids: set[int]) -> None:
        """Drop per-track entries not observed for the 30-minute TTL."""
        from .common import TRACK_STATE_TTL_SECONDS

        stale = [
            tid
            for tid, ts in self._last_present.items()
            if now - ts > TRACK_STATE_TTL_SECONDS and tid not in self._monitored
        ]
        for tid in stale:
            self._last_present.pop(tid, None)
            self._candidates.discard(tid)


def _build_specs():
    """Family specs for object_left and object_removed."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="object_left",
            name="Object Left",
            category="safety",
            description="Unattended-object detection: a new object that enters the area "
            "and stays for the minimum duration raises an alarm until it is gone.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1, max_count=4),
            params={
                "min_duration_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=OBJECT_LEFT_MIN_DURATION_SECONDS,
                    title="Min duration seconds",
                ),
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=OBJECT_LEFT_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "ignore_existing_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=OBJECT_LEFT_IGNORE_EXISTING_SECONDS,
                    title="Ignore existing seconds",
                    help="Objects already present during this startup window never trigger.",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=ObjectLeftEvaluator,
        ),
        FamilySpec(
            type="object_removed",
            name="Object Removed",
            category="safety",
            description="Missing-object detection: an object present during the baseline "
            "window that disappears raises an alarm until it returns or the rearm "
            "timeout resolves the episode.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1, max_count=4),
            params={
                "baseline_seconds": ParamSpec(
                    kind="seconds",
                    min=1.0,
                    default=OBJECT_REMOVED_BASELINE_SECONDS,
                    title="Baseline seconds",
                ),
                "min_duration_seconds": ParamSpec(
                    kind="seconds",
                    min=1.0,
                    default=OBJECT_REMOVED_MIN_DURATION_SECONDS,
                    title="Min duration seconds",
                ),
                "rearm_seconds": ParamSpec(
                    kind="seconds",
                    min=1.0,
                    default=OBJECT_REMOVED_REARM_SECONDS,
                    title="Rearm seconds",
                    help="Resolve the alarm after this long open; baseline re-arms after.",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=ObjectRemovedEvaluator,
        ),
    ]


SPECS = _build_specs()
