"""Behavior families: dwell and loitering.

Exact ports of the legacy ``_eval_dwell`` / ``_eval_loitering`` engine
methods (per-track open events on the engine's track slots, once-per-episode
latches, mean-speed loitering gate with sustained-violation reset).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from .common import (
    FamilyEvaluator,
    area_zones,
    b_param,
    f_param,
    index_zones,
    prune_stale,
)
from .zones import _presence_map

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...models import Track
    from ..engine import FamilyContext

__all__ = [
    "DWELL_CLEAR_AFTER_SECONDS",
    "LOITERING_MIN_DURATION_SECONDS",
    "LOITERING_MAX_SPEED",
    "LOITERING_CLEAR_AFTER_SECONDS",
    "MAX_SPEED_SAMPLES",
    "DwellEvaluator",
    "LoiteringEvaluator",
    "SPECS",
]

DWELL_CLEAR_AFTER_SECONDS = 2.0
LOITERING_MIN_DURATION_SECONDS = 30.0
LOITERING_MAX_SPEED = 0.02
LOITERING_CLEAR_AFTER_SECONDS = 5.0
MAX_SPEED_SAMPLES = 512  # cap per-track speed history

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


class _TrackPresenceEvaluator(FamilyEvaluator):
    """Shared bookkeeping for families with per-track area presence events."""

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._since: dict[int, float] = {}
        self._absent_since: dict[int, float] = {}

    def _sync(self, ctx: FamilyContext) -> dict[int, tuple[Track, list]]:
        """Update presence timers; return ``{track_id: (track, zones)}``."""
        return _presence_map(
            ctx.tracks, index_zones(area_zones(ctx.zones)), self._since, self._absent_since, ctx.now
        )

    def _clear_absent(self, ctx: FamilyContext, clear_after: float) -> None:
        """End/reset tracks absent for ``clear_after`` (legacy port)."""
        now = ctx.now
        for tid, absent_at in list(self._absent_since.items()):
            if now - absent_at < clear_after:
                continue
            ev = ctx.track_open_event(tid)
            if ev is not None:
                ctx.end_event(ev)
            self._raised.discard(tid)  # type: ignore[attr-defined]
            self._since.pop(tid, None)
            self._extra_reset(tid)

    def _extra_reset(self, tid: int) -> None:
        """Hook for family-specific per-track resets."""


class DwellEvaluator(_TrackPresenceEvaluator):
    """Per-track presence alarm; once per track by default.

    ``trigger_once_per_track`` latches the raise until the track leaves the
    zone for ``clear_after_seconds``; with False the track's open event is
    replaced whenever the duration grows past the cooldown.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._raised: set[int] = set()

    def _extra_reset(self, tid: int) -> None:
        self._raised.discard(tid)

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        if not area_zones(ctx.zones):
            return
        once = b_param(params, "trigger_once_per_track", True)
        clear_after = f_param(params, "clear_after_seconds", DWELL_CLEAR_AFTER_SECONDS)
        min_dur = max(0.0, float(rule.min_duration_seconds))
        present = self._sync(ctx)
        self._clear_absent(ctx, clear_after)
        prune_stale(self._absent_since, now, self._since)

        for t in ctx.tracks:
            _t, hits = present[t.track_id]
            if not hits:
                continue
            # Condition marker for escalation: the track is inside, so its
            # open event (if any) is still condition-backed this tick.
            ctx.track_conditions.add(t.track_id)
            since = self._since.get(t.track_id)
            if since is None or now - since < min_dur:
                continue
            if once and t.track_id in self._raised:
                continue
            open_ev = ctx.track_open_event(t.track_id)
            replace = open_ev if (not once and open_ev is not None) else None
            payload: dict[str, Any] = {
                "duration": round(now - since, 6),
                "trigger_once_per_track": once,
                "clear_after_seconds": clear_after,
                "params": dict(params),
            }
            raised = ctx.emit(
                None,
                "",
                zones=ctx.zone_names([(t, hits)]),
                confidence=t.confidence,
                track_ids=[t.track_id],
                payload=payload,
                started_at=since,
                subject_track_id=t.track_id,
                allow_when_open=True,
                replace_open=replace is not None,
                track_slot=True,
            )
            if raised.event is not None and once:
                self._raised.add(t.track_id)


class LoiteringEvaluator(_TrackPresenceEvaluator):
    """Long presence with low mean speed; clears on speed/zone exit."""

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._raised: set[int] = set()
        self._speeds: dict[int, list[float]] = {}
        self._speed_violation_since: dict[int, float] = {}

    def _extra_reset(self, tid: int) -> None:
        self._raised.discard(tid)
        self._speeds.pop(tid, None)
        self._speed_violation_since.pop(tid, None)

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        if not area_zones(ctx.zones):
            return
        min_dur = float(rule.min_duration_seconds)
        if min_dur <= 0:
            min_dur = LOITERING_MIN_DURATION_SECONDS
        max_speed = f_param(params, "max_speed", LOITERING_MAX_SPEED)
        clear_after = f_param(params, "clear_after_seconds", LOITERING_CLEAR_AFTER_SECONDS)
        present = self._sync(ctx)
        # Tracks missing this tick lose their speed history (legacy parity).
        for tid in list(self._speeds):
            if tid not in present:
                self._speeds.pop(tid, None)
                self._speed_violation_since.pop(tid, None)
        self._clear_absent(ctx, clear_after)
        prune_stale(self._absent_since, now, self._since, self._speeds, self._speed_violation_since)

        for t in ctx.tracks:
            tid = t.track_id
            _t, hits = present[tid]
            if not hits:
                continue
            ctx.track_conditions.add(tid)
            speeds = self._speeds.setdefault(tid, [])
            speed = math.hypot(t.velocity[0], t.velocity[1])
            speeds.append(speed)
            if len(speeds) > MAX_SPEED_SAMPLES:
                del speeds[: len(speeds) - MAX_SPEED_SAMPLES]
            mean_speed = sum(speeds) / len(speeds)
            if mean_speed > max_speed:
                self._speed_violation_since.setdefault(tid, now)
            else:
                self._speed_violation_since.pop(tid, None)
            # Sustained speed violation clears the episode (and open event).
            violation = self._speed_violation_since.get(tid)
            if violation is not None and now - violation >= clear_after:
                open_ev = ctx.track_open_event(tid)
                if open_ev is not None:
                    ctx.end_event(open_ev)
                self._raised.discard(tid)
                self._since.pop(tid, None)
                speeds.clear()
                self._speed_violation_since.pop(tid, None)
                continue
            since = self._since.get(tid)
            if (
                tid in self._raised
                or since is None
                or now - since < min_dur
                or mean_speed > max_speed
            ):
                continue
            payload: dict[str, Any] = {
                "duration": round(now - since, 6),
                "mean_speed": round(mean_speed, 6),
                "max_speed": max_speed,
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
    """Family specs for dwell and loitering."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="dwell",
            name="Dwell",
            category="behavior",
            description="Alarm when a specific object remains in an area longer than the "
            "configured time, once per object until it leaves.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1),
            params={
                "trigger_once_per_track": ParamSpec(
                    kind="bool", default=True, title="Trigger once per track"
                ),
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=DWELL_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=DwellEvaluator,
        ),
        FamilySpec(
            type="loitering",
            name="Loitering",
            category="behavior",
            description="Detects objects that stay within an area unusually long while "
            "barely moving.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1),
            params={
                "max_speed": ParamSpec(
                    kind="float",
                    min=0.0,
                    exclusive_min=True,
                    default=LOITERING_MAX_SPEED,
                    title="Max speed",
                    help="Mean speed (normalized units/s) under which presence counts as "
                    "loitering.",
                ),
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=LOITERING_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=LoiteringEvaluator,
        ),
    ]


SPECS = _build_specs()
