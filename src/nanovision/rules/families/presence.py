"""Presence family.

Open alarm while at least one matching track is inside the zone; the event
resolves (engine ends it) once the zone stays empty for ``clear_after_seconds``.
Stateful, works with any severity, and participates in escalation while the
occupancy condition holds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import FamilyEvaluator, area_zones, f_param, index_zones, prune_stale
from .zones import _presence_map

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..engine import FamilyContext

__all__ = ["PRESENCE_CLEAR_AFTER_SECONDS", "PresenceEvaluator", "SPECS"]

PRESENCE_CLEAR_AFTER_SECONDS = 2.0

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


class PresenceEvaluator(FamilyEvaluator):
    """Occupancy watchdog: open while >= 1 matching track is inside.

    Unlike ``intrusion`` there is no minimum-duration gate by default (the
    rule's ``min_duration_seconds`` still applies when raised above zero —
    the raise waits for the first track that has been inside that long).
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
        clear_after = f_param(params, "clear_after_seconds", PRESENCE_CLEAR_AFTER_SECONDS)
        min_dur = max(0.0, float(rule.min_duration_seconds))
        present = _presence_map(
            ctx.tracks, index_zones(zones), self._since, self._absent_since, now
        )
        prune_stale(self._absent_since, now, self._since)
        inside = [(t, hits) for t, hits in present.values() if hits]
        ctx.condition_holds = bool(inside)

        qualifying = [
            (t, hits) for t, hits in inside if now - self._since.get(t.track_id, now) >= min_dur
        ]
        if qualifying:
            payload: dict[str, Any] = {
                "track_count": len(inside),
                "clear_after_seconds": clear_after,
                "params": dict(params),
            }
            ctx.emit(
                None,
                "",
                zones=ctx.zone_names(qualifying),
                confidence=max(t.confidence for t, _ in qualifying),
                track_ids=sorted(t.track_id for t, _ in qualifying),
                payload=payload,
                started_at=min(self._since[t.track_id] for t, _ in qualifying),
                subject_track_id=None,
                allow_when_open=False,
            )

        open_ev = ctx.open_event
        if open_ev is not None:
            if inside:
                self._clear_since = None
            else:
                if self._clear_since is None:
                    self._clear_since = now
                if now - self._clear_since >= clear_after:
                    ctx.end_event(open_ev)
                    self._clear_since = None


def _build_specs():
    """Family spec for presence."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="presence",
            name="Presence",
            category="perimeter",
            description="Alarm stays open while any matching object is inside the area and "
            "resolves once the area stays empty for the clear window.",
            zones=ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1, max_count=8),
            params={
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=PRESENCE_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                    help="Seconds the zone must stay empty before the event resolves.",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            factory=PresenceEvaluator,
        ),
    ]


SPECS = _build_specs()
