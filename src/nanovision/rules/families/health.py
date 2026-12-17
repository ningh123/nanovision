"""Health family: camera_offline watchdog.

Exact port of the legacy ``_eval_offline`` engine method (health-kind event,
outage timer, 10 s online recovery window before the event is ended).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import FamilyEvaluator, f_param

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..engine import FamilyContext

__all__ = ["OFFLINE_SECONDS", "OFFLINE_CLEAR_ONLINE_SECONDS", "OfflineEvaluator", "SPECS"]

OFFLINE_SECONDS = 15.0
OFFLINE_CLEAR_ONLINE_SECONDS = 10.0  # constant: online time required to clear


class OfflineEvaluator(FamilyEvaluator):
    """Camera health watchdog: raise on sustained outage, clear on recovery.

    The event kind is ``health`` and the title is ``Camera offline: <name>``.
    Ignores tracks entirely; only ``ctx.camera_online`` matters.
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._offline_since: float | None = None
        self._online_since: float | None = None

    def evaluate(self, ctx: FamilyContext) -> None:
        now = ctx.now
        offline_after = f_param(ctx.rule.params, "offline_seconds", OFFLINE_SECONDS)
        if ctx.camera_online:
            self._offline_since = None
            if ctx.open_event is not None:
                if self._online_since is None:
                    self._online_since = now
                if now - self._online_since >= OFFLINE_CLEAR_ONLINE_SECONDS:
                    ctx.end_event(ctx.open_event)
                    self._online_since = None
            else:
                self._online_since = None
            return
        ctx.condition_holds = True
        self._online_since = None
        if self._offline_since is None:
            self._offline_since = now
        if ctx.open_event is None and now - self._offline_since >= offline_after:
            payload: dict[str, Any] = {
                "offline_seconds": offline_after,
                "params": dict(ctx.rule.params),
            }
            ctx.emit(
                f"Camera offline: {ctx.camera.name}",
                "",
                kind="health",
                zones=[],
                confidence=0.0,
                track_ids=[],
                payload=payload,
                started_at=self._offline_since,
                subject_track_id=None,
                allow_when_open=False,
            )


def _build_specs():
    """Family spec for camera_offline."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="camera_offline",
            name="Camera Offline",
            category="health",
            description="Health alarm when the camera stops delivering frames for the "
            "configured time; clears once the stream recovers.",
            zones=ZoneSpec(kinds=frozenset(), min_count=0, optional=True),
            params={
                "offline_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=OFFLINE_SECONDS,
                    title="Offline seconds",
                    help="Raise after the camera has been without frames this long.",
                ),
            },
            factory=OfflineEvaluator,
        ),
    ]


SPECS = _build_specs()
