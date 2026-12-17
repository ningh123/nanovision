"""Label family: label_rule (require|forbid compliance via stage labels).

Compliance rules over an attached detector stage's labels (``ctx.label``).
``require`` opens a per-track alarm while a track inside the area carries
NONE of ``require_labels``; ``forbid`` opens one while a track carries ANY
of them. Alarms end when the violation stops (label gained / lost) or the
track leaves the area for ``clear_after_seconds``.

If the configured ``label_stage`` is not configured on the camera, the
evaluator calls ``ctx.block("stage_missing")`` every tick and never
triggers; the engine surfaces this in ``EngineOutcome.runtime_blocked`` so
``GET /rules/{id}`` can report ``runtime_blocked: "stage_missing"``.
Labels are read defensively: tracks without a ``labels`` attribute (or
without the stage entry) are treated as having no labels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import (
    FamilyEvaluator,
    area_zones,
    f_param,
    index_zones,
    inside_zones,
    labels_param,
    prune_stale,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...models import Track
    from ..engine import FamilyContext

__all__ = [
    "LABEL_RULE_MODES",
    "DEFAULT_LABEL_STAGE",
    "LABEL_OBS_TOLERANCE_SECONDS",
    "LabelRuleEvaluator",
    "SPECS",
]

LABEL_RULE_MODES = ("require", "forbid")
DEFAULT_LABEL_STAGE = "ppe"
LABEL_RULE_CLEAR_AFTER_SECONDS = 3.0
#: How long a track's last label observation stays authoritative between
#: stage runs. Must comfortably exceed the slowest sane stage cadence
#: (``run_every_ms``) while not masking a genuinely dead stage for long.
LABEL_OBS_TOLERANCE_SECONDS = 2.0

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


class LabelRuleEvaluator(FamilyEvaluator):
    """Per-track compliance alarm driven by stage labels.

    Labels are SAMPLED: the stage runs at its own ``run_every_ms`` cadence,
    while the rule engine ticks at the analysis fps, and the tracker recreates
    track objects every tick. A tick without a stage entry for the stage
    (``ctx.label`` returning ``None``) is NOT evidence of compliance — the
    evaluator holds the track's last observation for
    ``LABEL_OBS_TOLERANCE_SECONDS`` before treating the stage as silent
    (which counts as no violation for ``forbid`` and as violation for
    ``require``, matching a stage that stopped producing labels).
    """

    def __init__(self, rule=None, ctx=None) -> None:
        super().__init__(rule, ctx)
        self._violation_since: dict[int, float] = {}
        self._clear_since: dict[int, float] = {}
        self._last_seen: dict[int, float] = {}
        # track_id -> (last observation ts, violating?)
        self._last_obs: dict[int, tuple[float, bool]] = {}

    def evaluate(self, ctx: FamilyContext) -> None:
        rule, now, params = ctx.rule, ctx.now, ctx.rule.params
        stage = params.get("label_stage")
        stage = stage if isinstance(stage, str) and stage else DEFAULT_LABEL_STAGE
        if not ctx.stage_configured(stage):
            ctx.block("stage_missing")
            return
        mode = params.get("mode")
        mode = mode if mode in LABEL_RULE_MODES else "require"
        labels = set(labels_param(params, "require_labels"))
        clear_after = f_param(params, "clear_after_seconds", LABEL_RULE_CLEAR_AFTER_SECONDS)
        min_dur = max(0.0, float(rule.min_duration_seconds))
        zones = area_zones(ctx.zones)
        indexed = index_zones(zones) if zones else None
        for t in ctx.tracks:
            tid = t.track_id
            self._last_seen[tid] = now
            inside = bool(inside_zones(_feet(t), indexed)) if indexed else True
            if not inside:
                self._violating_reset(tid)
                self._last_obs.pop(tid, None)
                self._absent_clear(ctx, tid, now, clear_after)
                continue
            observed = ctx.label(t, stage)
            if observed is not None:
                has_any = any(lb in observed for lb in labels)
                self._last_obs[tid] = (now, (not has_any) if mode == "require" else has_any)
            last_obs = self._last_obs.get(tid)
            if last_obs is not None and now - last_obs[0] <= LABEL_OBS_TOLERANCE_SECONDS:
                violating = last_obs[1]
            else:
                # No fresh observation: hold the last state briefly, then fall
                # back to the stage-silent default (see class docstring).
                violating = mode == "require"
            if violating:
                self._clear_since.pop(tid, None)
                self._violation_since.setdefault(tid, now)
                ctx.track_conditions.add(tid)
                started = self._violation_since[tid]
                if now - started >= min_dur and ctx.track_open_event(tid) is None:
                    payload: dict[str, Any] = {
                        "mode": mode,
                        "labels": sorted(labels),
                        "label_stage": stage,
                        "duration": round(now - started, 6),
                        "params": dict(params),
                    }
                    ctx.emit(
                        None,
                        "",
                        zones=ctx.zone_names([(t, [])]),
                        confidence=t.confidence,
                        track_ids=[tid],
                        payload=payload,
                        started_at=started,
                        subject_track_id=tid,
                        allow_when_open=True,
                        track_slot=True,
                    )
            else:
                self._violating_reset(tid)
                self._absent_clear(ctx, tid, now, clear_after)
        prune_stale(self._last_seen, now, self._violation_since, self._clear_since)

    def _violating_reset(self, tid: int) -> None:
        """Violation ended: restart the compliance timer."""
        self._violation_since.pop(tid, None)

    def _absent_clear(self, ctx: FamilyContext, tid: int, now: float, clear_after: float) -> None:
        """End the track's open event after ``clear_after`` of compliance."""
        if ctx.track_open_event(tid) is None:
            self._clear_since.pop(tid, None)
            return
        started = self._clear_since.setdefault(tid, now)
        if now - started >= clear_after:
            ev = ctx.track_open_event(tid)
            if ev is not None:
                ctx.end_event(ev)
            self._clear_since.pop(tid, None)


def _feet(t: Track) -> tuple[float, float]:
    return ((t.bbox[0] + t.bbox[2]) / 2.0, t.bbox[3])


def _build_specs():
    """Family spec for label_rule."""
    from ..registry import FamilySpec, ParamSpec, ZoneSpec

    return [
        FamilySpec(
            type="label_rule",
            name="Label Rule",
            category="safety",
            description="Compliance rule over an attached stage's labels: require that "
            "objects carry at least one of the labels (e.g. helmets) or forbid any of "
            "them (e.g. cigarettes). Never triggers when the stage is not configured.",
            zones=ZoneSpec(
                kinds=frozenset({"polygon", "rectangle"}),
                min_count=0,
                max_count=8,
                full_frame_when_empty=True,
            ),
            params={
                "mode": ParamSpec(
                    kind="enum",
                    choices=LABEL_RULE_MODES,
                    default="require",
                    title="Mode",
                    help="require: alarm while the labels are missing; forbid: alarm while "
                    "any label is present.",
                ),
                "require_labels": ParamSpec(
                    kind="str_list",
                    required=True,
                    title="Labels",
                    help="Label list the rule enforces (required for both modes).",
                ),
                "label_stage": ParamSpec(
                    kind="str",
                    default=DEFAULT_LABEL_STAGE,
                    title="Label stage",
                    help="Camera analysis stage whose labels are checked.",
                ),
                "clear_after_seconds": ParamSpec(
                    kind="seconds",
                    min=0.0,
                    default=LABEL_RULE_CLEAR_AFTER_SECONDS,
                    title="Clear after seconds",
                ),
                "min_area": ParamSpec(**_MIN_AREA),
                "max_area": ParamSpec(**_MAX_AREA),
            },
            requires_labels={DEFAULT_LABEL_STAGE: ()},  # any label vocabulary
            factory=LabelRuleEvaluator,
        ),
    ]


SPECS = _build_specs()
