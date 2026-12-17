"""Deterministic rule engine with a plugin family registry (pure).

The engine evaluates camera tracks against configured rules on every analysis
tick and produces :class:`EngineOutcome` results. It keeps only in-memory
bookkeeping (open events, cooldown anchors, per-family evaluator bindings);
event persistence and notification dispatch live in other modules. No I/O and
no threads: identical inputs always produce identical outputs.

Family dispatch: every rule type is described by a
:class:`~nanovision.rules.registry.FamilySpec` in
:data:`~nanovision.rules.registry.registry`. The engine keeps the GENERIC
concerns — gating (enabled -> armed -> schedule), track filtering, cooldown /
merge-window plumbing, escalation, pruning and outcome reduction — and hands
each rule to a per-(camera, rule) evaluator instance built by ``spec.factory``.
Evaluators receive a :class:`FamilyContext` per tick and produce events only
through ``ctx.emit``. The 9 legacy families (intrusion, line_crossing,
loitering, dwell, region_entrance, region_exit, crowd_density, absence,
camera_offline) keep their exact trigger/clear/payload semantics; the new
families (presence, zone_count, counting, object_left, object_removed,
no_parking, label_rule, hotspot) live in ``rules/families/``.

Line direction precedence: ``params.direction`` ("both" / "a_to_b" /
"b_to_a") wins whenever it is explicitly set to a valid direction — including
"both", which disables gating; otherwise the zone's own ``direction`` applies.
Implemented in
:func:`~nanovision.rules.families.common.direction_gate`.

Merge window anchor: a new trigger batch merges into an open event while
``now - last_contributor_ts <= merge_window_seconds``. The anchor moves to the
last ACCEPTED contributor time (it starts at ``started_at``); no-op merge
attempts (no new track ids) do not move it, so a steady crowd cannot extend
the window indefinitely.

Sustained-condition escalation: while a stateful event is open and its
condition still holds this tick (the evaluator reports via
``ctx.condition_holds`` / ``ctx.track_conditions``), the first escalation
ladder entry with ``now - event.started_at >= after_seconds`` whose severity
outranks the event's current severity (per ``SEVERITY_ORDER``) upgrades it.
The engine mutates its cached event and appends an entry to
``EngineOutcome.escalated``::

    {"event_id": str, "severity": str, "camera_id": str, "rule_id": str, "ts": float}

Integration contract (pipeline ``_process_outcome``): for each entry fetch the
event, set ``event.severity = severity``, record ``event.payload["escalated_to"]
= severity``, persist with ``EventStore.update(event)`` and publish
``event.updated`` on the bus. The engine NEVER downgrades a severity.

Runtime blocking: families that depend on optional camera stages report
``ctx.block("stage_missing")`` per tick; the engine copies this into
``EngineOutcome.runtime_blocked``::

    {"camera_id": str, "rule_id": str, "type": str, "reason": str}

(one entry per rule per tick, deduplicated). Blocked rules stay enabled but
never trigger; ``GET /rules/{id}`` can surface ``runtime_blocked`` later.

Metrics: families call ``ctx.metric(key, value, accumulate=False)``. With
a sink configured (``RuleEngine(metric_sink=...)``) this forwards to
``sink(camera_id, rule_id, key, value, ts, accumulate)``; without a sink it is
a no-op. ``accumulate=True`` marks counter increments (the sink sums them);
``False`` marks gauges. Rate limiting/flushing is the sink's concern.

Bounded memory: per-rule track slots absent for more than 30 minutes are
pruned (tracks holding an open event are exempt so long clear windows still
end correctly), evaluator-owned per-track state prunes on the same TTL, and
cooldown anchors older than 24 hours are dropped.

All timestamps are unix seconds (float). ``started_at`` of a raised event is
always the first observation time of the qualifying condition, even when a
``min_duration_seconds`` gate delayed the actual raise.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from ..ids import new_id
from ..models import SEVERITY_ORDER, Camera, Event, Rule, Track, Zone
from .geometry import bbox_area
from .registry import FamilySpec, register_builtin_families, registry
from .schedule import schedule_is_active

log = logging.getLogger(__name__)

__all__ = ["EmitResult", "EngineOutcome", "FamilyContext", "RuleEngine"]

# ---- bookkeeping bounds ------------------------------------------------------
TRACK_STATE_TTL_SECONDS = 1800.0  # prune track slots absent > 30 minutes
COOLDOWN_TTL_SECONDS = 86400.0  # prune cooldown anchors older than 24 hours

_MAX_ZONES_ENGINE = 16  # defensive store-level mirror (store enforces the real cap)


class EngineOutcome(BaseModel):
    """Everything one tick produced for one camera.

    - ``raised``: complete Event objects (state="open"); transient families
      (line_crossing, region_*) are raised AND immediately ended, marked with
      ``payload["transient"] = True`` and mirrored in ``ended``.
    - ``ended``: ``(event_id, ended_at)`` tuples for stateful events whose
      clear condition was met.
    - ``contributors``: merge-window additions
      ``{"event_id", "track_ids": [...]}`` (one entry per accepted merge).
    - ``escalated``: severity upgrades per the rule's escalation ladder —
      ``{"event_id", "severity", "camera_id", "rule_id", "ts"}``; the pipeline
      persists via ``EventStore.update`` (setting ``payload["escalated_to"]``)
      and publishes ``event.updated`` (see module docstring).
    - ``runtime_blocked``: rules that could not run for an environmental
      reason — ``{"camera_id", "rule_id", "type", "reason"}`` (e.g.
      ``reason="stage_missing"``), one entry per rule per tick.
    """

    raised: list[Event] = Field(default_factory=list)
    ended: list[tuple[str, float]] = Field(default_factory=list)
    contributors: list[dict] = Field(default_factory=list)
    escalated: list[dict] = Field(default_factory=list)
    runtime_blocked: list[dict] = Field(default_factory=list)


@dataclass
class EmitResult:
    """Result of one family ``ctx.emit`` call.

    ``event`` is the freshly raised Event, or None when the call was
    suppressed (open-event gate, cooldown) or MERGED into the open event as a
    contributor (``merged=True``).
    """

    event: Event | None = None
    merged: bool = False


@dataclass
class _TrackState:
    """Engine-side slot for one track's open event (per rule)."""

    track_id: int
    open_event: Event | None = None
    last_seen: float | None = None  # pruned when silent > TRACK_STATE_TTL_SECONDS


@dataclass
class _RuleState:
    """Per-(camera, rule) engine bookkeeping (slots + merge anchors)."""

    open_event: Event | None = None  # per-rule slot (intrusion/crowd/absence/...)
    tracks: dict[int, _TrackState] = field(default_factory=dict)
    contributed_at: dict[str, float] = field(default_factory=dict)  # merge anchors
    scratch: dict[str, Any] = field(default_factory=dict)  # ctx.state (shared)

    def track_state(self, track_id: int) -> _TrackState:
        """Return (creating if needed) the state slot for ``track_id``."""
        st = self.tracks.get(track_id)
        if st is None:
            st = _TrackState(track_id=track_id)
            self.tracks[track_id] = st
        return st


@dataclass
class _FamilyBinding:
    """Evaluator instance + spec for one (camera, rule) pair."""

    spec: FamilySpec
    evaluator: Any
    created_at: float


class FamilyContext:
    """Engine-provided evaluation context handed to family evaluators.

    One instance per (rule, tick). Persistent per-(camera, rule) state that
    evaluators do NOT keep on ``self`` can live in ``ctx.state`` (a plain
    dict owned by the engine's ``_RuleState``). Evaluators raise events only
    through :meth:`emit` and end them through :meth:`end_event` /
    :meth:`end_all`.
    """

    def __init__(
        self,
        engine: RuleEngine,
        camera: Camera,
        rule: Rule,
        spec: FamilySpec,
        state: _RuleState,
        tracks: list[Track],
        now: float,
        dt: datetime,
        camera_online: bool,
        outcome: EngineOutcome,
    ) -> None:
        self.engine = engine
        self.camera = camera
        self.rule = rule
        self.spec = spec
        self.state = state.scratch  # per (camera, rule), in-memory only
        self.zones = rule.zones
        self.tracks = tracks
        self.now = now
        self.dt = dt
        self.camera_online = camera_online
        self._outcome = outcome
        self._slots = state
        # Condition reporting (escalation): evaluators set these while the
        # qualifying condition of their open event(s) still holds.
        self.condition_holds = False
        self.track_conditions: set[int] = set()
        self.blocked: list[str] = []

    # ----------------------------------------------------------- conditions
    def block(self, reason: str) -> None:
        """Report this rule as runtime-blocked for the tick (deduplicated)."""
        if reason not in self.blocked:
            self.blocked.append(reason)

    # -------------------------------------------------------------- events
    @property
    def open_event(self) -> Event | None:
        """The rule-slot open event (None when none is open)."""
        return self._slots.open_event

    def track_open_event(self, track_id: int) -> Event | None:
        """The open event stored on ``track_id``'s slot (None otherwise)."""
        st = self._slots.tracks.get(track_id)
        return st.open_event if st is not None else None

    def emit(
        self,
        title: str | None,
        description: str = "",
        *,
        track_ids: list[int],
        zones: Any = None,
        confidence: float | None = None,
        severity: str | None = None,
        transient: bool = False,
        payload: dict[str, Any] | None = None,
        allow_when_open: bool = True,
        replace_open: bool = False,
        dry_run: bool = False,
        subject_track_id: int | None = None,
        track_slot: bool = False,
        kind: str = "rule",
        started_at: float | None = None,
    ) -> EmitResult:
        """Shared merge-or-raise path (cooldown, merge window, suppression).

        ``title=None`` uses the legacy automatic title
        ``"<rule name> on <camera name>"``. ``zones`` accepts zone names or
        Zone models (normalized to names). ``confidence=None`` derives the
        max confidence of the contributing tracks. ``severity=None`` keeps
        the rule severity. Metric-only families (``spec.emits_events=False``)
        may not raise events. The Event object is only constructed (and an id
        allocated) after every gate passes.
        """
        if not self.spec.emits_events:
            raise RuntimeError(f"family {self.spec.type} is metric-only and cannot emit events")
        names: list[str]
        if not zones:
            names = []
        else:
            names = [z if isinstance(z, str) else str(getattr(z, "name", "")) for z in zones]
        event = self.engine._emit(
            self.rule,
            self.camera,
            self.now,
            self._outcome,
            self._slots,
            zone_names=names,
            description=description,
            confidence=self._confidence_for(track_ids) if confidence is None else float(confidence),
            track_ids=list(track_ids),
            payload=payload if payload is not None else {},
            started_at=self.now if started_at is None else float(started_at),
            subject_tid=subject_track_id,
            transient=transient,
            allow_when_open=allow_when_open,
            replace_open=self._resolve_replace(replace_open, subject_track_id),
            track_slot=track_slot,
            kind=kind,
            title=title,
            severity=severity,
            dry_run=dry_run,
        )
        return EmitResult(event=event)

    def end_event(self, event: Event) -> None:
        """End one open event raised by this rule (slot-aware)."""
        self.engine._end_event(self._slots, self._outcome, event, self.now)

    def end_all(self) -> list[tuple[str, float]]:
        """End every open event of this rule (rule slot + track slots)."""
        ended: list[tuple[str, float]] = []
        if self._slots.open_event is not None:
            ev = self._slots.open_event
            self.end_event(ev)
            ended.append((ev.id, self.now))
        for st in self._slots.tracks.values():
            if st.open_event is not None:
                ev = st.open_event
                self.end_event(ev)
                ended.append((ev.id, self.now))
        return ended

    # ------------------------------------------------------------- metrics
    def metric(self, key: str, value: Any, *, accumulate: bool = False) -> None:
        """Forward one metric sample to the engine's sink (no-op without one).

        ``accumulate=True`` marks a counter increment (sink sums); ``False``
        marks a gauge. Rate limiting and flushing are the sink's concern.
        """
        sink = self.engine._metric_sink
        if sink is None:
            return
        sink(self.camera.id, self.rule.id, key, value, self.now, accumulate)

    # -------------------------------------------------------------- labels
    def label(self, track: Track, stage: str) -> list[str] | None:
        """Attached stage labels of ``track`` (None when unavailable).

        Defensive by contract: tracks may lack the ``labels`` attribute
        entirely (no stage pipeline) or the stage entry; both
        read as no labels. ``None`` distinguishes "no label data" from an
        empty list.
        """
        labels = getattr(track, "labels", None)
        if not isinstance(labels, dict):
            return None
        value = labels.get(stage)
        if not isinstance(value, (list, tuple)):
            return None
        return [str(v) for v in value]

    def stage_configured(self, stage: str) -> bool:
        """True when the camera's analysis config declares ``stage``.

        ``AnalysisConfig.stages`` carries the raw stage dicts (normalized into
        :class:`~nanovision.inference.stages.StageConfig` objects only inside
        the pipeline executor), so accept both representations.
        """
        analysis = getattr(self.camera, "analysis", None)
        stages = getattr(analysis, "stages", None) or []
        for entry in stages:
            name = entry.get("name") if isinstance(entry, dict) else getattr(entry, "name", None)
            if name == stage:
                return True
        return False

    # ------------------------------------------------------------ internal
    def zone_names(self, entries: list[tuple[Track, list[Zone]]]) -> list[str]:
        """Names of rule zones containing at least one contributing track."""
        from .families.common import zone_names_for

        return zone_names_for(self.rule, entries)

    def _confidence_for(self, track_ids: list[int]) -> float:
        """Max confidence of the contributing tracks (0.0 when none)."""
        by_id = {t.track_id: t for t in self.tracks}
        confs = [by_id[tid].confidence for tid in track_ids if tid in by_id]
        return max(confs) if confs else 0.0

    def _resolve_replace(self, replace_open: bool, subject_track_id: int | None) -> Event | None:
        """Resolve the boolean ``replace_open`` flag into the slot's event."""
        if not replace_open:
            return None
        if subject_track_id is not None:
            st = self._slots.tracks.get(subject_track_id)
            if st is not None:
                return st.open_event
            return None
        return self._slots.open_event


class RuleEngine:
    """Pure state-machine evaluator for all registered rule families."""

    def __init__(self, *, metric_sink: Any = None) -> None:
        register_builtin_families()
        self._state: dict[tuple[str, str], _RuleState] = {}
        self._cooldown: dict[tuple[str, str, str | None], float] = {}
        self._bindings: dict[tuple[str, str], _FamilyBinding] = {}
        # Guards the SHARED indexes above (_state/_cooldown/_bindings) against
        # concurrent rebinds and iteration. With NV_ANALYSIS_WORKERS > 1 several
        # analysis workers tick different cameras at once; per-camera evaluation
        # itself stays single-threaded (the dispatcher serializes one camera),
        # so evaluators mutating their own _RuleState entry need no lock — only
        # dict-level mutation (insert/reset/prune/iterate) does.
        self._index_lock = threading.RLock()
        self._metric_sink = metric_sink

    # ------------------------------------------------------------------ API

    def tick(
        self,
        camera: Camera,
        rules: list[Rule],
        tracks: list[Track],
        now_unix: float,
        camera_online: bool = True,
    ) -> EngineOutcome:
        """Evaluate ``rules`` against ``tracks`` for one camera at ``now_unix``.

        Returns the raised/ended/contributors/escalated transitions of this
        tick. A failing rule evaluation is logged and skipped; it never
        crashes the tick for the remaining rules.
        """
        outcome = EngineOutcome()
        dt = datetime.fromtimestamp(now_unix, tz=UTC)
        self._prune_cooldown(now_unix)
        for rule in rules:
            if rule.camera_id != camera.id:
                continue
            try:
                self._evaluate(camera, rule, tracks, now_unix, camera_online, dt, outcome)
            except Exception:  # noqa: BLE001 - one bad rule must not kill the tick
                log.exception("rule %s (%s) evaluation failed", rule.id, rule.name)
        return outcome

    def reset_camera(self, camera_id: str) -> None:
        """Forget all state and open events belonging to ``camera_id``.

        Swap-then-discard under the index lock: a worker evaluating this camera
        concurrently keeps mutating the orphaned dict (its writes are lost) but
        never crashes or resurrects entries into the new one.
        """
        with self._index_lock:
            self._drop_bindings(camera_id, rule_id=None, hook="on_camera_reset")
            self._state = {k: v for k, v in self._state.items() if k[0] != camera_id}
            self._cooldown = {k: v for k, v in self._cooldown.items() if k[0] != camera_id}

    def reset_rule(self, rule_id: str) -> None:
        """Forget state for ``rule_id`` on every camera (after a rule edit)."""
        with self._index_lock:
            self._drop_bindings(camera_id=None, rule_id=rule_id, hook="on_rule_reset")
            self._state = {k: v for k, v in self._state.items() if k[1] != rule_id}
            self._cooldown = {k: v for k, v in self._cooldown.items() if k[1] != rule_id}

    def state_summary(self) -> dict:
        """Debug introspection of the current in-memory engine state."""
        cameras: dict[str, dict[str, dict]] = {}
        open_total = 0
        with self._index_lock:
            state_items = list(self._state.items())
            cooldown_count = len(self._cooldown)
        for (cam_id, rule_id), st in state_items:
            open_ids = []
            if st.open_event is not None:
                open_ids.append(st.open_event.id)
            for ts in st.tracks.values():
                if ts.open_event is not None:
                    open_ids.append(ts.open_event.id)
            open_total += len(open_ids)
            cameras.setdefault(cam_id, {})[rule_id] = {
                "open_events": open_ids,
                "tracked_tracks": len(st.tracks),
                "condition_since": None,
                "offline_since": None,
            }
        return {
            "cameras": cameras,
            "open_events": open_total,
            "cooldown_anchors": cooldown_count,
        }

    # --------------------------------------------------------- evaluation

    def _evaluate(
        self,
        camera: Camera,
        rule: Rule,
        tracks: list[Track],
        now_unix: float,
        camera_online: bool,
        dt: datetime,
        outcome: EngineOutcome,
    ) -> None:
        """Gate, pre-filter and dispatch one rule for one tick."""
        if not rule.enabled or not rule.armed:
            return
        if not schedule_is_active(rule.schedule, dt):
            return
        spec = registry.get(rule.type)
        if spec is None:
            log.debug("unknown rule type %r ignored", rule.type)
            return
        with self._index_lock:
            state = self._state.setdefault((camera.id, rule.id), _RuleState())
        self._prune_state(state, now_unix)
        qtracks = self._filter_tracks(rule, tracks)
        ctx = FamilyContext(
            self, camera, rule, spec, state, qtracks, now_unix, dt, camera_online, outcome
        )
        binding = self._binding(camera.id, rule.id, rule, spec, ctx, now_unix)
        if binding is None or binding.evaluator is None:
            return
        binding.evaluator.evaluate(ctx)
        self._apply_escalation(rule, state, ctx, outcome)
        if ctx.blocked:
            for reason in ctx.blocked:
                outcome.runtime_blocked.append(
                    {
                        "camera_id": camera.id,
                        "rule_id": rule.id,
                        "type": rule.type,
                        "reason": reason,
                    }
                )

    def _binding(
        self,
        camera_id: str,
        rule_id: str,
        rule: Rule,
        spec: FamilySpec,
        ctx: FamilyContext,
        now: float,
    ) -> _FamilyBinding | None:
        """One evaluator instance per (camera, rule), built via the registry."""
        key = (camera_id, rule_id)
        with self._index_lock:
            binding = self._bindings.get(key)
            if binding is None:
                factory = spec.factory
                evaluator = factory(rule, ctx) if callable(factory) else None
                if evaluator is None:
                    return None
                binding = _FamilyBinding(spec=spec, evaluator=evaluator, created_at=now)
                self._bindings[key] = binding
        return binding

    def _drop_bindings(self, camera_id: str | None, rule_id: str | None, hook: str) -> None:
        """Drop matching evaluator bindings, calling their reset hook first."""
        for key in [
            k
            for k in self._bindings
            if (camera_id is None or k[0] == camera_id) and (rule_id is None or k[1] == rule_id)
        ]:
            binding = self._bindings.pop(key)
            reset = getattr(binding.evaluator, hook, None)
            if callable(reset):
                try:
                    reset()
                except Exception:  # noqa: BLE001 - hooks must not break resets
                    log.exception("family %s %s failed", binding.spec.type, hook)

    def _filter_tracks(self, rule: Rule, tracks: list[Track]) -> list[Track]:
        """Apply class/confidence/bbox-area filters for one rule.

        ``objects_match="all"`` means the trigger additionally requires every
        listed class to be present in the current tick (per-track filtering
        stays class-wise either way).
        """
        classes = set(rule.objects)
        min_area = rule.params.get("min_area")
        max_area = rule.params.get("max_area")
        out: list[Track] = []
        for t in tracks:
            if classes and t.label not in classes:
                continue
            if t.confidence < rule.confidence:
                continue
            try:
                if min_area is not None and bbox_area(t.bbox) < float(min_area):
                    continue
                if max_area is not None and bbox_area(t.bbox) > float(max_area):
                    continue
            except (TypeError, ValueError):
                pass
            out.append(t)
        if classes and rule.objects_match == "all":
            present = {t.label for t in out}
            if not all(c in present for c in rule.objects):
                return []
        return out

    # ------------------------------------------------------------ pruning
    def _prune_state(self, state: _RuleState, now: float) -> None:
        """Drop track slots silent > 30 min (open events are exempt)."""
        stale = [
            tid
            for tid, st in state.tracks.items()
            if st.open_event is None
            and st.last_seen is not None
            and now - st.last_seen > TRACK_STATE_TTL_SECONDS
        ]
        for tid in stale:
            state.tracks.pop(tid, None)

    def _prune_cooldown(self, now: float) -> None:
        """Drop cooldown anchors older than 24 hours (bounded memory).

        Snapshot iteration + insert lock: other workers may record cooldowns
        for their cameras while this one prunes (dict-size race).
        """
        with self._index_lock:
            cutoff = now - COOLDOWN_TTL_SECONDS
            stale = [key for key, ts in list(self._cooldown.items()) if ts < cutoff]
        for key in stale:
            self._cooldown.pop(key, None)

    # ------------------------------------------------- emit plumbing (shared)
    def _find_open_event(self, state: _RuleState) -> Event | None:
        """Earliest still-open event of this rule (rule slot first, then tracks)."""
        if state.open_event is not None:
            return state.open_event
        best: Event | None = None
        best_key: tuple[float, str] | None = None
        for st in state.tracks.values():
            ev = st.open_event
            if ev is None:
                continue
            key = (ev.started_at, ev.id)
            if best_key is None or key < best_key:
                best, best_key = ev, key
        return best

    def _cooldown_ok(self, rule: Rule, camera_id: str, subject_tid: int | None, now: float) -> bool:
        """True when raising is allowed under the rule's cooldown scope."""
        key_subject = (
            str(subject_tid)
            if rule.cooldown_scope == "subject" and subject_tid is not None
            else None
        )
        last = self._cooldown.get((camera_id, rule.id, key_subject))
        return last is None or now > last + rule.cooldown_seconds

    def _record_cooldown(
        self, rule: Rule, camera_id: str, subject_tid: int | None, now: float
    ) -> None:
        """Anchor the cooldown timer after a successful raise."""
        key_subject = (
            str(subject_tid)
            if rule.cooldown_scope == "subject" and subject_tid is not None
            else None
        )
        with self._index_lock:
            self._cooldown[(camera_id, rule.id, key_subject)] = now

    def _slot_for(self, state: _RuleState, event: Event, subject_tid: int | None) -> Any:
        """Resolve which slot currently holds ``event`` (rule or track slot)."""
        if subject_tid is not None:
            st = state.tracks.get(subject_tid)
            if st is not None and st.open_event is event:
                return st
        if state.open_event is event:
            return state
        for st in state.tracks.values():
            if st.open_event is event:
                return st
        return None

    def _end_event(
        self,
        state: _RuleState,
        outcome: EngineOutcome,
        event: Event,
        now: float,
        subject_tid: int | None = None,
    ) -> None:
        """End one open event: outcome tuple, slot clear, merge anchor drop."""
        outcome.ended.append((event.id, now))
        slot = self._slot_for(state, event, subject_tid)
        if slot is not None:
            slot.open_event = None
        state.contributed_at.pop(event.id, None)

    def _emit(
        self,
        rule: Rule,
        camera: Camera,
        now: float,
        outcome: EngineOutcome,
        state: _RuleState,
        *,
        zone_names: list[str],
        description: str = "",
        confidence: float,
        track_ids: list[int],
        payload: dict[str, Any],
        started_at: float,
        subject_tid: int | None = None,
        transient: bool = False,
        allow_when_open: bool = True,
        replace_open: Event | None = None,
        track_slot: bool = False,
        kind: str = "rule",
        title: str | None = None,
        severity: str | None = None,
        dry_run: bool = False,
    ) -> Event | None:
        """Shared merge-or-raise path. Returns the raised Event or None.

        Order of gates: merge window (contributors instead of raising; the
        window is anchored on the LAST accepted contributor time), then an
        already-open event of the same rule (blocked unless the caller
        explicitly allows concurrent per-track events or replaces its own),
        then cooldown. Suppression only ever affects raising; ending open
        events is never suppressed.

        ``subject_tid`` keys the cooldown when ``cooldown_scope="subject"``;
        ``track_slot`` stores the open event on that track instead of the
        per-rule slot (used by dwell/loitering and the per-track new
        families).
        """
        open_ev = self._find_open_event(state)
        if open_ev is not None:
            if rule.merge_window_seconds > 0:
                anchor = state.contributed_at.get(open_ev.id, open_ev.started_at)
                if now - anchor <= rule.merge_window_seconds:
                    known = set(open_ev.track_ids)
                    new_ids = [tid for tid in track_ids if tid not in known]
                    if new_ids:
                        open_ev.track_ids.extend(new_ids)
                        state.contributed_at[open_ev.id] = now
                        outcome.contributors.append({"event_id": open_ev.id, "track_ids": new_ids})
                    return None
            if not allow_when_open and replace_open is None:
                return None
        if not self._cooldown_ok(rule, camera.id, subject_tid, now):
            return None
        if replace_open is not None:
            self._end_event(state, outcome, replace_open, now, subject_tid)
        event = self._make_event(
            rule,
            camera,
            kind=kind,
            title=title,
            description=description,
            zone_names=zone_names,
            confidence=confidence,
            track_ids=track_ids,
            payload=payload,
            started_at=started_at,
            severity=severity,
            dry_run=dry_run,
        )
        outcome.raised.append(event)
        self._record_cooldown(rule, camera.id, subject_tid, now)
        if transient:
            outcome.ended.append((event.id, now))
        elif track_slot and subject_tid is not None:
            st = state.track_state(subject_tid)
            st.open_event = event
            st.last_seen = now
        else:
            state.open_event = event
        return event

    def _make_event(
        self,
        rule: Rule,
        camera: Camera,
        *,
        zone_names: list[str],
        description: str = "",
        confidence: float,
        track_ids: list[int],
        payload: dict[str, Any],
        started_at: float,
        kind: str = "rule",
        title: str | None = None,
        severity: str | None = None,
        dry_run: bool = False,
    ) -> Event:
        """Construct a complete open Event for a rule trigger."""
        return Event(
            id=new_id(),
            kind=kind,
            type=rule.type,
            severity=severity if severity is not None else rule.severity,
            state="open",
            title=title if title is not None else f"{rule.name} on {camera.name}",
            description=description,
            camera_id=camera.id,
            camera_name=camera.name,
            rule_id=rule.id,
            rule_name=rule.name,
            zone_names=list(zone_names),
            confidence=float(confidence),
            track_ids=list(track_ids),
            payload=payload,
            started_at=float(started_at),
            dry_run=dry_run,
        )

    # -------------------------------------------------------- escalation
    def _apply_escalation(
        self, rule: Rule, state: _RuleState, ctx: FamilyContext, outcome: EngineOutcome
    ) -> None:
        """Upgrade open events per the rule's escalation ladder.

        Only applies while the evaluator confirmed the condition for this
        tick (``ctx.condition_holds`` for the rule slot, ``ctx.track_conditions``
        for per-track slots). Ladder entries are applied in ascending
        ``after_seconds`` order; the first entry that is due AND outranks the
        current severity wins (never a downgrade).
        """
        ladder = sorted(
            rule.escalation, key=lambda e: (e.after_seconds, -SEVERITY_ORDER.get(e.severity, 0))
        )
        if not ladder:
            return
        now = ctx.now
        if ctx.condition_holds and state.open_event is not None:
            self._escalate_event(rule, state, None, state.open_event, now, ladder, outcome)
        for st in state.tracks.values():
            if st.open_event is None or st.track_id not in ctx.track_conditions:
                continue
            self._escalate_event(rule, state, st, st.open_event, now, ladder, outcome)

    def _escalate_event(
        self,
        rule: Rule,
        state: _RuleState,
        slot: _TrackState | None,
        event: Event,
        now: float,
        ladder: list,
        outcome: EngineOutcome,
    ) -> None:
        """Apply the first due + outranking ladder entry to ``event``."""
        current = SEVERITY_ORDER.get(event.severity, 0)
        for entry in ladder:
            if now - event.started_at < entry.after_seconds:
                continue  # not due yet (ladder is time-ordered)
            if SEVERITY_ORDER.get(entry.severity, 0) <= current:
                continue  # never downgrade; try later (higher) entries
            event.severity = entry.severity
            event.payload["escalated_to"] = entry.severity
            outcome.escalated.append(
                {
                    "event_id": event.id,
                    "severity": entry.severity,
                    "camera_id": event.camera_id,
                    "rule_id": rule.id,
                    "ts": now,
                }
            )
            return
