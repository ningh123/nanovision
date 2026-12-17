"""Engine behaviors: escalation ladder, metric sink, state pruning,
line direction precedence and runtime blocking.
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from nanovision.models import Camera, Point, Rule, Track, Zone
from nanovision.rules import engine as engine_module
from nanovision.rules.engine import RuleEngine

# ---------------------------------------------------------------- helpers

CAM = Camera(name="Cam A", source_kind="synthetic", source_url="street")

INSIDE = (0.4, 0.4, 0.6, 0.6)  # bottom-center inside the default rect
OUTSIDE = (0.4, 0.9, 0.6, 1.0)


def make_track(tid=1, bbox=INSIDE, label="person", conf=0.9, velocity=(0.0, 0.0)) -> Track:
    return Track(track_id=tid, label=label, confidence=conf, bbox=bbox, velocity=velocity)


def rect_zone(name="yard", a=(0.2, 0.2), b=(0.8, 0.8)) -> Zone:
    return Zone(name=name, kind="rectangle", points=[Point(x=a[0], y=a[1]), Point(x=b[0], y=b[1])])


def line_zone(name="fence", a=(0.2, 0.5), b=(0.8, 0.5), width=0.02, direction="both") -> Zone:
    return Zone(
        name=name,
        kind="line",
        points=[Point(x=a[0], y=a[1]), Point(x=b[0], y=b[1])],
        width=width,
        direction=direction,
    )


def make_rule(type_, zones=None, **kw) -> Rule:
    kw.setdefault("name", f"{type_} rule")
    kw.setdefault("cooldown_seconds", 0.0)
    return Rule(type=type_, camera_id=CAM.id, zones=zones or [], **kw)


ABOVE = (0.45, 0.30, 0.55, 0.40)  # center north of the default line
BELOW = (0.45, 0.60, 0.55, 0.70)  # center south of the default line


class RecordingSink:
    """Metric sink double recording the engine contract."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, camera_id, rule_id, key, value, ts, accumulate) -> None:
        self.calls.append((camera_id, rule_id, key, value, ts, accumulate))


# ---------------------------------------------------------------- escalation


class TestEscalation:
    def test_ladder_fire_at_each_rung(self):
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            min_duration_seconds=0.0,
            severity="medium",
            escalation=[
                {"after_seconds": 5, "severity": "high"},
                {"after_seconds": 10, "severity": "critical"},
            ],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        assert outcome.escalated == []
        assert len(outcome.raised) == 1
        ev = outcome.raised[0]

        outcome = engine.tick(CAM, [rule], [make_track()], 3.0)
        assert outcome.escalated == []  # not due yet

        outcome = engine.tick(CAM, [rule], [make_track()], 5.0)
        assert len(outcome.escalated) == 1
        entry = outcome.escalated[0]
        assert entry["event_id"] == ev.id
        assert entry["severity"] == "high"
        assert entry["camera_id"] == CAM.id and entry["rule_id"] == rule.id
        assert entry["ts"] == 5.0
        # engine keeps its cached view consistent (no downgrade later)
        assert ev.severity == "high"
        assert ev.payload["escalated_to"] == "high"

        outcome = engine.tick(CAM, [rule], [make_track()], 7.0)
        assert outcome.escalated == []  # high already applied, critical not due

        outcome = engine.tick(CAM, [rule], [make_track()], 10.0)
        assert [e["severity"] for e in outcome.escalated] == ["critical"]
        assert ev.severity == "critical"
        assert ev.payload["escalated_to"] == "critical"

    def test_never_downgrades(self):
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            min_duration_seconds=0.0,
            severity="high",
            escalation=[{"after_seconds": 1, "severity": "medium"}],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        ev = outcome.raised[0]
        outcome = engine.tick(CAM, [rule], [make_track()], 5.0)
        assert outcome.escalated == []
        assert ev.severity == "high"

    def test_skipped_lower_rung_then_higher_applies(self):
        # Ladder [medium@1, critical@2] on a high event: medium never applies,
        # critical applies when due.
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            min_duration_seconds=0.0,
            severity="high",
            escalation=[
                {"after_seconds": 1, "severity": "medium"},
                {"after_seconds": 2, "severity": "critical"},
            ],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        ev = outcome.raised[0]
        outcome = engine.tick(CAM, [rule], [make_track()], 3.0)
        assert [e["severity"] for e in outcome.escalated] == ["critical"]
        assert ev.severity == "critical"

    def test_condition_must_hold(self):
        # Escalation only fires while the qualifying condition still holds:
        # the track left the zone (clear window pending) -> no upgrades.
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            min_duration_seconds=0.0,
            params={"clear_after_seconds": 60.0},
            escalation=[{"after_seconds": 5, "severity": "critical"}],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        ev = outcome.raised[0]
        outcome = engine.tick(CAM, [rule], [make_track(1, OUTSIDE)], 6.0)
        assert outcome.escalated == []
        assert ev.severity == rule.severity
        # condition back: escalation applies
        outcome = engine.tick(CAM, [rule], [make_track()], 7.0)
        assert [e["severity"] for e in outcome.escalated] == ["critical"]

    def test_per_track_escalation_gated_by_that_track(self):
        rule = make_rule(
            "dwell",
            [rect_zone()],
            min_duration_seconds=0.0,
            cooldown_scope="subject",
            params={"trigger_once_per_track": True, "clear_after_seconds": 60.0},
            escalation=[{"after_seconds": 3, "severity": "high"}],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track(1), make_track(2)], 0.0)
        assert len(outcome.raised) == 2
        # Track 2 leaves; track 1 stays -> only track 1's event escalates.
        outcome = engine.tick(CAM, [rule], [make_track(1), make_track(2, OUTSIDE)], 4.0)
        escalated_ids = {e["event_id"] for e in outcome.escalated}
        assert len(escalated_ids) == 1
        target = next(ev for ev in engine_outcomes_raised(engine) if ev.id in escalated_ids)
        assert target.track_ids == [1]

    def test_camera_offline_escalates_while_outage_continues(self):
        rule = make_rule(
            "camera_offline",
            [],
            params={"offline_seconds": 1.0},
            escalation=[{"after_seconds": 5, "severity": "critical"}],
        )
        engine = RuleEngine()
        raised = []
        for t in (0.0, 1.0, 2.0):
            o = engine.tick(CAM, [rule], [], t, camera_online=False)
            raised.extend(o.raised)
        assert len(raised) == 1
        o = engine.tick(CAM, [rule], [], 6.0, camera_online=False)
        assert [e["severity"] for e in o.escalated] == ["critical"]
        # recovery stops escalation (condition gone)
        o = engine.tick(CAM, [rule], [], 7.0, camera_online=True)
        assert o.escalated == []


def engine_outcomes_raised(engine: RuleEngine):
    """All Event objects the engine still caches in open slots (tests only)."""
    out = []
    for state in engine._state.values():
        if state.open_event is not None:
            out.append(state.open_event)
        for st in state.tracks.values():
            if st.open_event is not None:
                out.append(st.open_event)
    return out


# ---------------------------------------------------------------- metric sink


class TestMetricSink:
    def _zone_count_rule(self, **params) -> Rule:
        params.setdefault("per_class", True)
        params.setdefault("interval_seconds", 1.0)
        return make_rule("zone_count", [rect_zone()], severity="info", params=params)

    def test_no_sink_is_a_noop(self):
        rule = self._zone_count_rule()
        engine = RuleEngine()  # no sink configured
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        assert outcome.raised == []  # metric-only family: never events
        assert outcome.contributors == []

    def test_sink_receives_gauges_with_contract_signature(self):
        sink = RecordingSink()
        rule = self._zone_count_rule()
        engine = RuleEngine(metric_sink=sink)
        engine.tick(CAM, [rule], [make_track(1), make_track(2)], 0.0)
        assert sink.calls, "first tick emits immediately"
        for call in sink.calls:
            camera_id, rule_id, key, value, ts, accumulate = call
            assert camera_id == CAM.id and rule_id == rule.id
            assert ts == 0.0
            assert accumulate is False  # gauge
        keys = {c[2] for c in sink.calls}
        assert "zone.count" in keys
        assert "zone.count.person" in keys
        assert "zone.dwell_max" in keys
        zone_count = next(c[3] for c in sink.calls if c[2] == "zone.count")
        assert zone_count == 2.0

    def test_interval_gating(self):
        sink = RecordingSink()
        rule = self._zone_count_rule(interval_seconds=10.0)
        engine = RuleEngine(metric_sink=sink)
        engine.tick(CAM, [rule], [make_track()], 0.0)
        assert len(sink.calls) == 3  # zone.count + per-class + dwell_max
        engine.tick(CAM, [rule], [make_track()], 5.0)  # within interval: nothing
        assert len(sink.calls) == 3
        engine.tick(CAM, [rule], [make_track()], 10.0)  # due again
        assert len(sink.calls) == 6

    def test_counting_counters_accumulate(self):
        sink = RecordingSink()
        rule = make_rule(
            "counting", [line_zone()], severity="info", params={"interval_seconds": 1.0}
        )
        engine = RuleEngine(metric_sink=sink)
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0)
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0)  # a_to_b crossing
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 3.0)  # interval emit
        counter_calls = [c for c in sink.calls if c[5] is True]
        assert [(c[2], c[3]) for c in counter_calls] == [
            ("counting.count_in", 1.0),
            ("counting.count_net", 1.0),
        ]
        rate = [c for c in sink.calls if c[2] == "counting.rate_per_min"][-1]
        assert rate[3] == 1.0 and rate[5] is False

    def test_rate_is_not_the_sinks_concern(self):
        # The engine forwards raw samples every interval; windowing and
        # aggregation are the sink's/downstream's concern.
        sink = RecordingSink()
        rule = make_rule(
            "counting", [line_zone()], severity="info", params={"interval_seconds": 1.0}
        )
        engine = RuleEngine(metric_sink=sink)
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0)
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0)  # in
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 3.0)  # out
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 4.0)  # in
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 5.0)
        rate_calls = [c for c in sink.calls if c[2] == "counting.rate_per_min"]
        # The 4th crossing (a_to_b again) is suppressed by the per-direction
        # latch (identical to line_crossing: reset only after 5 s out of band),
        # so the rate plateaus at 2 crossings/minute.
        assert [c[3] for c in rate_calls] == [0.0, 1.0, 2.0, 2.0, 2.0]
        assert all(c[5] is False for c in rate_calls)  # gauge


# ---------------------------------------------------------------- pruning


class TestPruning:
    def _dwell_rule(self, clear_after: float) -> Rule:
        return make_rule(
            "dwell",
            [rect_zone()],
            min_duration_seconds=0.0,
            cooldown_seconds=0.0,
            params={"trigger_once_per_track": False, "clear_after_seconds": clear_after},
        )

    def test_stale_track_slots_pruned_live_kept(self):
        rule = self._dwell_rule(clear_after=0.5)
        rule.cooldown_scope = "subject"  # per-track raises in the same tick
        engine = RuleEngine()
        tracks = [make_track(i) for i in range(3000)]
        outcome = engine.tick(CAM, [rule], tracks, 0.0)
        assert len(outcome.raised) == 3000  # every track raises its own event
        engine.tick(CAM, [rule], [], 1.0)  # absent; clear timer starts
        engine.tick(CAM, [rule], [], 2.0)  # 1s > 0.5: all events end
        assert engine.state_summary()["open_events"] == 0
        # advance past the 30 min TTL: slots pruned, live track kept
        live = make_track(99999)
        engine.tick(CAM, [rule], [live], 2000.0)
        engine.tick(CAM, [rule], [live], 2001.0)
        summary = engine.state_summary()
        assert summary["cameras"][CAM.id][rule.id]["tracked_tracks"] == 1
        # 3000 subject-scoped cooldown anchors from the raise burst remain
        # (all recent); the 24h prune is covered by the dedicated test below.
        assert summary["cooldown_anchors"] == 3001

    def test_open_event_slots_are_exempt_from_pruning(self):
        rule = self._dwell_rule(clear_after=86400.0)  # clear window >> TTL
        rule.cooldown_scope = "subject"
        engine = RuleEngine()
        engine.tick(CAM, [rule], [make_track(1), make_track(2)], 0.0)
        engine.tick(CAM, [rule], [], 1.0)  # absent, events stay open
        engine.tick(CAM, [rule], [make_track(3)], 2000.0)  # past TTL
        engine.tick(CAM, [rule], [make_track(3)], 2001.0)
        summary = engine.state_summary()
        assert summary["cameras"][CAM.id][rule.id]["tracked_tracks"] == 3
        assert summary["open_events"] == 3  # 2 exempt + track 3's live event

    def test_cooldown_anchors_pruned_after_24h(self):
        rule = make_rule(
            "intrusion", [rect_zone()], min_duration_seconds=0.0, cooldown_seconds=30.0
        )
        engine = RuleEngine()
        engine.tick(CAM, [rule], [make_track()], 0.0)
        assert engine.state_summary()["cooldown_anchors"] == 1
        # Forge an ancient anchor (25h old) and a fresh one for foreign keys.
        engine._cooldown[("cam-ancient", "rule-ancient", None)] = 0.0
        engine._cooldown[("cam-fresh", "rule-fresh", None)] = 100000.0
        engine.tick(CAM, [rule], [make_track()], 90000.0)  # cutoff = 90000-86400 = 3600
        anchors = engine._cooldown
        # The ancient anchors (0 < 3600) are pruned; the fresh one survives.
        # This camera's own anchor (0.0 from t=0) is pruned too and the raise
        # attempt stays suppressed by the still-open event (never cleared
        # because no ticks ran while the zone was empty).
        assert ("cam-ancient", "rule-ancient", None) not in anchors
        assert ("cam-fresh", "rule-fresh", None) in anchors
        assert len(anchors) == 1

    def test_bindings_reset_hooks_called(self):
        rule = make_rule("dwell", [rect_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        engine.tick(CAM, [rule], [make_track()], 0.0)
        calls = []
        binding = engine._bindings[(CAM.id, rule.id)]
        binding.evaluator.on_camera_reset = lambda: calls.append("cam")
        binding.evaluator.on_rule_reset = lambda: calls.append("rule")
        engine.reset_camera(CAM.id)
        assert calls == ["cam"]
        engine.tick(CAM, [rule], [make_track()], 0.0)
        binding = engine._bindings[(CAM.id, rule.id)]
        binding.evaluator.on_rule_reset = lambda: calls.append("rule2")
        engine.reset_rule(rule.id)
        assert calls == ["cam", "rule2"]


# ---------------------------------------------------------------- direction


class TestDirectionPrecedence:
    def test_params_direction_wins_over_zone(self):
        rule = make_rule(
            "line_crossing", [line_zone(direction="b_to_a")], params={"direction": "a_to_b"}
        )
        engine = RuleEngine()
        outcomes = [
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0),
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0),  # a_to_b: allowed
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 3.0),
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 4.0),  # b_to_a: gated out
        ]
        assert len([e for o in outcomes for e in o.raised]) == 1

    def test_params_both_disables_zone_gate(self):
        rule = make_rule(
            "line_crossing", [line_zone(direction="a_to_b")], params={"direction": "both"}
        )
        engine = RuleEngine()
        outcomes = [
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0),
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0),  # a_to_b
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 3.0),
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 4.0),  # b_to_a (both)
        ]
        assert len([e for o in outcomes for e in o.raised]) == 2

    def test_zone_direction_used_without_params(self):
        rule = make_rule("line_crossing", [line_zone(direction="a_to_b")])
        engine = RuleEngine()
        outcomes = [
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0),
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0),  # allowed
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 3.0),
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 4.0),  # gated
        ]
        assert len([e for o in outcomes for e in o.raised]) == 1

    def test_invalid_params_direction_falls_back_to_zone(self):
        rule = make_rule(
            "line_crossing", [line_zone(direction="a_to_b")], params={"direction": "up"}
        )
        engine = RuleEngine()
        outcomes = [
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0),
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0),  # allowed via zone
            engine.tick(CAM, [rule], [make_track(1, BELOW)], 3.0),
            engine.tick(CAM, [rule], [make_track(1, ABOVE)], 4.0),  # gated via zone
        ]
        assert len([e for o in outcomes for e in o.raised]) == 1


# ---------------------------------------------------------------- blocking


class TestRuntimeBlocked:
    def _staged_camera(self, stages):
        analysis = SimpleNamespace(stages=[SimpleNamespace(name=s) for s in stages])
        return SimpleNamespace(id=CAM.id, name=CAM.name, analysis=analysis)

    def _label_rule(self, **params) -> Rule:
        params.setdefault("mode", "require")
        params.setdefault("require_labels", ["helmet"])
        params.setdefault("label_stage", "ppe")
        params.setdefault("clear_after_seconds", 0.0)
        return make_rule("label_rule", [rect_zone()], min_duration_seconds=0.0, params=params)

    def test_missing_stage_reports_block_and_never_triggers(self):
        rule = self._label_rule()
        engine = RuleEngine()
        for t in (0.0, 1.0, 2.0):
            outcome = engine.tick(CAM, [rule], [make_track()], t)  # CAM has no stages
            assert outcome.raised == []
            assert outcome.runtime_blocked == [
                {
                    "camera_id": CAM.id,
                    "rule_id": rule.id,
                    "type": "label_rule",
                    "reason": "stage_missing",
                }
            ]

    def test_blocked_entry_deduplicated_per_tick(self):
        rule = self._label_rule()
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track(1), make_track(2)], 0.0)
        assert len(outcome.runtime_blocked) == 1

    def test_configured_stage_triggers_normally(self):
        camera = self._staged_camera(["ppe"])
        rule = self._label_rule()
        engine = RuleEngine()
        outcome = engine.tick(camera, [rule], [make_track()], 0.0)
        assert outcome.runtime_blocked == []
        assert len(outcome.raised) == 1
        ev = outcome.raised[0]
        assert ev.payload["mode"] == "require"
        assert ev.payload["label_stage"] == "ppe"
        assert ev.payload["labels"] == ["helmet"]
        # open event is not re-raised on later ticks
        outcome = engine.tick(camera, [rule], [make_track()], 1.0)
        assert outcome.raised == []

    def test_other_stage_still_blocked(self):
        camera = self._staged_camera(["smoke"])  # ppe not configured
        rule = self._label_rule()
        engine = RuleEngine()
        outcome = engine.tick(camera, [rule], [make_track()], 0.0)
        assert outcome.runtime_blocked[0]["reason"] == "stage_missing"

    def test_stage_configured_accepts_raw_dict_config(self):
        # AnalysisConfig.stages persists the RAW stage dicts (the pipeline
        # normalizes them into StageConfig objects only in its executor); the
        # engine must recognize the dict form or live label_rule demos stay
        # blocked forever (regression: getattr(dict, "name") is always None).
        camera = self._staged_camera([])
        camera.analysis.stages = [
            {"name": "ppe", "model": "mock", "input": "crop:person", "classes": ["helmet"]}
        ]
        rule = self._label_rule()
        engine = RuleEngine()
        outcome = engine.tick(camera, [rule], [make_track()], 0.0)
        assert outcome.runtime_blocked == []
        assert len(outcome.raised) == 1


# ---------------------------------------------------------------- guards


class TestEngineGuards:
    def test_unknown_rule_type_ignored(self):
        rule = make_rule("ghost_buster", [rect_zone()])
        engine = RuleEngine()
        assert engine.tick(CAM, [rule], [make_track()], 0.0).raised == []

    def test_metric_only_family_cannot_emit(self):
        from nanovision.rules.engine import FamilyContext  # local import for guard test

        rule = make_rule("zone_count", [], severity="info", params={})
        engine = RuleEngine()
        engine.tick(CAM, [rule], [], 0.0)
        binding = engine._bindings[(CAM.id, rule.id)]
        state = engine._state[(CAM.id, rule.id)]
        outcome = engine_module.EngineOutcome()
        ctx = FamilyContext(
            engine,
            CAM,
            rule,
            binding.spec,
            state,
            [],
            0.0,
            datetime.fromtimestamp(0.0, tz=UTC),
            True,
            outcome,
        )
        with pytest.raises(RuntimeError, match="metric-only"):
            ctx.emit(None, "", track_ids=[])

    def test_constructor_stays_compatible(self):
        # pipeline.py constructs RuleEngine() with no args; keep that working.
        assert RuleEngine()._metric_sink is None
        assert RuleEngine(metric_sink=None)._metric_sink is None
