"""Negative/edge coverage for the additional rule families and engine interplay.

Pins boundaries the main suites leave open: counting latch reset exactly at
the 5 s boundary and in-band double-cross latching, object_removed mid-baseline
arrival, presence/no_parking exact-boundary timers, multiple vehicles in one
zone, zone_count per-class keys going silent when a class disappears,
escalation during an active cooldown, escalation of a merge-window-augmented
event, and a midnight-crossing schedule around escalation timing.
"""

from __future__ import annotations

from nanovision.models import Camera, Point, Rule, Schedule, TimeWindow, Track, Zone
from nanovision.rules.engine import RuleEngine
from nanovision.rules.registry import register_builtin_families

register_builtin_families()

CAM = Camera(name="Cam A", source_kind="synthetic", source_url="street")
INSIDE = (0.4, 0.4, 0.6, 0.6)  # bottom-center inside the default rect
OUTSIDE = (0.4, 0.9, 0.6, 1.0)
ABOVE = (0.45, 0.30, 0.55, 0.40)  # bbox center north of the line (y=0.5)
BELOW = (0.45, 0.60, 0.55, 0.70)  # bbox center south of the line


def make_track(tid=1, bbox=INSIDE, label="person", conf=0.9) -> Track:
    return Track(track_id=tid, label=label, confidence=conf, bbox=bbox, velocity=(0.0, 0.0))


def rect_zone(name="yard", a=(0.2, 0.2), b=(0.8, 0.8)) -> Zone:
    return Zone(name=name, kind="rectangle", points=[Point(x=a[0], y=a[1]), Point(x=b[0], y=b[1])])


def line_zone(name="fence", width=0.02) -> Zone:
    return Zone(
        name=name,
        kind="line",
        points=[Point(x=0.2, y=0.5), Point(x=0.8, y=0.5)],
        width=width,
        direction="both",
    )


def make_rule(type_, zones=None, **kw) -> Rule:
    kw.setdefault("name", f"{type_} rule")
    kw.setdefault("cooldown_seconds", 0.0)
    return Rule(type=type_, camera_id=CAM.id, zones=zones or [], **kw)


def run(engine, rule, frames):
    return [engine.tick(CAM, [rule], tracks, t) for t, tracks in frames]


def raised(outcomes):
    return [e for o in outcomes for e in o.raised]


def ended(outcomes):
    return [pair for o in outcomes for pair in o.ended]


class RecordingSink:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, camera_id, rule_id, key, value, ts, accumulate) -> None:
        self.calls.append((camera_id, rule_id, key, value, ts, accumulate))

    def values(self, key):
        return [c[3] for c in self.calls if c[2] == key]


# ---------------------------------------------------------------- counting


class TestCountingLatchBoundaries:
    def _rule(self, **params) -> Rule:
        params.setdefault("interval_seconds", 1.0)
        return make_rule("counting", [line_zone()], severity="info", params=params)

    def test_latch_reset_exactly_at_5s_boundary(self):
        """A same-direction re-cross only fires when the track has been out of
        the band for >= 5.0 s: the crossing that lands exactly on the 5 s
        boundary is still gated by the old latch, and the reset enables the
        NEXT crossing one tick later."""
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule()
        frames = [
            (0.0, [make_track(1, ABOVE)]),  # out of band -> out_since = 0
            (1.0, [make_track(1, BELOW)]),  # a_to_b fires (count_in = 1)
            (2.0, [make_track(1, BELOW)]),  # still out; 2 s < 5 s
            (5.0, [make_track(1, ABOVE)]),  # b_to_a fires; out 5 s -> latch RESET
            (6.0, [make_track(1, BELOW)]),  # a_to_b fires again (count_in = 2)
        ]
        run(engine, rule, frames)
        assert sink.values("counting.count_in") == [1.0, 1.0]
        assert sink.values("counting.count_out") == [1.0]

    def test_in_band_double_cross_latches_each_direction(self):
        """With a wide band, a_to_b then b_to_a both fire without ever leaving
        the band (per-direction latches are independent); the third crossing
        repeats a_to_b and is suppressed until a 5 s band exit."""
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule()
        rule.zones = [line_zone(width=0.1)]  # Zone caps width at 0.1
        # Bbox centers 0.07 from the line -> inside the band the whole time.
        above_in_band = (0.45, 0.38, 0.55, 0.48)  # center y=0.43
        below_in_band = (0.45, 0.52, 0.55, 0.62)  # center y=0.57
        frames = [
            (0.0, [make_track(1, above_in_band)]),  # in band, no prior point
            (1.0, [make_track(1, below_in_band)]),  # a_to_b fires
            (2.0, [make_track(1, above_in_band)]),  # b_to_a fires (other direction)
            (3.0, [make_track(1, below_in_band)]),  # a_to_b latched -> suppressed
        ]
        run(engine, rule, frames)
        assert sink.values("counting.count_in") == [1.0]  # second in never counts
        assert sink.values("counting.count_out") == [1.0]


# ------------------------------------------------------------ object_removed


class TestObjectRemovedMidBaseline:
    def test_track_arriving_mid_baseline_is_baselined(self):
        """An object that first appears partway through the baseline window is
        still a valid candidate once the window closes."""
        rule = make_rule(
            "object_removed",
            [rect_zone()],
            params={"baseline_seconds": 10.0, "min_duration_seconds": 2.0, "rearm_seconds": 300.0},
        )
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, []),  # binding born; baseline starts empty
                (5.0, [make_track(1)]),  # mid-baseline arrival -> candidate
                (6.0, []),  # disappears (last_present = 5.0)
                (7.5, []),  # baseline not over yet -> no raise
                (10.0, []),  # baseline over -> monitored; absent 5 s >= 2 s
            ],
        )
        events = raised(outcomes)
        assert len(events) == 1
        assert events[0].track_ids == [1]
        assert events[0].started_at == 5.0
        assert events[0].payload["absent_seconds"] == 5.0


# ------------------------------------------------------------------ presence


class TestPresenceBoundary:
    def test_clear_after_exact_boundary_ends_event(self):
        """The zone must be empty for >= clear_after: ending at exactly the
        boundary is inclusive."""
        rule = make_rule("presence", [rect_zone()], params={"clear_after_seconds": 2.0})
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1)]),  # raise
                (1.0, []),  # zone empties; clear_since = 1.0
                (2.9, []),  # 1.9 s < 2 s -> still open
                (3.0, []),  # exactly 2.0 s -> end NOW
            ],
        )
        assert len(raised(outcomes)) == 1
        assert ended(outcomes) == [(raised(outcomes)[0].id, 3.0)]


# ---------------------------------------------------------------- no_parking


class TestNoParkingEdges:
    def test_dwell_exact_boundary_raises(self):
        """Dwell is inclusive: exactly ``dwell_seconds`` of presence raises."""
        rule = make_rule(
            "no_parking",
            [rect_zone()],
            params={"dwell_seconds": 3.0, "clear_after_seconds": 10.0},
        )
        engine = RuleEngine()
        frames = [
            (0.0, [make_track(1, label="car")]),
            (2.9, [make_track(1, label="car")]),  # 2.9 < 3 -> silent
            (3.0, [make_track(1, label="car")]),  # exactly 3 -> raise
        ]
        outcomes = run(engine, rule, frames)
        events = raised(outcomes)
        assert len(events) == 1
        assert events[0].payload["dwell"] == 3.0

    def test_person_ignored_when_objects_param_set(self):
        """With ``objects=["car"]`` a person in the same zone neither triggers
        nor consumes the raise slot: the car still alarms."""
        rule = make_rule(
            "no_parking",
            [rect_zone()],
            params={"objects": ["car"], "dwell_seconds": 2.0, "clear_after_seconds": 10.0},
        )
        engine = RuleEngine()
        frames = [
            (0.0, [make_track(1, label="person"), make_track(2, label="car")]),
            (1.0, [make_track(1, label="person"), make_track(2, label="car")]),
            (2.0, [make_track(1, label="person"), make_track(2, label="car")]),
        ]
        outcomes = run(engine, rule, frames)
        events = raised(outcomes)
        assert len(events) == 1
        assert events[0].track_ids == [2]

    def test_second_vehicle_same_zone_gets_its_own_alarm(self):
        """Two cars parked together must each get a per-track alarm.

        Regression (R1-A audit): a cooldown-suppressed emit returned a truthy
        EmitResult while the evaluator checked `raised is not None`, latching
        the second vehicle into `_raised` WITHOUT an event — it could then
        never raise its own alarm. Cooldown is set to 0 to isolate the latch
        from the (documented) rule-scope cooldown delay.
        """
        rule = make_rule(
            "no_parking",
            [rect_zone()],
            cooldown_seconds=0.0,
            params={"dwell_seconds": 3.0, "clear_after_seconds": 10.0},
        )
        engine = RuleEngine()
        frames = [
            (0.0, [make_track(1, label="car"), make_track(2, label="car")]),
            (3.0, [make_track(1, label="car"), make_track(2, label="car")]),
            (4.0, [make_track(1, label="car"), make_track(2, label="car")]),
            (5.0, [make_track(1, label="car"), make_track(2, label="car")]),
        ]
        outcomes = run(engine, rule, frames)
        events = raised(outcomes)
        assert {e.track_ids[0] for e in events} == {1, 2}
        # The second vehicle may raise on the tick after the first (same-tick
        # emission order); what matters is that it raises AT ALL and carries
        # its own real dwell time.
        assert all(e.payload["dwell"] >= 3.0 for e in events)

    def test_second_object_left_track_raises_after_cooldown_slot(self):
        """object_left latch regression: see the no_parking variant above."""
        rule = make_rule(
            "object_left",
            [rect_zone()],
            cooldown_seconds=0.5,
            params={
                "min_duration_seconds": 2.0,
                "clear_after_seconds": 10.0,
                "ignore_existing_seconds": 0.0,
            },
        )
        engine = RuleEngine()
        frames = [
            (0.0, [make_track(1), make_track(2)]),
            (2.0, [make_track(1), make_track(2)]),  # track 1 raises; track 2 cooldown-gated
            (3.0, [make_track(1), make_track(2)]),  # cooldown ok -> track 2 must raise
        ]
        outcomes = run(engine, rule, frames)
        events = raised(outcomes)
        assert {e.track_ids[0] for e in events} == {1, 2}


# ---------------------------------------------------------------- zone_count


class TestZoneCountClassDisappears:
    def test_per_class_key_goes_silent_when_class_disappears(self):
        """When the last track of a class leaves, no further zone.count.<class>
        sample is emitted (keys are never emitted with 0) while the total
        drops to 0."""
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = make_rule(
            "zone_count", [rect_zone()], severity="info", params={"interval_seconds": 1.0}
        )
        frames = [
            (0.0, [make_track(1, label="person")]),
            (1.0, [make_track(1, label="person"), make_track(2, label="car")]),
            (2.0, []),  # everything gone
        ]
        run(engine, rule, frames)
        assert sink.values("zone.count") == [1.0, 2.0, 0.0]
        assert sink.values("zone.count.person") == [1.0, 1.0]  # silent once gone
        assert sink.values("zone.count.car") == [1.0]
        assert sink.values("zone.dwell_max")[-1] == 0.0


# ------------------------------------------------- escalation interplay


class TestEscalationInterplay:
    def test_escalation_applies_during_cooldown_window(self):
        """Cooldown (and the open-event suppression it accompanies) gates new
        raises only — the escalation ladder of an already-open event keeps
        working while the condition holds."""
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            cooldown_seconds=60.0,
            severity="low",
            escalation=[{"after_seconds": 2, "severity": "critical"}],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track(1)], 0.0)
        assert len(outcome.raised) == 1
        ev = outcome.raised[0]
        # Deep inside the cooldown window: no new raise possible...
        outcome = engine.tick(CAM, [rule], [make_track(1)], 2.0)
        assert outcome.raised == []
        # ...but the escalation still fired.
        assert [e["severity"] for e in outcome.escalated] == ["critical"]
        assert ev.severity == "critical"

    def test_escalation_targets_the_merged_event(self):
        """With a merge window open, a second track merges into the original
        event instead of raising; escalation then upgrades THAT merged event."""
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            merge_window_seconds=10.0,
            severity="medium",
            escalation=[{"after_seconds": 2, "severity": "critical"}],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track(1)], 0.0)
        ev = outcome.raised[0]
        outcome = engine.tick(CAM, [rule], [make_track(1), make_track(2)], 1.0)
        assert outcome.raised == []  # merged, not raised
        assert outcome.contributors[0]["event_id"] == ev.id
        assert ev.track_ids == [1, 2]
        outcome = engine.tick(CAM, [rule], [make_track(1), make_track(2)], 2.0)
        assert outcome.raised == []
        assert [e["event_id"] for e in outcome.escalated] == [ev.id]
        assert ev.severity == "critical"


# ------------------------------------------------- schedule + escalation


class TestScheduleMidnightEscalation:
    def test_escalation_inside_midnight_crossing_window_freezes_after_close(self):
        """A 23:59-00:01 window: escalation fires in the evening part AND in
        the post-midnight tail (which belongs to the start day); once the
        window closes the tick neither escalates nor ends the event (current,
        documented freeze semantics — schedule gating precedes evaluation)."""
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            severity="low",
            schedule=Schedule(
                timezone="UTC",
                days=[],
                windows=[TimeWindow(start="23:59", end="00:01")],
            ),
            escalation=[
                {"after_seconds": 2, "severity": "high"},
                {"after_seconds": 10, "severity": "critical"},
            ],
        )
        engine = RuleEngine()
        # 1970-01-01T23:59:30Z — evening part of the crossing window.
        outcome = engine.tick(CAM, [rule], [make_track(1)], 86370.0)
        assert len(outcome.raised) == 1
        started_at = outcome.raised[0].started_at
        assert started_at == 86370.0
        # 23:59:32Z — still inside: first rung fires.
        outcome = engine.tick(CAM, [rule], [make_track(1)], 86372.0)
        assert [e["severity"] for e in outcome.escalated] == ["high"]
        # 1970-01-02T00:00:20Z — morning tail of the START day: second rung.
        outcome = engine.tick(CAM, [rule], [make_track(1)], 86380.0)
        assert [e["severity"] for e in outcome.escalated] == ["critical"]
        # 00:01:00Z — window closed: the tick is a no-op (frozen open event).
        outcome = engine.tick(CAM, [rule], [make_track(1)], 86460.0)
        assert outcome.raised == [] and outcome.escalated == [] and outcome.ended == []
