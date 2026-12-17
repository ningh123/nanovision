"""Additional family semantics: presence, zone_count, counting,
object_left, object_removed, no_parking, label_rule, hotspot.

Every family covers trigger semantics, clear semantics, param validation
surface (via the registry), zone requirements and metric emission values.
"""

from types import SimpleNamespace

from nanovision.models import Camera, Point, Rule, Track, Zone
from nanovision.rules.engine import RuleEngine
from nanovision.rules.registry import register_builtin_families, registry

register_builtin_families()

# ---------------------------------------------------------------- helpers

CAM = Camera(name="Cam A", source_kind="synthetic", source_url="street")
INSIDE = (0.4, 0.4, 0.6, 0.6)  # bottom-center inside the default rect
OUTSIDE = (0.4, 0.9, 0.6, 1.0)
ABOVE = (0.45, 0.30, 0.55, 0.40)
BELOW = (0.45, 0.60, 0.55, 0.70)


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


def run(engine, rule, frames, camera=CAM):
    return [engine.tick(camera, [rule], tracks, t) for t, tracks in frames]


def all_raised(outcomes):
    return [e for o in outcomes for e in o.raised]


def all_ended(outcomes):
    return [pair for o in outcomes for pair in o.ended]


class RecordingSink:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, camera_id, rule_id, key, value, ts, accumulate) -> None:
        self.calls.append((camera_id, rule_id, key, value, ts, accumulate))

    def series(self, key):
        return [(c[3], c[4], c[5]) for c in self.calls if c[2] == key]


# ---------------------------------------------------------------- presence


class TestPresence:
    def test_open_while_inside_resolves_on_empty(self):
        rule = make_rule(
            "presence", [rect_zone()], severity="medium", params={"clear_after_seconds": 1.0}
        )
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1)]),
                (1.0, [make_track(1)]),  # still open, no re-raise
                (2.0, [make_track(1, OUTSIDE)]),  # clear timer
                (3.0, [make_track(1, OUTSIDE)]),  # 1s empty -> end
            ],
        )
        raised = all_raised(outcomes)
        assert len(raised) == 1
        ev = raised[0]
        assert ev.started_at == 0.0
        assert ev.payload["track_count"] == 1
        assert ev.payload["clear_after_seconds"] == 1.0
        assert ev.zone_names == ["yard"]
        assert all_ended(outcomes) == [(ev.id, 3.0)]

    def test_min_duration_gate_uses_rule_field(self):
        rule = make_rule(
            "presence", [rect_zone()], min_duration_seconds=2.0, params={"clear_after_seconds": 1.0}
        )
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, [make_track(1)]), (1.0, [make_track(1)])])
        assert all_raised(outcomes) == []

    def test_zone_requirement(self):
        issues = registry.validate_params("presence", {}, [])
        assert [i["code"] for i in issues] == ["rule.zone_required"]
        assert (
            registry.validate_params(
                "presence", {"clear_after_seconds": 2.0}, [{"kind": "rectangle"}]
            )
            == []
        )
        issues = registry.validate_params("presence", {"bogus": 1}, None)
        assert [i["code"] for i in issues] == ["rule.unknown_param"]

    def test_escalation_participates(self):
        rule = make_rule(
            "presence",
            [rect_zone()],
            severity="medium",
            params={"clear_after_seconds": 5.0},
            escalation=[{"after_seconds": 2, "severity": "high"}],
        )
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track(1)], 0.0)
        assert len(outcome.raised) == 1
        outcome = engine.tick(CAM, [rule], [make_track(1)], 2.0)
        assert [e["severity"] for e in outcome.escalated] == ["high"]


# ---------------------------------------------------------------- zone_count


class TestZoneCount:
    def _rule(self, **params) -> Rule:
        params.setdefault("per_class", True)
        params.setdefault("interval_seconds", 1.0)
        return make_rule("zone_count", [rect_zone()], severity="info", params=params)

    def test_metric_only_never_raises_events(self):
        engine = RuleEngine()
        for t in range(4):
            outcome = engine.tick(CAM, [self._rule()], [make_track(1), make_track(2)], float(t))
            assert outcome.raised == [] and outcome.ended == []

    def test_gauge_values_and_per_class(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        engine.tick(CAM, [self._rule()], [make_track(1), make_track(2, label="car")], 0.0)
        assert sink.series("zone.count")[0][0] == 2.0
        person = sink.series("zone.count.person")[0]
        car = sink.series("zone.count.car")[0]
        assert person[0] == 1.0 and car[0] == 1.0
        dwell = sink.series("zone.dwell_max")[0]
        assert dwell[0] == 0.0 and dwell[2] is False  # gauge

    def test_dwell_max_grows_then_resets(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule(interval_seconds=1.0)
        engine.tick(CAM, [rule], [make_track(1)], 0.0)
        engine.tick(CAM, [rule], [make_track(1)], 1.0)
        assert sink.series("zone.dwell_max")[-1][0] == 1.0
        engine.tick(CAM, [rule], [make_track(1, OUTSIDE)], 2.0)
        assert sink.series("zone.dwell_max")[-1][0] == 0.0

    def test_per_class_off_emits_only_total(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        engine.tick(CAM, [self._rule(per_class=False)], [make_track(1)], 0.0)
        keys = {c[2] for c in sink.calls}
        assert keys == {"zone.count", "zone.dwell_max"}

    def test_no_zones_counts_full_frame(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = make_rule(
            "zone_count", [], severity="info", params={"per_class": False, "interval_seconds": 1.0}
        )
        outside_track = make_track(1, OUTSIDE)  # outside any zone: still counted (full frame)
        engine.tick(CAM, [rule], [outside_track], 0.0)
        assert sink.series("zone.count")[0][0] == 1.0

    def test_family_is_metric_only_in_registry(self):
        spec = registry.get("zone_count")
        assert spec.emits_events is False
        assert spec.zones.min_count == 0 and spec.zones.full_frame_when_empty


# ---------------------------------------------------------------- counting


class TestCounting:
    def _rule(self, **params) -> Rule:
        params.setdefault("interval_seconds", 1.0)
        return make_rule("counting", [line_zone()], severity="info", params=params)

    def test_directional_counters_and_net(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule()
        frames = [
            (1.0, [make_track(1, ABOVE)]),
            (2.0, [make_track(1, BELOW)]),  # a_to_b -> in
            (3.0, [make_track(1, ABOVE)]),  # b_to_a -> out (latch ok, other direction)
            (4.0, [make_track(1, BELOW)]),  # a_to_b latched: not counted
        ]
        engine.tick(CAM, [rule], frames[0][1], 1.0)
        engine.tick(CAM, [rule], frames[1][1], 2.0)
        engine.tick(CAM, [rule], frames[2][1], 3.0)
        sink2 = RecordingSink()
        engine2 = RuleEngine(metric_sink=sink2)
        rule2 = self._rule()
        engine2.tick(CAM, [rule2], [make_track(1, ABOVE)], 1.0)
        engine2.tick(CAM, [rule2], [make_track(1, BELOW)], 2.0)
        engine2.tick(CAM, [rule2], [make_track(1, BELOW)], 3.0)  # emit tick
        assert sink2.series("counting.count_in")[-1][0] == 1.0
        assert sink2.series("counting.count_in")[-1][2] is True  # accumulate
        assert sink2.series("counting.count_net")[-1][0] == 1.0
        assert sink2.series("counting.count_out") == []  # no increments -> no sample

    def test_latch_reset_after_band_exit(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule()
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 0.0)
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 1.0)  # in
        engine.tick(CAM, [rule], [make_track(1, FAR_SOUTH if False else BELOW)], 2.0)
        # stay far out of band past 5 s, then cross again in the same direction
        engine.tick(
            CAM, [rule], [make_track(1, ABOVE)], 7.0
        )  # out (b_to_a, latched? no: b_to_a not yet fired... it fired? no)
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 8.0)  # a_to_b again after reset
        ins = sink.series("counting.count_in")
        assert [v for v, _ts, _a in ins] == [1.0, 1.0]  # two increments

    def test_direction_filter_counts_only_one_side(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule(direction="a_to_b")
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0)
        engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0)  # in
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 3.0)  # b_to_a: filtered out
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 4.0)  # emit tick (interval)
        assert [v for v, _ts, _a in sink.series("counting.count_in")] == [1.0]
        assert sink.series("counting.count_out") == []
        assert sink.series("counting.count_net")[-1][0] == 1.0

    def test_requires_line_zone(self):
        assert (
            registry.validate_params("counting", {}, [{"kind": "rectangle"}])[0]["code"]
            == "rule.zone_required"
        )
        assert registry.validate_params("counting", {}, [])[0]["code"] == "rule.zone_required"
        assert (
            registry.validate_params("counting", {"direction": "b_to_a"}, [{"kind": "line"}]) == []
        )

    def test_never_emits_events(self):
        engine = RuleEngine()
        rule = self._rule()
        engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0)
        outcome = engine.tick(CAM, [rule], [make_track(1, BELOW)], 2.0)
        assert outcome.raised == []


FAR_SOUTH = (0.45, 0.90, 0.55, 1.0)


# ---------------------------------------------------------------- object_left


class TestObjectLeft:
    def _rule(self, **params) -> Rule:
        base = {
            "min_duration_seconds": 2.0,
            "clear_after_seconds": 1.0,
            "ignore_existing_seconds": 5.0,
        }
        base.update(params)
        return make_rule(
            "object_left", [rect_zone()], severity="high", params=base, cooldown_scope="subject"
        )

    def test_existing_objects_never_trigger(self):
        rule = self._rule()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1)]),
                (6.0, [make_track(1)]),  # first seen during ignore window: ignored forever
                (8.0, [make_track(1)]),
            ],
        )
        assert all_raised(outcomes) == []

    def test_new_object_triggers_after_min_duration(self):
        rule = self._rule(ignore_existing_seconds=2.0)
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, []),
                (3.0, [make_track(7)]),  # first seen AFTER the ignore window: eligible
                (4.0, [make_track(7)]),
                (5.0, [make_track(7)]),  # 2s in zone -> raise
            ],
        )
        raised = all_raised(outcomes)
        assert len(raised) == 1
        ev = raised[0]
        assert ev.track_ids == [7]
        assert ev.started_at == 3.0
        assert ev.payload["dwell"] == 2.0
        assert ev.payload["ignore_existing_seconds"] == 2.0

    def test_ignore_window_boundary_is_inclusive_new(self):
        # First sighting exactly at born_at + ignore_existing => NEW (eligible).
        rule = self._rule(ignore_existing_seconds=2.0, min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, []), (2.0, [make_track(9)])])
        raised = all_raised(outcomes)
        assert len(raised) == 1 and raised[0].track_ids == [9]

    def test_last_sighting_inside_window_is_ignored(self):
        rule = self._rule(ignore_existing_seconds=2.0, min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, []), (1.99, [make_track(9)]), (3.0, [make_track(9)])])
        assert all_raised(outcomes) == []

    def test_clear_after_absence_ends_event(self):
        rule = self._rule(ignore_existing_seconds=1.0)
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (2.0, []),  # rule born: ignore window is [2.0, 3.0)
                (4.0, [make_track(5)]),  # first seen AFTER the window: eligible
                (6.0, [make_track(5)]),  # 2s in zone -> raise
                (7.0, [make_track(5, OUTSIDE)]),  # absent
                (8.0, [make_track(5, OUTSIDE)]),  # 1s -> end
            ],
        )
        ev = all_raised(outcomes)[0]
        assert ev.started_at == 4.0
        assert all_ended(outcomes) == [(ev.id, 8.0)]

    def test_zone_requirement_and_params(self):
        assert registry.validate_params("object_left", {}, [])[0]["code"] == "rule.zone_required"
        issues = registry.validate_params(
            "object_left", {"ignore_existing_seconds": -1}, [{"kind": "rectangle"}]
        )
        assert [i["code"] for i in issues] == ["rule.param_range"]


# ---------------------------------------------------------------- object_removed


class TestObjectRemoved:
    def _rule(self, **params) -> Rule:
        base = {"baseline_seconds": 3.0, "min_duration_seconds": 2.0, "rearm_seconds": 10.0}
        base.update(params)
        return make_rule(
            "object_removed",
            [rect_zone()],
            severity="critical",
            params=base,
            cooldown_scope="subject",
        )

    def test_baseline_then_disappearance_raises(self):
        rule = self._rule()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1)]),  # baseline window
                (2.0, [make_track(1)]),
                (4.0, []),  # baseline over; absent exactly min_duration -> raise
            ],
        )
        raised = all_raised(outcomes)
        assert len(raised) == 1
        ev = raised[0]
        assert ev.track_ids == [1]
        assert ev.started_at == 2.0  # absence began here
        assert ev.payload["absent_seconds"] == 2.0
        assert ev.payload["rearm_seconds"] == 10.0

    def test_return_resolves_and_rearms_baseline(self):
        rule = self._rule()
        engine = RuleEngine()
        first = run(
            engine,
            rule,
            [
                (0.0, [make_track(1)]),
                (2.0, [make_track(1)]),
                (4.0, []),  # raise (absent 2s)
            ],
        )
        assert len(all_raised(first)) == 1
        second = run(
            engine,
            rule,
            [
                (5.0, [make_track(1)]),  # return -> resolve + re-arm window starts
                (6.5, [make_track(1)]),  # present within re-arm baseline window
                (8.0, []),  # vanishes mid-re-arm: timer restarts, no raise
                (10.0, [make_track(1)]),  # return again: re-arm window restarts at 10
                (13.5, [make_track(1)]),  # present >= baseline since 10: re-armed
                (15.5, []),  # absent >= min_duration: raise again (started_at 13.5)
            ],
        )
        raised = [e for o in second for e in o.raised]
        assert len(raised) == 1
        assert raised[0].started_at == 13.5

    def test_rearm_timeout_resolves_open_event(self):
        rule = self._rule()
        engine = RuleEngine()
        run(
            engine,
            rule,
            [
                (0.0, [make_track(1)]),
                (2.0, [make_track(1)]),
                (4.0, []),  # raise at started_at=2
            ],
        )
        outcomes = run(
            engine,
            rule,
            [
                (12.0, []),  # open for 10s == rearm_seconds -> resolve
            ],
        )
        ended = all_ended(outcomes)
        assert len(ended) == 1
        ev_id, ended_at = ended[0]
        assert ended_at == 12.0

    def test_object_never_baselined_does_not_trigger(self):
        # A track first seen AFTER the baseline window is not monitored.
        rule = self._rule()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, []),  # baseline window with nothing in it
                (5.0, [make_track(2)]),  # new arrival
                (10.0, []),
                (20.0, []),
            ],
        )
        assert all_raised(outcomes) == []


# ---------------------------------------------------------------- no_parking


class TestNoParking:
    def _rule(self, **params) -> Rule:
        base = {"objects": ["car"], "dwell_seconds": 3.0, "clear_after_seconds": 1.0}
        base.update(params)
        return make_rule(
            "no_parking", [rect_zone()], severity="high", params=base, cooldown_scope="subject"
        )

    def test_vehicle_dwell_raises_and_clears(self):
        rule = self._rule()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1, label="car")]),
                (3.0, [make_track(1, label="car")]),  # dwell 3s -> raise
                (4.0, [make_track(1, OUTSIDE, label="car")]),  # gone
                (5.0, [make_track(1, OUTSIDE, label="car")]),  # 1s -> end
            ],
        )
        raised = all_raised(outcomes)
        assert len(raised) == 1
        ev = raised[0]
        assert ev.payload["dwell"] == 3.0
        assert ev.payload["dwell_seconds"] == 3.0
        assert all_ended(outcomes) == [(ev.id, 5.0)]

    def test_non_vehicle_ignored(self):
        rule = self._rule()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1, label="person")]),
                (10.0, [make_track(1, label="person")]),
            ],
        )
        assert all_raised(outcomes) == []

    def test_latched_while_vehicle_stays(self):
        rule = self._rule()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [make_track(1, label="car")]),
                (3.0, [make_track(1, label="car")]),
                (4.0, [make_track(1, label="car")]),
                (5.0, [make_track(1, label="car")]),
            ],
        )
        assert len(all_raised(outcomes)) == 1


# ---------------------------------------------------------------- label_rule


def staged_camera(*stages: str) -> SimpleNamespace:
    if len(stages) == 1 and isinstance(stages[0], (tuple, list)):
        stages = tuple(stages[0])
    names = stages or ("ppe",)
    analysis = SimpleNamespace(stages=[SimpleNamespace(name=s) for s in names])
    return SimpleNamespace(id=CAM.id, name=CAM.name, analysis=analysis)


class TestLabelRule:
    def _rule(self, **params) -> Rule:
        base = {
            "mode": "require",
            "require_labels": ["helmet"],
            "label_stage": "ppe",
            "clear_after_seconds": 1.0,
        }
        base.update(params)
        return make_rule(
            "label_rule",
            [rect_zone()],
            min_duration_seconds=1.0,
            severity="high",
            params=base,
            cooldown_scope="subject",
        )

    def _labeled(self, tid=1, labels=None, stage="ppe") -> Track:
        t = make_track(tid)
        object.__setattr__(t, "labels", {stage: list(labels or [])})
        return t

    def _no_obs(self, tid=1) -> Track:
        """Track without a stage entry this tick (labels sampled away)."""
        t = make_track(tid)
        object.__setattr__(t, "labels", {})
        return t

    def test_require_raises_for_unlabeled_person(self):
        rule = self._rule()
        camera = staged_camera()
        engine = RuleEngine()
        outcomes = run(
            engine, rule, [(0.0, [self._labeled(1, ["helmet"])])], camera=camera
        )  # compliant: nothing
        assert all_raised(outcomes) == []
        outcomes = run(
            engine,
            rule,
            [
                (2.0, [self._labeled(2, [])]),  # violating: timer starts
                (3.0, [self._labeled(2, [])]),  # 1s -> raise
            ],
            camera=camera,
        )
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].payload["mode"] == "require"
        assert raised[0].payload["duration"] == 1.0

    def test_require_partial_labels_is_compliant(self):
        # "lacks ALL require_labels" -> carrying ANY required label is OK.
        rule = self._rule(require_labels=["helmet", "goggles"])
        camera = staged_camera()
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [self._labeled(1, ["goggles"])]),
                (2.0, [self._labeled(1, ["goggles"])]),
            ],
            camera=camera,
        )
        assert all_raised(outcomes) == []

    def test_label_gain_ends_alarm_after_clear_window(self):
        rule = self._rule()
        camera = staged_camera()
        engine = RuleEngine()
        run(
            engine,
            rule,
            [(0.0, [self._labeled(1, [])]), (1.5, [self._labeled(1, [])])],
            camera=camera,
        )
        outcomes = run(
            engine,
            rule,
            [
                (2.0, [self._labeled(1, ["helmet"])]),  # compliant: clear timer
                (3.0, [self._labeled(1, ["helmet"])]),  # 1s -> end
            ],
            camera=camera,
        )
        assert len(all_ended(outcomes)) == 1

    def test_forbid_raises_on_any_label(self):
        rule = self._rule(mode="forbid", require_labels=["cigarette", "smoke"], label_stage="smoke")
        camera = staged_camera("smoke")
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [self._labeled(1, ["cigarette"], stage="smoke")]),
                (1.5, [self._labeled(1, ["cigarette"], stage="smoke")]),  # 1s -> raise
            ],
            camera=camera,
        )
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].payload["mode"] == "forbid"
        assert raised[0].payload["labels"] == ["cigarette", "smoke"]
        assert raised[0].payload["label_stage"] == "smoke"

    def test_forbid_clean_track_never_raises(self):
        rule = self._rule(mode="forbid", require_labels=["cigarette"], label_stage="smoke")
        camera = staged_camera("smoke")
        engine = RuleEngine()
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [self._labeled(1, [], stage="smoke")]),
                (3.0, [self._labeled(1, [], stage="smoke")]),
            ],
            camera=camera,
        )
        assert all_raised(outcomes) == []

    def test_forbid_fires_with_sampled_labels(self):
        # Real pipelines sample labels at the stage cadence (e.g. every 500 ms)
        # while the engine ticks at analysis fps; ticks between stage runs
        # carry tracks whose labels dict has NO stage entry. The violation
        # must HOLD across those unlabeled ticks (last-observation semantics)
        # instead of resetting — otherwise forbid rules can never accumulate
        # min_duration (regression: live demo never fired on sampled labels).
        rule = self._rule(mode="forbid", require_labels=["cigarette"], clear_after_seconds=1.0)
        camera = staged_camera()
        engine = RuleEngine()
        frames = []
        t = 0.0
        for _cycle in range(4):  # stage observes every 0.5 s, ticks every 0.1 s
            for i in range(5):
                tracks = [self._labeled(9, ["cigarette"])] if i == 0 else [self._no_obs(9)]
                frames.append((round(t, 2), tracks))
                t += 0.1
        raised = all_raised(run(engine, rule, frames, camera=camera))
        assert len(raised) == 1
        assert raised[0].payload["mode"] == "forbid"
        assert raised[0].payload["duration"] >= 1.0

    def test_stale_observations_fall_back_by_mode(self):
        # Once the stage stays silent for > LABEL_OBS_TOLERANCE_SECONDS the
        # held observation expires: "require" falls back to violation (a dead
        # stage must not silently mask missing PPE), "forbid" falls back to
        # compliant (a dead stage must not alarm forever).
        from nanovision.rules.families.labels import LABEL_OBS_TOLERANCE_SECONDS

        camera = staged_camera()
        # forbid: violation observed, stage goes silent -> event ends.
        rule = self._rule(mode="forbid", require_labels=["cigarette"], clear_after_seconds=0.5)
        engine = RuleEngine()
        last_obs = 1.2
        stale_at = last_obs + LABEL_OBS_TOLERANCE_SECONDS + 0.2
        outcomes = run(
            engine,
            rule,
            [
                (0.0, [self._labeled(3, ["cigarette"])]),
                (last_obs, [self._labeled(3, ["cigarette"])]),  # raises (1.2s >= 1.0)
                (last_obs + 0.1, [self._no_obs(3)]),  # hold (within tolerance)
                (stale_at, [self._no_obs(3)]),  # stale -> compliant, clear starts
                (stale_at + 0.6, [self._no_obs(3)]),  # cleared
            ],
            camera=camera,
        )
        assert len(all_raised(outcomes)) == 1
        assert len(all_ended(outcomes)) == 1
        # require: stage silent past tolerance -> the unlabeled track violates.
        rule_req = self._rule(mode="require", require_labels=["helmet"], clear_after_seconds=1.0)
        engine2 = RuleEngine()
        quiet_start = 10.0
        outcomes2 = run(
            engine2,
            rule_req,
            [
                (quiet_start, [self._labeled(4, ["helmet"])]),  # compliant observation
                (
                    quiet_start + LABEL_OBS_TOLERANCE_SECONDS + 0.2,
                    [self._no_obs(4)],
                ),
                (quiet_start + LABEL_OBS_TOLERANCE_SECONDS + 1.3, [self._no_obs(4)]),
            ],
            camera=camera,
        )
        raised2 = all_raised(outcomes2)
        assert len(raised2) == 1
        assert raised2[0].payload["mode"] == "require"

    def test_no_zones_checks_full_frame(self):
        rule = make_rule(
            "label_rule",
            [],
            min_duration_seconds=0.0,
            params={
                "mode": "require",
                "require_labels": ["helmet"],
                "label_stage": "ppe",
                "clear_after_seconds": 1.0,
            },
            cooldown_scope="subject",
        )
        camera = staged_camera()
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, [self._labeled(1, [])])], camera=camera)
        assert len(all_raised(outcomes)) == 1

    def test_missing_labels_attribute_treated_as_unlabeled(self):
        # Defensive contract: tracks without the labels attribute (no stage
        # pipeline) count as unlabeled for require mode.
        rule = self._rule()
        camera = staged_camera()
        engine = RuleEngine()
        outcomes = run(
            engine, rule, [(0.0, [make_track(1)]), (1.5, [make_track(1)])], camera=camera
        )
        assert len(all_raised(outcomes)) == 1

    def test_zone_requirement_optional(self):
        assert registry.validate_params("label_rule", {"require_labels": ["x"]}, []) == []
        # zones optional, but require_labels stays a required param
        assert (
            registry.validate_params(
                "label_rule", {"require_labels": ["x"]}, [{"kind": "rectangle"}]
            )
            == []
        )

    def test_require_labels_param_required(self):
        issues = registry.validate_params(
            "label_rule", {"require_labels": []}, [{"kind": "rectangle"}]
        )
        assert [i["code"] for i in issues] == ["rule.param_value"]
        issues = registry.validate_params("label_rule", {}, None)
        assert any(i["code"] == "rule.param_value" for i in issues)


# ---------------------------------------------------------------- hotspot


class TestHotspot:
    def _rule(self, **params) -> Rule:
        base = {"grid": 8, "window_seconds": 10.0, "interval_seconds": 1.0}
        base.update(params)
        return make_rule("hotspot", [rect_zone()], severity="info", params=base)

    def test_cell_counts_and_peak(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule()
        # Zone rect is (0.2,0.2)-(0.8,0.8), grid 8 (cell = 0.075):
        # track1 center (0.5,0.5) -> col 4 row 4 -> cell 36;
        # track2 center (0.3,0.3) -> col 1 row 1 -> cell 9.
        engine.tick(CAM, [rule], [make_track(1), make_track(2, bbox=(0.2, 0.2, 0.4, 0.4))], 0.0)
        cells = sink.series("hotspot.cells")[-1][0]
        assert len(cells) == 64
        assert cells[36] == 1.0
        assert cells[9] == 1.0
        peak = sink.series("hotspot.peak")[-1][0]
        assert peak == 1.0
        # two tracks in the same cell -> count 2
        engine.tick(CAM, [rule], [make_track(1), make_track(3, bbox=(0.45, 0.45, 0.55, 0.55))], 2.0)
        cells = sink.series("hotspot.cells")[-1][0]
        assert cells[36] == 2.0
        assert sink.series("hotspot.peak")[-1][0] == 2.0

    def test_window_expiry(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule(window_seconds=3.0)
        engine.tick(CAM, [rule], [make_track(1)], 0.0)
        engine.tick(CAM, [rule], [make_track(1)], 1.0)
        assert sink.series("hotspot.cells")[-1][0][36] == 1.0
        engine.tick(CAM, [rule], [], 5.0)  # sighting (0.0) expired, 1.0 expired too
        assert sink.series("hotspot.cells")[-1][0][36] == 0.0
        assert sink.series("hotspot.peak")[-1][0] == 0.0

    def test_boundary_cells_clamp_into_grid(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = make_rule(
            "hotspot",
            [],
            severity="info",
            params={"grid": 8, "window_seconds": 100.0, "interval_seconds": 1.0},
        )
        # bbox centers on the frame edges must clamp into 0..grid-1 (full frame)
        engine.tick(
            CAM,
            [rule],
            [
                make_track(1, bbox=(0.0, 0.0, 0.1, 0.1)),  # center (0.05, 0.05) -> cell 0
                make_track(2, bbox=(0.9, 0.9, 1.0, 1.0)),  # center (0.95, 0.95) -> cell 63
            ],
            0.0,
        )
        cells = sink.series("hotspot.cells")[-1][0]
        assert cells[0] == 1.0 and cells[63] == 1.0

    def test_grid_16_supported(self):
        sink = RecordingSink()
        engine = RuleEngine(metric_sink=sink)
        rule = self._rule(grid=16)
        engine.tick(CAM, [rule], [make_track(1)], 0.0)
        cells = sink.series("hotspot.cells")[-1][0]
        assert len(cells) == 256

    def test_metric_only_no_events_and_zone_cap(self):
        engine = RuleEngine()
        outcome = engine.tick(CAM, [self._rule()], [make_track(1)], 0.0)
        assert outcome.raised == []
        issues = registry.validate_params("hotspot", {"grid": 12}, [{"kind": "rectangle"}])
        assert [i["code"] for i in issues] == ["rule.param_value"]
