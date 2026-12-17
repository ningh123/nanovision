"""Unit tests for nanovision.rules.engine (deterministic clock, synthetic tracks)."""

from datetime import UTC, datetime

import pytest

from nanovision.models import Camera, Point, Rule, Schedule, TimeWindow, Track, Zone
from nanovision.rules.engine import EngineOutcome, RuleEngine

# ---------------------------------------------------------------- helpers

def make_camera(name="Cam A") -> Camera:
    return Camera(name=name, source_kind="synthetic", source_url="street")


CAM = make_camera()


def make_track(tid=1, bbox=(0.4, 0.4, 0.6, 0.6), label="person", conf=0.9, velocity=(0.0, 0.0)) -> Track:
    return Track(track_id=tid, label=label, confidence=conf, bbox=bbox, velocity=velocity)


def make_rule(type_, zones=None, camera_id=None, **kw) -> Rule:
    kw.setdefault("name", f"{type_} rule")
    kw.setdefault("cooldown_seconds", 0.0)
    return Rule(type=type_, camera_id=camera_id or CAM.id, zones=zones or [], **kw)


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


def run(engine, rule, frames, camera=CAM):
    """Feed a sequence of (t, tracks) frames; return the list of outcomes."""
    return [engine.tick(camera, [rule], tracks, t) for t, tracks in frames]


def all_raised(outcomes):
    return [e for o in outcomes for e in o.raised]


def all_ended(outcomes):
    return [pair for o in outcomes for pair in o.ended]


# bbox positions relative to the default rectangle zone (0.2,0.2)-(0.8,0.8):
INSIDE_BBOX = (0.4, 0.4, 0.6, 0.6)  # bottom-center (0.5, 0.6) inside
OUTSIDE_BBOX = (0.4, 0.9, 0.6, 1.0)  # bottom-center (0.5, 1.0) outside


# ---------------------------------------------------------------- intrusion

class TestIntrusion:
    def test_raise_after_min_duration_and_clear(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=2.0,
                         params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track()]),
            (1.0, [make_track()]),
            (2.0, [make_track()]),
            (3.0, [make_track()]),
            (4.0, [make_track(1, OUTSIDE_BBOX)]),
            (5.0, [make_track(1, OUTSIDE_BBOX)]),
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        ev = raised[0]
        assert ev.state == "open"
        assert ev.kind == "rule"
        assert ev.type == "intrusion"
        assert ev.camera_id == CAM.id
        assert ev.rule_id == rule.id
        assert ev.started_at == 0.0  # first qualifying observation
        assert ev.zone_names == ["yard"]
        assert ev.track_ids == [1]
        assert ev.confidence == pytest.approx(0.9)
        assert ev.payload["track_count"] == 1
        assert ev.payload["durations"]["1"] == pytest.approx(2.0)
        assert ev.payload["clear_after_seconds"] == 1.0
        assert ev.payload["params"] == {"clear_after_seconds": 1.0}
        # no duplicate raise while open
        assert len(all_raised(outcomes[3:4])) == 0
        # clear: outside for clear_after_seconds
        assert all_ended(outcomes) == [(ev.id, 5.0)]

    def test_started_at_is_first_qualifying_observation(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=5.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track()]),
            (5.0, [make_track()]),
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].started_at == 0.0

    def test_cooldown_suppresses_then_late_raise(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=2.0,
                         cooldown_seconds=10.0, params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track()]),
            (2.0, [make_track()]),  # raise #1
            (3.0, [make_track(1, OUTSIDE_BBOX)]),
            (4.0, [make_track(1, OUTSIDE_BBOX)]),  # cleared
            (5.0, [make_track()]),  # re-enter
            (7.0, [make_track()]),  # duration met but cooldown until 12
            (12.5, [make_track()]),  # cooldown expired -> late raise
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 2
        assert raised[0].started_at == 0.0
        assert raised[1].started_at == 5.0  # episode restart, not raise time
        assert all_ended(outcomes) == [(raised[0].id, 4.0)]

    def test_merge_window_contributors(self):
        # The merge window is anchored on the LAST ACCEPTED
        # contributor (was: event started_at). The anchor starts at the raise,
        # moves when new track ids merge, and is NOT moved by no-op merge
        # attempts (no new qualifying ids), so a steady crowd cannot extend
        # the window indefinitely.
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=2.0,
                         merge_window_seconds=10.0, params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1)]),
            (2.0, [make_track(1)]),  # raise (anchor = started_at = 0)
            (3.0, [make_track(1), make_track(2), make_track(3)]),  # 2+3 enter (too new to qualify)
            (5.0, [make_track(1), make_track(2), make_track(3)]),  # 2+3 qualify -> merge [2,3]; anchor -> 5
            (7.0, [make_track(1), make_track(2), make_track(3), make_track(4)]),  # 4 enters, not qualifying: no-op
            (9.0, [make_track(1), make_track(2), make_track(3), make_track(4)]),  # 4 qualifies: 9-5=4 <= 10 -> merge [4]
            (21.0, [make_track(1), make_track(4), make_track(5)]),  # 21-9 = 12 > window: suppressed
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        contributors = [c for o in outcomes for c in o.contributors]
        assert len(contributors) == 2  # one entry per accepted merge
        assert contributors[0]["event_id"] == raised[0].id
        assert contributors[0]["track_ids"] == [2, 3]
        assert contributors[1]["event_id"] == raised[0].id
        assert contributors[1]["track_ids"] == [4]

    def test_merge_window_noop_attempts_do_not_extend_anchor(self):
        # A merge attempt with no new qualifying tracks must not push the
        # anchor forward (the window stays measured from the last real
        # contributor, keeping the merge horizon bounded).
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=2.0,
                         merge_window_seconds=5.0, params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1)]),
            (2.0, [make_track(1)]),  # raise; anchor 0
            (3.0, [make_track(1), make_track(2)]),  # 2 enters (not qualifying yet)
            (5.0, [make_track(1), make_track(2)]),  # 2 qualifies -> merge [2]; anchor 5
            (7.0, [make_track(1), make_track(2)]),  # no new ids: anchor stays 5
            (11.0, [make_track(1), make_track(2), make_track(3)]),  # 11-5=6 > 5: no merge
        ])
        assert len(all_raised(outcomes)) == 1
        contributors = [c for o in outcomes for c in o.contributors]
        assert [c["track_ids"] for c in contributors] == [[2]]

    def test_disabled_or_disarmed_rules_skip(self):
        for kw in ({"enabled": False}, {"armed": False}):
            rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0, **kw)
            engine = RuleEngine()
            outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
            assert outcome.raised == []


# ---------------------------------------------------------------- dwell

class TestDwell:
    def test_once_per_track_lifecycle(self):
        rule = make_rule("dwell", [rect_zone()], min_duration_seconds=1.0,
                         params={"trigger_once_per_track": True, "clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track()]),
            (1.0, [make_track()]),  # raise #1
            (2.0, [make_track()]),  # latched: nothing
            (3.0, [make_track(1, OUTSIDE_BBOX)]),
            (4.0, [make_track(1, OUTSIDE_BBOX)]),  # absent 1s -> end + reset
            (5.0, [make_track()]),
            (6.0, [make_track()]),  # raise #2
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 2
        assert raised[0].started_at == 0.0
        assert raised[1].started_at == 5.0
        assert all_ended(outcomes) == [(raised[0].id, 4.0)]
        assert raised[0].track_ids == [1] and raised[1].track_ids == [1]
        assert raised[0].payload["trigger_once_per_track"] is True

    def test_cooldown_governs_when_not_once(self):
        rule = make_rule("dwell", [rect_zone()], min_duration_seconds=1.0,
                         cooldown_seconds=2.0,
                         params={"trigger_once_per_track": False, "clear_after_seconds": 60.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track()]),
            (1.0, [make_track()]),  # raise #1
            (2.0, [make_track()]),  # suppressed by cooldown
            (3.5, [make_track()]),  # replaces open event
            (5.0, [make_track()]),  # suppressed (5 <= 3.5+2)
            (5.6, [make_track()]),  # raise #3
        ])
        raised = all_raised(outcomes)
        ended = all_ended(outcomes)
        assert len(raised) == 3
        assert len(ended) == 2
        assert ended[0] == (raised[0].id, 3.5)
        assert ended[1] == (raised[1].id, 5.6)

    def test_subject_scope_independent_cooldowns(self):
        rule = make_rule("dwell", [rect_zone()], min_duration_seconds=1.0,
                         cooldown_seconds=10.0, cooldown_scope="subject",
                         params={"trigger_once_per_track": False, "clear_after_seconds": 60.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1), make_track(2)]),
            (1.0, [make_track(1), make_track(2)]),  # both raise (separate subjects)
            (2.0, [make_track(1), make_track(2)]),  # both suppressed
            (11.5, [make_track(1), make_track(2)]),  # both retrigger
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 4
        assert {e.track_ids[0] for e in raised[:2]} == {1, 2}
        assert len(all_ended(outcomes)) == 2

    def test_requires_min_one_second_via_duration_filter(self):
        rule = make_rule("dwell", [rect_zone()], min_duration_seconds=1.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, [make_track()]), (0.5, [make_track()])])
        assert all_raised(outcomes) == []


# ---------------------------------------------------------------- loitering

class TestLoitering:
    def test_stationary_track_raises(self):
        rule = make_rule("loitering", [rect_zone()], min_duration_seconds=2.0,
                         params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track()]),
            (1.0, [make_track()]),
            (2.0, [make_track()]),  # raise
            (3.0, [make_track()]),
            (4.0, [make_track(velocity=(0.1, 0.0))]),  # mean 0.02: still <= max
            (5.0, [make_track(velocity=(0.1, 0.0))]),  # mean 0.0333 > max: violation starts
            (6.0, [make_track(velocity=(0.1, 0.0))]),  # violation 1s -> clear + reset
            (7.0, [make_track()]),  # new episode (since=7)
            (9.0, [make_track()]),  # raise again
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 2
        assert raised[0].started_at == 0.0
        assert raised[0].payload["mean_speed"] == pytest.approx(0.0)
        assert raised[0].payload["max_speed"] == pytest.approx(0.02)
        assert all_ended(outcomes) == [(raised[0].id, 6.0)]
        assert raised[1].started_at == 7.0

    def test_fast_track_never_qualifies(self):
        rule = make_rule("loitering", [rect_zone()], min_duration_seconds=2.0,
                         params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [(float(t), [make_track(velocity=(0.05, 0.0))]) for t in range(9)])
        assert all_raised(outcomes) == []

    def test_mean_speed_average_over_presence(self):
        # 0.04 for 2 ticks then 0.0: mean dips to <= max_speed after 4 ticks.
        rule = make_rule("loitering", [rect_zone()], min_duration_seconds=4.0,
                         params={"clear_after_seconds": 60.0})
        engine = RuleEngine()
        frames = [
            (0.0, [make_track(velocity=(0.04, 0.0))]),
            (1.0, [make_track(velocity=(0.04, 0.0))]),
            (2.0, [make_track(velocity=(0.0, 0.0))]),
            (3.0, [make_track(velocity=(0.0, 0.0))]),
            (4.0, [make_track(velocity=(0.0, 0.0))]),
        ]
        outcomes = run(engine, rule, frames)
        raised = all_raised(outcomes)
        # samples [0.04, 0.04, 0, 0, 0] -> mean 0.016 <= 0.02 and duration met at t=4
        assert len(raised) == 1
        assert raised[0].payload["mean_speed"] == pytest.approx(0.016)


# ---------------------------------------------------------------- line crossing

ABOVE = (0.45, 0.30, 0.55, 0.40)  # center (0.5, 0.35): north of the line
BELOW = (0.45, 0.60, 0.55, 0.70)  # center (0.5, 0.65): south of the line
FAR_SOUTH = (0.45, 0.90, 0.55, 1.0)  # center (0.5, 0.95): well out of the band


class TestLineCrossing:
    def test_transient_event_in_same_outcome(self):
        rule = make_rule("line_crossing", [line_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [(1.0, [make_track(1, ABOVE)]), (2.0, [make_track(1, BELOW)])])
        o2 = outcomes[1]
        assert len(o2.raised) == 1
        ev = o2.raised[0]
        assert o2.ended == [(ev.id, 2.0)]  # raised AND ended in the same outcome
        assert ev.payload["transient"] is True
        assert ev.payload["direction"] == "a_to_b"
        assert ev.zone_names == ["fence"]
        assert ev.track_ids == [1]
        assert ev.started_at == 2.0
        # transient events never occupy the open-event slot
        assert engine.state_summary()["open_events"] == 0

    def test_per_track_once_per_direction_until_band_reset(self):
        rule = make_rule("line_crossing", [line_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (1.0, [make_track(1, ABOVE)]),  # set prev, out of band
            (2.0, [make_track(1, BELOW)]),  # a_to_b -> raise
            (3.0, [make_track(1, BELOW)]),
            (4.0, [make_track(1, ABOVE)]),  # b_to_a -> raise
            (5.0, [make_track(1, BELOW)]),  # a_to_b again -> latched, suppressed
            (6.0, [make_track(1, BELOW)]),  # out of band since t=1 -> 5s elapsed, reset
            (7.0, [make_track(1, BELOW)]),
            (8.0, [make_track(1, ABOVE)]),  # b_to_a again -> raise (reset happened)
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 3
        assert [o.raised[0].payload["direction"] for o in outcomes if o.raised] == [
            "a_to_b", "b_to_a", "b_to_a",
        ]

    def test_direction_gate_from_zone(self):
        rule = make_rule("line_crossing", [line_zone(direction="a_to_b")], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (1.0, [make_track(1, ABOVE)]),
            (2.0, [make_track(1, BELOW)]),  # a_to_b: allowed
            (3.0, [make_track(1, BELOW)]),
            (4.0, [make_track(1, ABOVE)]),  # b_to_a: gated out
        ])
        assert len(all_raised(outcomes)) == 1

    def test_direction_gate_falls_back_to_rule_params(self):
        rule = make_rule("line_crossing", [line_zone(direction="both")], min_duration_seconds=0.0,
                         params={"direction": "b_to_a"})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (1.0, [make_track(1, ABOVE)]),
            (2.0, [make_track(1, BELOW)]),  # a_to_b: gated out by rule param
            (3.0, [make_track(1, BELOW)]),
            (4.0, [make_track(1, ABOVE)]),  # b_to_a: raises
        ])
        assert len(all_raised(outcomes)) == 1

    def test_uses_bbox_center_not_bottom_center(self):
        rule = make_rule("line_crossing", [line_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        # bottom centers (0.5, 0.60) and (0.5, 0.52) both stay south of y=0.5,
        # only the box center crosses.
        outcomes = run(engine, rule, [
            (1.0, [make_track(1, (0.45, 0.48, 0.55, 0.60))]),
            (2.0, [make_track(1, (0.45, 0.40, 0.55, 0.52))]),
        ])
        assert len(all_raised(outcomes)) == 1

    def test_per_crossing_mode(self):
        rule = make_rule("line_crossing", [line_zone()], min_duration_seconds=0.0,
                         params={"count_mode": "per_crossing"})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (1.0, [make_track(1, ABOVE)]),
            (2.0, [make_track(1, BELOW)]),  # raise
            (3.0, [make_track(1, ABOVE)]),  # raise
            (4.0, [make_track(1, BELOW)]),  # raise
        ])
        assert len(all_raised(outcomes)) == 3

    def test_no_line_zones_is_noop(self):
        rule = make_rule("line_crossing", [rect_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track(1, ABOVE)], 1.0)
        assert outcome.raised == []


# ---------------------------------------------------------------- regions

class TestRegions:
    def test_entrance_requires_previous_outside(self):
        rule = make_rule("region_entrance", [rect_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1, OUTSIDE_BBOX)]),
            (1.0, [make_track(1)]),  # outside -> inside: raise
            (2.0, [make_track(1)]),  # still inside: nothing
        ])
        o1 = outcomes[1]
        assert len(o1.raised) == 1
        assert o1.ended == [(o1.raised[0].id, 1.0)]  # transient
        assert o1.raised[0].payload["transient"] is True
        assert len(all_raised(outcomes[2:])) == 0

    def test_entrance_first_sighting_inside_is_no_trigger(self):
        rule = make_rule("region_entrance", [rect_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, [make_track(1)]), (1.0, [make_track(1)])])
        assert all_raised(outcomes) == []

    def test_exit_after_min_duration(self):
        rule = make_rule("region_exit", [rect_zone()], min_duration_seconds=1.5)
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1)]),
            (1.0, [make_track(1)]),
            (2.0, [make_track(1, OUTSIDE_BBOX)]),  # inside 2s >= 1.5 -> raise
        ])
        o2 = outcomes[2]
        assert len(o2.raised) == 1
        assert o2.raised[0].payload["inside_duration"] == pytest.approx(2.0)
        assert o2.raised[0].payload["transient"] is True

    def test_exit_below_min_duration_suppressed(self):
        rule = make_rule("region_exit", [rect_zone()], min_duration_seconds=5.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1)]),
            (1.0, [make_track(1, OUTSIDE_BBOX)]),  # only 1s inside
        ])
        assert all_raised(outcomes) == []


# ---------------------------------------------------------------- crowd/absence

class TestCrowdDensity:
    def test_threshold_lifecycle(self):
        rule = make_rule("crowd_density", [rect_zone()], min_duration_seconds=1.0,
                         params={"count_threshold": 2, "clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1)]),  # count 1: below
            (1.0, [make_track(1), make_track(2)]),  # count 2: since=1
            (2.0, [make_track(1), make_track(2)]),  # duration met: raise
            (3.0, [make_track(1), make_track(2)]),  # open: nothing
            (4.0, [make_track(1)]),  # count 1: clear timer
            (5.0, [make_track(1)]),  # 1s -> end
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].started_at == 1.0
        assert raised[0].payload["count"] == 2
        assert raised[0].payload["threshold"] == 2
        assert raised[0].track_ids == [1, 2]
        assert raised[0].confidence == pytest.approx(0.9)
        assert all_ended(outcomes) == [(raised[0].id, 5.0)]

    def test_count_drop_resets_duration(self):
        rule = make_rule("crowd_density", [rect_zone()], min_duration_seconds=2.0,
                         params={"count_threshold": 2})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1), make_track(2)]),
            (1.0, [make_track(1)]),  # dip resets the clock
            (2.0, [make_track(1), make_track(2)]),
            (3.0, [make_track(1), make_track(2)]),  # only 1s of sustained count
            (4.0, [make_track(1), make_track(2)]),  # 2s -> raise now
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].started_at == 2.0


class TestAbsence:
    def test_absence_lifecycle(self):
        rule = make_rule("absence", [rect_zone()], min_duration_seconds=2.0,
                         params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, [make_track(1)]),  # someone inside
            (1.0, []),  # empty starts
            (2.0, []),
            (3.0, []),  # 2s -> raise
            (4.0, [make_track(1)]),  # back: clear timer
            (5.0, [make_track(1)]),  # 1s -> end
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].started_at == 1.0
        assert raised[0].payload["last_seen_at"] == 0.0
        assert raised[0].track_ids == []
        assert raised[0].confidence == 0.0
        assert raised[0].zone_names == ["yard"]
        assert all_ended(outcomes) == [(raised[0].id, 5.0)]

    def test_presence_resets_empty_timer(self):
        rule = make_rule("absence", [rect_zone()], min_duration_seconds=2.0,
                         params={"clear_after_seconds": 1.0})
        engine = RuleEngine()
        outcomes = run(engine, rule, [
            (0.0, []),
            (1.0, []),
            (2.0, [make_track(1)]),  # blip resets
            (3.0, []),
            (4.0, []),
            (5.0, []),  # 3s since t=3 -> raise
        ])
        raised = all_raised(outcomes)
        assert len(raised) == 1
        assert raised[0].started_at == 3.0

    def test_absence_allows_point_zone(self):
        rule = make_rule("absence", [Zone(name="spot", kind="point",
                                          points=[Point(x=0.5, y=0.5)], radius=0.1)],
                         min_duration_seconds=1.0)
        engine = RuleEngine()
        outcomes = run(engine, rule, [(0.0, []), (1.0, [])])
        assert len(all_raised(outcomes)) == 1


# ---------------------------------------------------------------- camera offline

class TestCameraOffline:
    def test_offline_lifecycle(self):
        rule = make_rule("camera_offline", [], params={"offline_seconds": 2.0})
        engine = RuleEngine()
        frames = [
            (0.0, True),
            (1.0, False),
            (2.0, False),  # 1s: not yet
            (3.0, False),  # 2s: raise
            (5.0, False),  # persists: no re-raise
            (6.0, True),  # online: clear timer starts
            (15.0, True),  # 9s online: still open
            (16.0, True),  # 10s online: ended
            (17.0, False),
            (19.0, False),  # raises again on new outage
        ]
        outcomes = [engine.tick(CAM, [rule], [], t, online) for t, online in frames]
        raised = all_raised(outcomes)
        assert len(raised) == 2
        ev = raised[0]
        assert ev.kind == "health"
        assert ev.type == "camera_offline"
        assert ev.title == f"Camera offline: {CAM.name}"
        assert ev.severity == rule.severity
        assert ev.started_at == 1.0  # when the outage began
        assert ev.payload["offline_seconds"] == 2.0
        assert all_ended(outcomes)[0] == (ev.id, 16.0)
        assert raised[1].started_at == 17.0

    def test_no_raise_before_offline_seconds(self):
        rule = make_rule("camera_offline", [], params={"offline_seconds": 30.0})
        engine = RuleEngine()
        outcomes = [engine.tick(CAM, [rule], [], t, False) for t in (0.0, 10.0, 29.9)]
        assert all_raised(outcomes) == []


# ---------------------------------------------------------------- filters/schedule/state

class TestFiltersAndState:
    def test_class_filter(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0, objects=["person"])
        engine = RuleEngine()
        assert engine.tick(CAM, [rule], [make_track(1, label="car")], 0.0).raised == []
        assert len(engine.tick(CAM, [rule], [make_track(1, label="person")], 1.0).raised) == 1

    def test_confidence_filter(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0, confidence=0.6)
        engine = RuleEngine()
        assert engine.tick(CAM, [rule], [make_track(1, conf=0.5)], 0.0).raised == []
        assert len(engine.tick(CAM, [rule], [make_track(1, conf=0.8)], 1.0).raised) == 1

    def test_bbox_area_filters(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0,
                         params={"min_area": 0.05})
        engine = RuleEngine()
        small = make_track(1, bbox=(0.4, 0.4, 0.5, 0.5))  # area 0.01
        big = make_track(2, bbox=(0.2, 0.2, 0.7, 0.7))  # area 0.25
        assert engine.tick(CAM, [rule], [small], 0.0).raised == []
        assert len(engine.tick(CAM, [rule], [big], 1.0).raised) == 1

    def test_objects_match_all_requires_every_class(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0,
                         objects=["person", "car"], objects_match="all")
        engine = RuleEngine()
        t1 = engine.tick(CAM, [rule], [make_track(1, label="person")], 0.0)
        assert t1.raised == []
        t2 = engine.tick(CAM, [rule], [make_track(1, label="person"), make_track(2, label="car")], 1.0)
        assert len(t2.raised) == 1
        assert sorted(t2.raised[0].track_ids) == [1, 2]
        assert t2.raised[0].confidence == pytest.approx(0.9)

    def test_schedule_gate(self):
        assert datetime(2026, 1, 5, 23, 0, tzinfo=UTC).isoweekday() == 1
        rule = make_rule(
            "intrusion",
            [rect_zone()],
            min_duration_seconds=0.0,
            schedule=Schedule(timezone="UTC", days=[1], windows=[TimeWindow(start="22:00", end="06:00")]),
        )
        engine = RuleEngine()
        night = datetime(2026, 1, 5, 23, 0, tzinfo=UTC).timestamp()
        day = datetime(2026, 1, 5, 12, 0, tzinfo=UTC).timestamp()
        assert len(engine.tick(CAM, [rule], [make_track()], night).raised) == 1
        assert engine.tick(CAM, [rule], [make_track()], day).raised == []

    def test_reset_rule_and_camera(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        engine.tick(CAM, [rule], [make_track()], 0.0)
        assert engine.state_summary()["open_events"] == 1
        engine.reset_rule(rule.id)
        assert engine.state_summary()["open_events"] == 0
        assert engine.state_summary()["cooldown_anchors"] == 0

    def test_reset_camera_clears_all_rules(self):
        r1 = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0)
        r2 = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0, name="second")
        engine = RuleEngine()
        engine.tick(CAM, [r1, r2], [make_track()], 0.0)
        assert engine.state_summary()["open_events"] == 2
        engine.reset_camera(CAM.id)
        assert engine.state_summary() == {"cameras": {}, "open_events": 0, "cooldown_anchors": 0}

    def test_state_summary_shape(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0)
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        summary = engine.state_summary()
        assert CAM.id in summary["cameras"]
        assert rule.id in summary["cameras"][CAM.id]
        entry = summary["cameras"][CAM.id][rule.id]
        assert entry["open_events"] == [outcome.raised[0].id]
        assert isinstance(entry["tracked_tracks"], int)
        assert summary["open_events"] == 1

    def test_rule_for_other_camera_ignored(self):
        rule = make_rule("intrusion", [rect_zone()], camera_id="other-cam", min_duration_seconds=0.0)
        engine = RuleEngine()
        assert engine.tick(CAM, [rule], [make_track()], 0.0).raised == []

    def test_bad_param_values_do_not_crash(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0,
                         params={"min_area": "not-a-number", "clear_after_seconds": None})
        engine = RuleEngine()
        outcome = engine.tick(CAM, [rule], [make_track()], 0.0)
        assert len(outcome.raised) == 1  # area filter skipped, default clear_after used

    def test_engine_throughput_smoke(self):
        rule = make_rule("intrusion", [rect_zone()], min_duration_seconds=0.0)
        rules = [rule.model_copy(deep=True) for _ in range(9)]
        for i, r in enumerate(rules):
            r.id = f"rule-{i}"
        tracks = [
            make_track(i, bbox=(0.05 + (0.1 * i) % 0.8, 0.3, 0.1 + (0.1 * i) % 0.8, 0.7)) for i in range(50)
        ]
        engine = RuleEngine()
        import time

        start = time.perf_counter()
        for i in range(20):
            engine.tick(CAM, rules, tracks, float(i))
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0  # generous bound: 20 ticks * 9 rules * 50 tracks


def test_outcome_model_defaults():
    outcome = EngineOutcome()
    assert outcome.raised == []
    assert outcome.ended == []
    assert outcome.contributors == []
