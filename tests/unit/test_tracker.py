"""Tests for NullTracker and SupervisionTracker (backend-guarded)."""

import pytest

from nanovision.inference.tracker import NullTracker, SupervisionTracker, build_tracker
from nanovision.models import Detection


def person(conf=0.9, bbox=(0.2, 0.4, 0.3, 0.6)) -> Detection:
    return Detection(label="person", confidence=conf, bbox=bbox)


def moving_person(i: int) -> Detection:
    """A box marching to the right: +0.05 normalized x per frame."""
    x = 0.2 + 0.05 * i
    return Detection(label="person", confidence=0.9, bbox=(x, 0.4, x + 0.1, 0.6))


def needs_backend(tracker: SupervisionTracker):
    if tracker._backend is None:
        pytest.skip("no tracking backend available (supervision ByteTrack / ultralytics BYTETracker)")


# -- NullTracker -------------------------------------------------------------


def test_null_tracker_fresh_ids_each_frame():
    tracker = NullTracker()
    first = tracker.update([person(), person(bbox=(0.5, 0.5, 0.7, 0.8))], ts=0.0, width=960, height=540)
    assert [t.track_id for t in first] == [1, 2]
    second = tracker.update([person()], ts=0.1, width=960, height=540)
    assert [t.track_id for t in second] == [1]  # ids restart every frame
    assert all(t.velocity == (0.0, 0.0) and t.age == 0.0 for t in first + second)


def test_build_tracker_kinds():
    assert isinstance(build_tracker("none"), NullTracker)
    assert isinstance(build_tracker(), SupervisionTracker)
    assert isinstance(build_tracker("bytetrack"), SupervisionTracker)


# -- SupervisionTracker --------------------------------------------------------


def test_stable_track_id_and_velocity_sign():
    tracker = SupervisionTracker(names={0: "person"}, frame_rate=10)
    needs_backend(tracker)
    ids = []
    vx = []
    for i in range(6):
        tracks = tracker.update([moving_person(i)], ts=0.1 * i, width=960, height=540)
        assert len(tracks) == 1, f"frame {i}: expected exactly one live track"
        ids.append(tracks[0].track_id)
        vx.append(tracks[0].velocity[0])
    assert len(set(ids)) == 1, f"track id changed across frames: {ids}"
    assert vx[-1] > 0.05, f"rightward motion should give positive vx, got {vx}"


def test_track_age_grows():
    tracker = SupervisionTracker(names={0: "person"}, frame_rate=10)
    needs_backend(tracker)
    tracks = tracker.update([moving_person(0)], ts=1.0, width=960, height=540)
    assert tracks[0].age == pytest.approx(0.0, abs=0.05)
    tracks = tracker.update([moving_person(1)], ts=1.5, width=960, height=540)
    assert tracks[0].age == pytest.approx(0.5, abs=0.1)


def test_stale_bookkeeping_dropped():
    tracker = SupervisionTracker(names={0: "person"}, frame_rate=10)
    needs_backend(tracker)
    first = tracker.update([person()], ts=0.0, width=960, height=540)
    assert first
    first_id = first[0].track_id
    # Far-future tick without detections: entries past the 5s window are pruned.
    tracker.update([], ts=100.0, width=960, height=540)
    assert first_id not in tracker._tracks
    assert tracker._tracks == {}


def test_zero_size_boxes_ignored():
    tracker = SupervisionTracker(names={0: "person"}, frame_rate=10)
    needs_backend(tracker)
    degenerate = Detection(label="person", confidence=0.9, bbox=(0.5, 0.5, 0.5, 0.5))
    assert tracker.update([degenerate], ts=0.0, width=960, height=540) == []


def test_reset_clears_state():
    tracker = SupervisionTracker(names={0: "person"}, frame_rate=10)
    needs_backend(tracker)
    tracker.update([person()], ts=0.0, width=960, height=540)
    assert tracker._tracks
    tracker.reset()
    assert tracker._tracks == {}
    # Still functional after a reset.
    tracks = tracker.update([moving_person(0)], ts=10.0, width=960, height=540)
    assert tracks


def test_boxes_renormalized():
    tracker = SupervisionTracker(names={0: "person"}, frame_rate=10)
    needs_backend(tracker)
    tracks = tracker.update([moving_person(0)], ts=0.0, width=960, height=540)
    for t in tracks:
        assert all(0.0 <= v <= 1.0 for v in t.bbox)
