"""Tests for FrameRing: capacity by seconds, eviction, dump order, thread safety."""

import threading

import pytest

from nanovision.media.ring import FrameRing


def test_capacity_is_seconds_times_fps():
    ring = FrameRing(fps=5.0, seconds=2.0)
    assert ring.capacity == 10
    tiny = FrameRing(fps=0.1, seconds=1.0)
    assert tiny.capacity == 2  # minimum capacity floor


def test_capacity_rejects_non_positive():
    with pytest.raises(ValueError):
        FrameRing(fps=0.0, seconds=2.0)
    with pytest.raises(ValueError):
        FrameRing(fps=5.0, seconds=0.0)


def test_append_evicts_oldest():
    ring = FrameRing(fps=5.0, seconds=2.0)  # capacity 10
    for i in range(20):
        ring.append(ts=100.0 + i * 0.2, jpeg=b"f%d" % i)
    assert len(ring) == 10
    frames = ring.dump()
    assert len(frames) == 10
    # The 10 oldest frames must have been evicted.
    assert frames[0][0] == pytest.approx(102.0)
    assert frames[-1][0] == pytest.approx(103.8)


def test_dump_is_oldest_first():
    ring = FrameRing(fps=2.0, seconds=3.0)
    stamps = [9.0, 3.0, 6.0, 12.0]  # appended out of order on purpose
    for ts in stamps:
        ring.append(ts, b"x")
    dumped = ring.dump()
    assert [ts for ts, _ in dumped] == sorted(stamps)


def test_dump_since_ts_filters():
    ring = FrameRing(fps=10.0, seconds=2.0)
    for i in range(10):
        ring.append(ts=float(i), jpeg=b"f%d" % i)
    recent = ring.dump(since_ts=5.0)
    assert [ts for ts, _ in recent] == [5.0, 6.0, 7.0, 8.0, 9.0]
    assert ring.dump(since_ts=None) == ring.dump()
    assert ring.dump(since_ts=100.0) == []


def test_span_and_clear():
    ring = FrameRing(fps=10.0, seconds=5.0)
    assert ring.span() == 0.0  # empty
    ring.append(10.0, b"a")
    assert ring.span() == 0.0  # single frame
    ring.append(13.5, b"b")
    assert ring.span() == pytest.approx(3.5)
    ring.clear()
    assert len(ring) == 0
    assert ring.span() == 0.0


def test_dump_returns_snapshot_not_alias():
    ring = FrameRing(fps=1.0, seconds=2.0)
    ring.append(1.0, b"a")
    snapshot = ring.dump()
    ring.append(2.0, b"b")
    assert len(snapshot) == 1, "dump must be an isolated copy"


def test_thread_safety_smoke():
    ring = FrameRing(fps=10.0, seconds=60.0, max_frames=600)  # capacity 600
    errors: list[BaseException] = []

    def worker(seed: int) -> None:
        try:
            for i in range(250):
                ring.append(ts=float(seed * 10_000 + i), jpeg=bytes([seed]) * 16)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(ring) == 600  # 1000 appends, bounded ring
    stamps = [ts for ts, _ in ring.dump()]
    assert stamps == sorted(stamps), "concurrent appends must keep a consistent snapshot"
