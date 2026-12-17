"""Sink-side edge cases: WHICH samples survive a drop-oldest queue burst
across cameras, and per-camera "new samples only" WS publication semantics.
"""

from __future__ import annotations

from nanovision.db import Database
from nanovision.metrics.sink import MetricSink
from nanovision.metrics.store import MetricsStore

BASE = 1_800_000_000.0


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class FakeBus:
    def __init__(self) -> None:
        self.published: list[dict] = []

    def publish_threadsafe(self, message) -> None:
        self.published.append(message)


def test_queue_burst_drops_globally_oldest_across_cameras(tmp_path):
    """The queue is a single FIFO: under a cross-camera burst the OLDEST
    samples die first regardless of camera, and only the newest tail of the
    last producer survives."""
    store = MetricsStore(Database(tmp_path / "m.db"), max_rate=10_000)
    sink = MetricSink(store, start=False, queue_maxsize=4)
    # cam_a emits first (its samples become the globally oldest), cam_b bursts last.
    for i in range(6):
        sink.emit("cam_a", "r", "k", float(i), BASE + i)
    for i in range(6):
        sink.emit("cam_b", "r", "k", float(100 + i), BASE + i)
    assert sink.stats()["queue_size"] == 4
    assert sink.stats()["queue_dropped"] == 8
    sink.close()  # drains the queue into the store
    values = sorted(
        r["value"] for r in store._db.query("SELECT value FROM metrics")
    )
    cameras = {r["camera_id"] for r in store._db.query("SELECT camera_id FROM metrics")}
    # cam_a was fully dropped (globally oldest); cam_b keeps its newest four.
    assert cameras == {"cam_b"}
    assert values == [102.0, 103.0, 104.0, 105.0]


def test_publish_skips_cameras_without_new_samples(tmp_path):
    """'New samples only': a camera whose tail exists but had no new samples
    in this window is never published again (no stale re-publish)."""
    store = MetricsStore(Database(tmp_path / "m.db"), max_rate=10_000)
    bus = FakeBus()
    clock = FakeClock()
    sink = MetricSink(
        store,
        bus=bus,
        publish_interval=1.0,
        start=False,
        clock=clock,
    )
    sink.emit("cam_quiet", "r", "k", 1.0, BASE)
    sink._cycle()  # drains cam_quiet into the store (publish deadline not yet due)
    clock.t += 1.1
    sink._cycle()  # publishes cam_quiet once
    assert [m["camera_id"] for m in bus.published] == ["cam_quiet"]
    bus.published.clear()
    clock.t += 1.1
    sink._cycle()  # no new samples anywhere -> pending set empty -> silence
    assert bus.published == []
    # A fresh sample on another camera publishes ONLY that camera.
    sink.emit("cam_active", "r", "k", 5.0, BASE + 10)
    clock.t += 1.1
    sink._cycle()
    assert [m["camera_id"] for m in bus.published] == ["cam_active"]
    # The quiet camera's stale tail value is not carried in the active camera's message.
    assert bus.published[0]["series"]["k"]["v"] == 5.0
