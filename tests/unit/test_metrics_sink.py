"""Unit tests for MetricSink: queue drop-oldest, __call__ contract, WS publish
throttle + coalescable shape, flush cadence (fake clock), close.

Metrics retention is owned by the storage retention worker (storage_ops), not
by the sink: the sink no longer has its own purge loop."""

from __future__ import annotations

import threading
import time

import pytest

from nanovision.db import Database
from nanovision.metrics.sink import MetricSink
from nanovision.metrics.store import MetricsStore

BASE = 1_800_000_000.0


class FakeClock:
    """Deterministic monotonic clock the tests advance manually."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class FakeBus:
    """Records publish_threadsafe calls (the only bus surface the sink uses)."""

    def __init__(self) -> None:
        self.published: list[dict] = []
        self.lock = threading.Lock()

    def publish_threadsafe(self, message: dict) -> None:
        with self.lock:
            self.published.append(dict(message))

    def messages(self) -> list[dict]:
        with self.lock:
            return list(self.published)


@pytest.fixture()
def db(tmp_path):
    return Database(tmp_path / "sink.db")


@pytest.fixture()
def store(db):
    return MetricsStore(db, max_rate=10_000)


def _wait_until(predicate, timeout=3.0, interval=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# --------------------------------------------------------------------------
# Engine call surface
# --------------------------------------------------------------------------


def test_call_is_engine_contract(store):
    """The engine calls the sink as a plain callable with this exact arity."""
    sink = MetricSink(store, start=False)
    sink("cam1", "rule-1", "zone.count", 3.0, BASE, False)  # positional, no kwargs
    assert sink._queue.qsize() == 1
    camera_id, rule_id, key, value, ts, accumulate = sink._queue.get_nowait()
    assert (camera_id, rule_id, key, value, ts, accumulate) == (
        "cam1",
        "rule-1",
        "zone.count",
        3.0,
        BASE,
        False,
    )


def test_record_and_emit_aliases(store):
    sink = MetricSink(store, start=False)
    sink.record("cam1", None, "k", 1.0, BASE)
    sink.emit("cam1", None, "k", 2.0, BASE + 1, True)
    assert sink._queue.qsize() == 2


def test_emit_never_raises(store):
    sink = MetricSink(store, start=False)
    # Garbage values must not raise; uncoercible samples are dropped silently.
    sink.emit(None, None, None, None, None, None)
    sink.emit("cam1", None, "k", 1.0, BASE)  # a valid sample still queues fine
    assert sink._queue.qsize() == 1


# --------------------------------------------------------------------------
# Queue drop-oldest under load
# --------------------------------------------------------------------------


def test_queue_drop_oldest_under_load(store, db):
    sink = MetricSink(store, start=False, queue_maxsize=3)
    for i in range(10):
        sink.emit("cam1", "r1", "k", float(i), BASE + i)
    assert sink._queue.qsize() == 3
    assert sink.stats()["queue_dropped"] == 7
    # close() drains the queue into the store: newest samples survive.
    sink.close()
    rows = db.query("SELECT value FROM metrics ORDER BY value")
    assert [r["value"] for r in rows] == [7.0, 8.0, 9.0]


# --------------------------------------------------------------------------
# Flusher thread: drain + flush
# --------------------------------------------------------------------------


def test_flusher_drains_and_flushes(store, db):
    sink = MetricSink(store, start=False, flush_seconds=0.1, poll_seconds=0.05)
    sink.start()
    try:
        sink.emit("cam1", "r1", "zone.count", 5.0, BASE)
        sink.emit("cam1", "r1", "zone.count", 7.0, BASE + 1)
        assert _wait_until(lambda: db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 2)
        # 1m rollup written too.
        agg = db.query_one("SELECT * FROM metrics_1m")
        assert agg is not None and agg["n"] == 2
    finally:
        sink.close()


def test_close_flushes_pending_and_stops_thread(store, db):
    sink = MetricSink(store, start=False)
    sink.start()
    sink.emit("cam1", "r1", "k", 1.0, BASE)
    sink.close()
    # close() flushed the queued sample even though no flush cadence elapsed.
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 1
    assert not sink.stats()["thread_alive"]
    sink.emit("cam1", "r1", "k", 2.0, BASE + 1)  # after close: never raises
    sink.close()  # idempotent


def test_flush_cadence_fake_clock(store, db):
    """Fake-clock drive of _cycle: samples flush exactly on the 2s cadence."""
    clock = FakeClock()
    sink = MetricSink(
        store,
        start=False,
        flush_seconds=2.0,
        publish_interval=999.0,
        clock=clock,
    )
    sink.emit("cam1", "r1", "k", 1.0, BASE)
    sink._cycle()  # drained into store, flush deadline not reached yet
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 0
    assert store.stats()["buffered"] == 1
    clock.t += 2.1  # past the flush deadline
    sink._cycle()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 1


# --------------------------------------------------------------------------
# WS publication: throttle + coalescable shape
# --------------------------------------------------------------------------


def test_publish_shape_and_throttle(store):
    bus = FakeBus()
    clock = FakeClock()
    sink = MetricSink(
        store,
        bus=bus,
        publish_interval=1.0,
        flush_seconds=999.0,
        start=False,
        clock=clock,
    )
    sink.emit("cam1", "r1", "zone.count", 3.0, BASE)
    sink.emit("cam2", "r1", "zone.count", 4.0, BASE)
    clock.t += 1.1
    sink._cycle()
    clock.t += 1.1
    sink._cycle()  # no new samples: no second publication
    messages = bus.messages()
    assert len(messages) == 2  # one per camera
    by_cam = {m["camera_id"]: m for m in messages}
    assert set(by_cam) == {"cam1", "cam2"}
    msg = by_cam["cam1"]
    assert msg["v"] == 1
    assert msg["type"] == "metrics"
    assert isinstance(msg["ts"], str) and msg["ts"].endswith("Z")  # RFC 3339
    assert msg["series"]["zone.count"] == {"v": 3.0, "ts": BASE}


def test_publish_is_coalescable_per_camera(store):
    bus = FakeBus()
    clock = FakeClock()
    sink = MetricSink(
        store,
        bus=bus,
        publish_interval=1.0,
        start=False,
        clock=clock,
    )
    sink.emit("cam1", "r1", "k", 1.0, BASE)
    clock.t += 1.1
    sink._cycle()
    from nanovision.events.bus import coalesce_key, topic_for

    message = bus.messages()[0]
    assert coalesce_key(message) == ("metrics", "cam1")  # bus coalescing key
    assert topic_for(message) == "metrics"  # subscribable topic


def test_publish_accumulate_shows_running_total(store):
    bus = FakeBus()
    clock = FakeClock()
    sink = MetricSink(
        store,
        bus=bus,
        publish_interval=1.0,
        start=False,
        clock=clock,
    )
    sink.emit("cam1", "r1", "counting.count_in", 2.0, BASE, True)
    sink.emit("cam1", "r1", "counting.count_in", 3.0, BASE + 1, True)
    clock.t += 1.1
    sink._cycle()  # drains both; flush deadline far away
    clock.t += 1.1
    sink._cycle()  # publish happens here (latest shows the running total)
    message = bus.messages()[0]
    assert message["series"]["counting.count_in"]["v"] == 5.0  # running total


def test_publish_throttles_to_interval(store):
    bus = FakeBus()
    clock = FakeClock()
    sink = MetricSink(
        store,
        bus=bus,
        publish_interval=1.0,
        start=False,
        clock=clock,
    )
    # Continuous emission every cycle for 5 "seconds" of fake time.
    for i in range(10):
        sink.emit("cam1", "r1", "k", float(i), BASE + i)
        clock.t += 0.5
        sink._cycle()
    # 1.0 s interval over 5.0 s: at most 6 publications (first + 5).
    assert len(bus.messages()) <= 6
    assert len(bus.messages()) >= 2


def test_no_bus_skips_publish(store, db):
    sink = MetricSink(store, bus=None, start=False)
    sink.emit("cam1", "r1", "k", 1.0, BASE)
    sink._cycle()
    sink.close()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 1  # flushed fine


# --------------------------------------------------------------------------
# Retention is owned by the storage worker; the sink must not purge
# --------------------------------------------------------------------------


def test_sink_does_not_purge_old_rows(store, db):
    """Ancient rows survive sink cycles: storage_ops owns metrics retention."""
    ancient = time.time() - 10_000
    db.execute(
        "INSERT INTO metrics (camera_id, rule_id, key, value, ts) VALUES (?,?,?,?,?)",
        ("cam1", "r1", "ancient", 1.0, ancient),
    )
    db.execute(
        "INSERT INTO metrics_1m (camera_id, key, bucket, vmin, vmax, vavg, vlast, n) "
        "VALUES (?,?,?,?,?,?,?,?)",
        ("cam1", "ancient", int(ancient), 1.0, 1.0, 1.0, 1.0, 1),
    )
    clock = FakeClock()
    sink = MetricSink(store, start=False, clock=clock)
    clock.t += 10_000.0
    sink._cycle()
    sink._cycle()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 1
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics_1m")["n"] == 1


# --------------------------------------------------------------------------
# Thread behaviour
# --------------------------------------------------------------------------


def test_thread_is_named_nv_metrics_and_daemon(store):
    sink = MetricSink(store, start=False)
    sink.start()
    try:
        assert sink.stats()["thread_alive"]
    finally:
        sink.close()
    thread = sink._thread
    assert thread is not None and thread.name == "nv-metrics"
    assert thread.daemon


def test_start_is_idempotent(store):
    sink = MetricSink(store, start=False)
    sink.start()
    thread_first = sink._thread
    sink.start()
    assert sink._thread is thread_first
    sink.close()
