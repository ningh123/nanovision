"""Unit tests for the bus 'metrics' coalescing and the overflowed-subscriber GC."""

from __future__ import annotations

import asyncio
import logging
import time

import pytest

from nanovision.events import bus as bus_module
from nanovision.events.bus import BusOverflowError, EventBus, coalesce_key, topic_for

TS = "2026-01-01T00:00:00.000Z"


def metrics_message(camera_id: str, seq: int) -> dict:
    return {
        "v": 1,
        "type": "metrics",
        "ts": TS,
        "camera_id": camera_id,
        "seq": seq,
        "series": {"zone.count": {"v": seq, "ts": 1.0}},
    }


def event_message(event_id: str) -> dict:
    return {"v": 1, "type": "event.created", "ts": TS, "event": {"id": event_id}}


async def drain(bus: EventBus, sub_id: int, timeout: float = 0.05) -> list[dict]:
    items = []
    while True:
        item = await bus.next(sub_id, timeout=timeout)
        if item is None:
            return items
        items.append(item)


# --------------------------------------------------------------------------
# metrics is a coalescable type keyed (type, camera_id)
# --------------------------------------------------------------------------


def test_metrics_in_coalescable_types():
    assert "metrics" in bus_module.COALESCABLE_TYPES
    assert "metrics" in EventBus.COALESCABLE


def test_metrics_coalesce_key_per_camera():
    assert coalesce_key(metrics_message("cam1", 1)) == ("metrics", "cam1")
    assert coalesce_key(metrics_message("cam2", 2)) == ("metrics", "cam2")
    assert coalesce_key({"type": "metrics"}) is None  # no camera id -> no key


def test_metrics_topic_is_metrics():
    assert topic_for(metrics_message("cam1", 1)) == "metrics"


async def test_metrics_coalesce_collapses_per_camera():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()
    for seq in range(5):
        await bus.publish(metrics_message("cam1", seq))
    await bus.publish(metrics_message("cam2", 100))
    received = await drain(bus, sub_id)
    # cam1 collapses to the newest instance (in place); cam2 is a separate key.
    assert [m["camera_id"] for m in received] == ["cam1", "cam2"]
    assert received[0]["seq"] == 4
    assert received[1]["seq"] == 100


async def test_metrics_topic_subscription_receives_metrics_not_detections():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe(topics={"metrics"})
    await bus.publish(metrics_message("cam1", 1))
    await bus.publish({"v": 1, "type": "detections", "ts": TS, "camera_id": "cam1"})
    await bus.publish({"v": 1, "type": "camera.status", "ts": TS, "camera": {"id": "cam1"}})
    received = await drain(bus, sub_id)
    assert [m["type"] for m in received] == ["metrics"]


async def test_metrics_coalesce_works_when_queue_full():
    """Coalescable messages replace even on a full queue: never overflow."""
    bus = EventBus(max_queue=2)
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe(topics={"metrics"})
    for seq in range(20):
        await bus.publish(metrics_message("cam1", seq))
    received = await drain(bus, sub_id)
    # All 20 share one coalescing key: only the newest survives (queue of 1).
    assert len(received) == 1
    assert received[-1]["seq"] == 19
    # Coalescable load never marks the subscriber overflowed.
    assert not bus._subs[sub_id].overflowed


# --------------------------------------------------------------------------
# Overflowed-subscriber GC (reaper on fan-out)
# --------------------------------------------------------------------------


async def _make_overflowed_subscriber(bus: EventBus) -> int:
    sub_id = bus.subscribe()
    for _ in range(bus._max_queue + 1):
        await bus.publish(event_message("ev"))  # protected type -> overflow
    assert bus._subs[sub_id].overflowed
    return sub_id


async def test_overflow_gc_after_ttl(monkeypatch):
    bus = EventBus(max_queue=2, overflow_ttl_seconds=60.0)
    bus.set_loop(asyncio.get_running_loop())
    sub_id = await _make_overflowed_subscriber(bus)
    assert bus.subscriber_count() == 1

    fake_now = time.monotonic() + 61.0  # past the 60s TTL
    monkeypatch.setattr(bus_module, "_mono", lambda: fake_now)
    await bus.publish(metrics_message("cam1", 1))  # fan-out runs the reaper
    assert bus.subscriber_count() == 0
    # Unknown subscriber after GC: next() returns None instead of raising.
    assert await bus.next(sub_id, timeout=0.01) is None


async def test_overflow_kept_within_ttl(monkeypatch):
    bus = EventBus(max_queue=2, overflow_ttl_seconds=60.0)
    bus.set_loop(asyncio.get_running_loop())
    await _make_overflowed_subscriber(bus)
    fake_now = time.monotonic() + 1.0  # well within the 60s TTL
    monkeypatch.setattr(bus_module, "_mono", lambda: fake_now)
    await bus.publish(metrics_message("cam1", 1))
    assert bus.subscriber_count() == 1  # not reaped yet


async def test_overflow_gc_logs(monkeypatch, caplog):
    bus = EventBus(max_queue=2, overflow_ttl_seconds=0.0)  # ttl 0 -> immediate
    bus.set_loop(asyncio.get_running_loop())
    await _make_overflowed_subscriber(bus)
    with caplog.at_level(logging.INFO, logger="nanovision.events.bus"):
        monkeypatch.setattr(bus_module, "_mono", lambda: time.monotonic() + 999.0)
        await bus.publish(metrics_message("cam1", 1))
    assert bus.subscriber_count() == 0
    assert any("garbage-collected" in r.getMessage() for r in caplog.records)


async def test_next_raises_bus_overflow_before_gc():
    """next() keeps raising BusOverflowError until the reaper removes the sub."""
    bus = EventBus(max_queue=2, overflow_ttl_seconds=3600.0)
    bus.set_loop(asyncio.get_running_loop())
    sub_id = await _make_overflowed_subscriber(bus)
    with pytest.raises(BusOverflowError):
        await bus.next(sub_id, timeout=0.01)
    assert bus.subscriber_count() == 1
    # unsubscribe still works independently of the reaper
    bus.unsubscribe(sub_id)
    assert bus.subscriber_count() == 0
