"""Unit tests for the asyncio event bus."""

from __future__ import annotations

import asyncio
import threading

import pytest

from nanovision.events.bus import BusOverflowError, EventBus

TS = "2026-01-01T00:00:00.000Z"


def message(message_type: str, **extra) -> dict:
    return {"v": 1, "type": message_type, "ts": TS, **extra}


def status_message(camera_id: str, seq: int) -> dict:
    return {
        "v": 1,
        "type": "camera.status",
        "ts": TS,
        "seq": seq,
        "camera": {"id": camera_id, "name": f"cam {camera_id}"},
    }


async def drain(bus: EventBus, sub_id: int, timeout: float = 0.05) -> list[dict]:
    """Collect whatever is currently queued for a subscriber."""
    items = []
    while True:
        item = await bus.next(sub_id, timeout=timeout)
        if item is None:
            return items
        items.append(item)


# --------------------------------------------------------------------------
# Basics
# --------------------------------------------------------------------------


async def test_subscribe_and_receive_publish():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()
    assert bus.subscriber_count() == 1

    await bus.publish(message("event.created", event={"id": "e1"}))
    received = await bus.next(sub_id, timeout=1.0)
    assert received is not None
    assert received["type"] == "event.created"
    assert received["event"]["id"] == "e1"

    # queue is now empty; timeout yields None
    assert await bus.next(sub_id, timeout=0.05) is None


async def test_next_unknown_subscriber_returns_none():
    bus = EventBus()
    assert await bus.next(999, timeout=0.01) is None


async def test_unsubscribe_stops_delivery():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()

    bus.unsubscribe(sub_id)
    assert bus.subscriber_count() == 0
    await bus.publish(message("detections", camera_id="cam-1"))
    assert await bus.next(sub_id, timeout=0.05) is None
    # unknown id after unsubscribe -> None, never raises
    assert await bus.next(sub_id, timeout=0.01) is None


# --------------------------------------------------------------------------
# Topic filtering
# --------------------------------------------------------------------------


async def test_topic_filtering():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    events_only = bus.subscribe(topics={"events"})
    cameras_only = bus.subscribe(topics={"cameras"})
    everything = bus.subscribe()

    await bus.publish(message("detections", camera_id="cam-1"))
    await bus.publish(message("event.created", event={"id": "e1"}))
    await bus.publish(status_message("cam-1", 1))

    received_events = await drain(bus, events_only)
    assert [m["type"] for m in received_events] == ["event.created"]

    received_cameras = await drain(bus, cameras_only)
    assert [m["type"] for m in received_cameras] == ["camera.status"]

    received_all = await drain(bus, everything)
    assert [m["type"] for m in received_all] == [
        "detections",
        "event.created",
        "camera.status",
    ]


# --------------------------------------------------------------------------
# Coalescing
# --------------------------------------------------------------------------


async def test_coalescing_keeps_latest_per_camera():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()

    for seq in range(10):
        await bus.publish(status_message("cam-1", seq))

    received = await drain(bus, sub_id)
    assert len(received) == 1  # older ones were replaced
    assert received[0]["seq"] == 9  # and the winner is the latest


async def test_coalescing_groups_by_camera_and_type():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()

    await bus.publish(status_message("cam-1", 0))
    await bus.publish(message("detections", camera_id="cam-1", seq=0))
    await bus.publish(status_message("cam-1", 1))
    await bus.publish(message("detections", camera_id="cam-1", seq=1))
    await bus.publish(message("event.created", event={"id": "e1"}))

    received = await drain(bus, sub_id)
    assert [m["type"] for m in received] == ["camera.status", "detections", "event.created"]
    assert received[0]["seq"] == 1
    assert received[1]["seq"] == 1


async def test_coalescing_makes_room_when_full():
    bus = EventBus(max_queue=2)
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()

    await bus.publish(status_message("cam-1", 0))
    await bus.publish(message("hello"))  # queue now full (2/2)
    await bus.publish(status_message("cam-1", 1))  # replaces the older status

    received = await drain(bus, sub_id)
    # untouched message keeps its position; the status is the newer instance
    assert [m["type"] for m in received] == ["hello", "camera.status"]
    assert received[1]["seq"] == 1


# --------------------------------------------------------------------------
# Thread bridge
# --------------------------------------------------------------------------


async def test_publish_threadsafe_from_another_thread():
    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()

    def worker():
        bus.publish_threadsafe(message("stream.stats", camera_id="cam-9", fps=12.0))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    await asyncio.sleep(0.1)  # let call_soon_threadsafe callbacks run

    received = await bus.next(sub_id, timeout=1.0)
    assert received is not None
    assert received["type"] == "stream.stats"
    assert received["camera_id"] == "cam-9"


async def test_publish_threadsafe_without_loop_is_dropped():
    bus = EventBus()
    sub_id = bus.subscribe()
    bus.publish_threadsafe(message("detections", camera_id="cam-1"))
    await asyncio.sleep(0.05)
    assert await bus.next(sub_id, timeout=0.05) is None
    # subscriber itself is untouched
    assert bus.subscriber_count() == 1


# --------------------------------------------------------------------------
# Overflow
# --------------------------------------------------------------------------


async def test_overflow_closes_queue_and_next_raises():
    bus = EventBus(max_queue=2)
    bus.set_loop(asyncio.get_running_loop())
    sub_id = bus.subscribe()

    await bus.publish(message("hello", n=1))
    await bus.publish(message("hello", n=2))  # queue full
    # protected type + full queue + nothing coalescable -> overflow
    await bus.publish(message("event.created", event={"id": "e1"}))

    with pytest.raises(BusOverflowError):
        await bus.next(sub_id, timeout=0.1)
    # overflow is sticky
    with pytest.raises(BusOverflowError):
        await bus.next(sub_id, timeout=0.1)


async def test_overflowed_subscriber_skipped_but_new_ones_served():
    bus = EventBus(max_queue=1)
    bus.set_loop(asyncio.get_running_loop())
    dead = bus.subscribe()

    await bus.publish(message("hello", n=1))  # fills dead's queue (1/1)
    await bus.publish(message("event.created", event={"id": "e1"}))  # dead overflows

    alive = bus.subscribe()
    await bus.publish(message("event.created", event={"id": "e2"}))

    with pytest.raises(BusOverflowError):
        await bus.next(dead, timeout=0.05)
    received = await bus.next(alive, timeout=0.5)
    assert received is not None and received["event"]["id"] == "e2"
