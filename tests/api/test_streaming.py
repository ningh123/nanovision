"""StreamHub unit tests + MJPEG/snapshot HTTP flows.

The hub unit tests always run (streaming.py is server-owned). The HTTP flows
need the camera registry, so they skip individually while the domain modules
are still being written in parallel.
"""

from __future__ import annotations

import asyncio
import importlib
import time

import pytest

from nanovision.server.streaming import StreamHub


def _module_available(name: str) -> bool:
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return True


REGISTRY_AVAILABLE = _module_available("nanovision.cameras.registry")

# Minimal JPEG-shaped bytes (SOI ... EOI); nothing decodes them.
FRAME_A = b"\xff\xd8\xff\xe0" + b"\x00" * 16 + b"\xff\xd9"
FRAME_B = b"\xff\xd8\xff\xe1" + b"\x00" * 16 + b"\xff\xd9"

requires_registry = pytest.mark.skipif(
    not REGISTRY_AVAILABLE, reason="nanovision.cameras.registry not available yet"
)


# ---------------------------------------------------------------------------
# StreamHub unit tests (no HTTP)
# ---------------------------------------------------------------------------


async def test_hub_update_and_stream():
    hub = StreamHub()
    handle = hub.attach("cam-1")
    received: list[bytes] = []

    async def consume():
        async for jpeg in hub.stream_jpegs("cam-1", handle, max_fps=10):
            received.append(jpeg)
            if len(received) >= 2:
                break

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    hub.update_jpeg("cam-1", FRAME_A, 1.0)
    await asyncio.sleep(0.05)
    hub.update_jpeg("cam-1", FRAME_B, 2.0)
    await asyncio.wait_for(task, timeout=3.0)
    assert received[0] == FRAME_A
    assert received[1] == FRAME_B
    hub.detach("cam-1", handle)
    assert hub.clients("cam-1") == 0


async def test_hub_latest_accessors():
    hub = StreamHub()
    assert hub.latest_annotated("cam-x") is None
    assert hub.latest_raw("cam-x") is None

    handle = hub.attach("cam-x", annotated=True)
    hub.update_jpeg("cam-x", FRAME_A, 1.0)
    assert hub.latest_annotated("cam-x") == FRAME_A
    assert hub.latest_raw("cam-x") is None

    hub.update_raw("cam-x", FRAME_B, 2.0)
    assert hub.latest_raw("cam-x") == FRAME_B
    assert hub.raw_snapshot("cam-x") == FRAME_B  # SPEC alias

    assert hub.clients("cam-x") == 1
    hub.detach("cam-x", handle)
    assert hub.clients("cam-x") == 0
    # latest frames survive detach
    assert hub.latest_annotated("cam-x") == FRAME_A

    stats = hub.stats()
    assert isinstance(stats, dict)
    assert stats["per_camera"]["cam-x"]["has_annotated"] is True


async def test_hub_drop_oldest_keeps_queue_small():
    hub = StreamHub()
    handle = hub.attach("cam-2", annotated=False)
    received: list[bytes] = []

    async def consume():
        async for jpeg in hub.stream_jpegs("cam-2", handle, max_fps=None):
            received.append(jpeg)
            break

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    for i in range(10):  # would overflow a plain queue
        hub.update_raw("cam-2", FRAME_A + bytes([i]), float(i))
    await asyncio.wait_for(task, timeout=3.0)
    assert received, "consumer did not receive any frame"
    hub.detach("cam-2", handle)


async def test_hub_stream_ends_after_detach():
    hub = StreamHub()
    handle = hub.attach("cam-3")
    hub.update_jpeg("cam-3", FRAME_A, 1.0)
    frames: list[bytes] = []

    async def consume():
        async for jpeg in hub.stream_jpegs("cam-3", handle, max_fps=None):
            frames.append(jpeg)
            if len(frames) >= 1:
                hub.detach("cam-3", handle)

    await asyncio.wait_for(consume(), timeout=3.0)
    assert frames == [FRAME_A]


# ---------------------------------------------------------------------------
# HTTP streaming endpoints (need the camera registry)
# ---------------------------------------------------------------------------


def _create_camera(client, name="Stream Cam"):
    response = client.post(
        "/api/v1/cameras",
        json={"name": name, "source_kind": "synthetic", "source_url": "street"},
    )
    assert response.status_code == 201, response.text
    return response.json()


@requires_registry
def test_mjpeg_stream_first_chunk(client, state):
    camera = _create_camera(client)
    camera_id = camera["id"]
    state.stream_hub.update_jpeg(camera_id, FRAME_A, time.time())

    with client.stream("GET", f"/api/v1/cameras/{camera_id}/stream.mjpeg") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("multipart/x-mixed-replace")
        assert "boundary=frame" in response.headers["content-type"]
        buffer = b""
        for chunk in response.iter_bytes():
            buffer += chunk
            if b"\xff\xd9" in buffer:  # JPEG EOI: one full frame arrived
                break
    assert b"--frame" in buffer
    assert b"Content-Type: image/jpeg" in buffer
    assert FRAME_A in buffer


@requires_registry
def test_snapshot_409_then_200_after_update(client, state):
    camera = _create_camera(client)
    camera_id = camera["id"]

    offline = client.get(f"/api/v1/cameras/{camera_id}/snapshot.jpg")
    assert offline.status_code == 409
    assert offline.json()["error"]["code"] == "camera_offline"

    state.stream_hub.update_jpeg(camera_id, FRAME_A, time.time())
    annotated = client.get(f"/api/v1/cameras/{camera_id}/snapshot.jpg")
    assert annotated.status_code == 200
    assert annotated.headers["content-type"] == "image/jpeg"
    assert annotated.content.startswith(b"\xff\xd8")

    state.stream_hub.update_raw(camera_id, FRAME_B, time.time())
    raw = client.get(f"/api/v1/cameras/{camera_id}/snapshot.jpg?overlay=0")
    assert raw.status_code == 200
    assert raw.content == FRAME_B


@requires_registry
def test_mjpeg_raw_overlay(client, state):
    camera = _create_camera(client, name="Raw Cam")
    camera_id = camera["id"]
    state.stream_hub.update_raw(camera_id, FRAME_B, time.time())

    with client.stream(
        "GET", f"/api/v1/cameras/{camera_id}/stream.mjpeg?overlay=0"
    ) as response:
        assert response.status_code == 200
        buffer = b""
        for chunk in response.iter_bytes():
            buffer += chunk
            if b"\xff\xd9" in buffer:
                break
    assert FRAME_B in buffer
