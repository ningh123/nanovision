"""Integration tests for the per-camera capture manager and source factory."""

import time

import pytest

from helpers.sources import FileSource, SyntheticSource
from nanovision.cameras.source import (
    CaptureManager,
    RtspSource,
    SourceError,
    build_source,
)
from nanovision.config import Settings
from nanovision.models import Camera, OnvifConfig


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path)


@pytest.fixture
def callbacks() -> list:
    return []


@pytest.fixture
def manager(settings, callbacks):
    mgr = CaptureManager(settings, on_status=lambda cam_id, state, detail: callbacks.append((cam_id, state, detail)))
    mgr.start()
    yield mgr
    mgr.stop()


def _wait_for(cond, timeout: float, interval: float = 0.05):
    """Poll ``cond()`` until true or timeout; return the last truthy value."""
    deadline = time.monotonic() + timeout
    result = None
    while time.monotonic() < deadline:
        result = cond()
        if result:
            return result
        time.sleep(interval)
    return result


def _synthetic_camera(name: str = "Demo Street", scene: str = "street") -> Camera:
    return Camera(name=name, source_kind="synthetic", source_url=scene)


# ---------------------------------------------------------------------------
# build_source factory
# ---------------------------------------------------------------------------


def test_build_source_kinds(settings, tmp_path) -> None:
    cam = Camera(name="Lobby", source_kind="synthetic", source_url="lobby")
    src = build_source(cam, settings)
    assert isinstance(src, SyntheticSource)
    assert src.scene == "lobby"

    video = tmp_path / "v.avi"
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
    writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    cam = Camera(name="File", source_kind="file", source_url=str(video))
    assert isinstance(build_source(cam, settings), FileSource)

    cam = Camera(name="RTSP", source_kind="rtsp", source_url="rtsp://cam.local:554/main")
    assert isinstance(build_source(cam, settings), RtspSource)

    # ONVIF without a resolved stream URI is a clear SourceError.
    cam = Camera(name="Onvif", source_kind="onvif", source_url="", onvif=OnvifConfig(endpoint="http://x/onvif"))
    with pytest.raises(SourceError, match="onvif stream uri not resolved"):
        build_source(cam, settings)

    cam = Camera(
        name="Onvif",
        source_kind="onvif",
        source_url="",
        onvif=OnvifConfig(endpoint="http://x/onvif", stream_uri="rtsp://host/main"),
    )
    src = build_source(cam, settings)
    assert isinstance(src, RtspSource)
    assert src.url == "rtsp://host/main"

    # Unknown kinds fail loudly (bypass pydantic validation via model_copy).
    cam = Camera(name="Weird", source_kind="synthetic", source_url="street").model_copy(
        update={"source_kind": "usb"}
    )
    with pytest.raises(SourceError, match="unknown source kind"):
        build_source(cam, settings)


# ---------------------------------------------------------------------------
# CaptureManager end-to-end with synthetic sources
# ---------------------------------------------------------------------------


def test_ensure_produces_frames_and_online_status(manager: CaptureManager, callbacks: list) -> None:
    cam = _synthetic_camera()
    manager.ensure(cam)

    frame = _wait_for(lambda: manager.slot(cam.id).get(), timeout=3.0)
    assert frame is not None, "no frame within 3s of ensure()"
    assert frame.data.shape[2] == 3

    stats = manager.stats(cam.id)
    assert stats["state"] == "online"
    assert stats["last_frame_at"] > 0

    fps_stats = _wait_for(lambda: manager.stats(cam.id)["fps_capture"] > 0 or None, timeout=3.0)
    assert fps_stats, f"capture fps never went above zero: {manager.stats(cam.id)}"

    assert manager.alive(cam.id) is True

    states = {state for cam_id, state, _detail in callbacks if cam_id == cam.id}
    assert "online" in states
    assert "connecting" in states  # observed before the first frame


def test_remove_stops_worker_and_joins(manager: CaptureManager) -> None:
    cam = _synthetic_camera()
    manager.ensure(cam)
    frame = _wait_for(lambda: manager.slot(cam.id).get(), timeout=3.0)
    assert frame is not None

    with manager._lock:
        worker = manager._workers[cam.id]
        thread = worker.thread

    manager.remove(cam.id)
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert manager.alive(cam.id) is False
    assert manager.slot(cam.id).get() is None  # frames cleared
    stats = manager.stats(cam.id)
    assert stats["state"] == "offline"


def test_ensure_replaces_worker_on_config_change(manager: CaptureManager) -> None:
    cam = _synthetic_camera(scene="street")
    manager.ensure(cam)
    _wait_for(lambda: manager.slot(cam.id).get(), timeout=3.0)
    with manager._lock:
        thread_before = manager._workers[cam.id].thread

    # Same config: worker kept.
    manager.ensure(cam)
    with manager._lock:
        assert manager._workers[cam.id].thread is thread_before

    # Different source: worker replaced.
    manager.ensure(cam.model_copy(update={"source_url": "lobby"}))
    _wait_for(lambda: manager.slot(cam.id).get() is not None and manager.slot(cam.id).get().meta.get("scene") == "lobby", timeout=3.0)
    with manager._lock:
        thread_after = manager._workers[cam.id].thread
    assert thread_after is not thread_before

    # Worker for the new scene reports online again.
    assert _wait_for(lambda: manager.stats(cam.id)["state"] == "online", timeout=3.0)


def test_disabled_camera_gets_no_worker(manager: CaptureManager) -> None:
    cam = _synthetic_camera().model_copy(update={"enabled": False})
    manager.ensure(cam)
    time.sleep(0.3)
    assert manager.alive(cam.id) is False
    assert manager.stats(cam.id)["state"] == "offline"

    # Enabling it later starts the worker.
    manager.ensure(cam.model_copy(update={"enabled": True}))
    frame = _wait_for(lambda: manager.slot(cam.id).get(), timeout=3.0)
    assert frame is not None


def test_stop_is_idempotent_and_joins(settings) -> None:
    callbacks: list = []
    mgr = CaptureManager(settings, on_status=lambda *a: callbacks.append(a))
    mgr.start()
    mgr.start()  # no-op
    cams = [_synthetic_camera(f"Cam {i}", scene) for i, scene in enumerate(("street", "parking", "lobby"))]
    for cam in cams:
        mgr.ensure(cam)
    for cam in cams:
        assert _wait_for(lambda c=cam: mgr.slot(c.id).get(), timeout=3.0), f"{cam.name} produced no frames"

    mgr.stop()
    mgr.stop()  # idempotent
    for cam in cams:
        assert mgr.alive(cam.id) is False

    # A fresh manager instance can be started afterwards.
    mgr2 = CaptureManager(settings)
    mgr2.start()
    mgr2.stop()


def test_status_callback_receives_camera_id(manager: CaptureManager, callbacks: list) -> None:
    cam = _synthetic_camera()
    manager.ensure(cam)
    _wait_for(lambda: manager.stats(cam.id)["state"] == "online" or None, timeout=3.0)
    assert any(cid == cam.id and state == "online" for cid, state, _ in callbacks)
