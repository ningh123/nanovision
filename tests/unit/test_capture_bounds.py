"""CaptureManager/source bounds tests.

(d) ``CaptureManager._zombies`` is a bounded deque (maxlen 32) that prunes
    finished threads on release — 100 stuck releases must keep the history
    at <= 32 entries with the oldest dropped.
(e) RTSP transport comes from ``settings.rtsp_transport`` (build_source);
    ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` is applied once, process-global, and a
    later differing transport warns once (documented OpenCV limitation).
"""

import logging
import threading
import time

import pytest

from nanovision.cameras import source as source_mod
from nanovision.cameras.source import CaptureManager, _Worker, build_source
from nanovision.config import Settings
from nanovision.models import Camera, OnvifConfig

# ---------------------------------------------------------------------------
# (d) zombie bookkeeping bound
# ---------------------------------------------------------------------------


def _stuck_worker(camera_id: str, seconds: float = 5.0) -> _Worker:
    camera = Camera(id=camera_id, name=camera_id, source_kind="synthetic", source_url="yard")
    worker = _Worker(camera, ("synthetic", "yard"), source_mod.LatestFrame())
    # A thread that ignores the stop event for a while (simulating a stuck
    # RTSP read that outlives the join timeout).
    worker.thread = threading.Thread(target=lambda: time.sleep(seconds), daemon=True)
    worker.thread.start()
    return worker


def test_zombies_bounded_at_32_with_oldest_dropped():
    manager = CaptureManager(Settings(), join_timeout=0.01)
    first = _stuck_worker("cam-first")
    manager._join(first)  # parks the first zombie
    assert len(manager._zombies) == 1
    assert manager._zombies[0] is first

    for i in range(100):
        manager._join(_stuck_worker(f"cam-{i}"))

    assert len(manager._zombies) == 32, "zombie history must be capped at 32"
    assert all(z is not first for z in manager._zombies), "oldest zombie must have been dropped"


def test_zombie_prune_releases_finished_threads():
    manager = CaptureManager(Settings(), join_timeout=0.01)
    finishing = _stuck_worker("cam-finishing", seconds=0.05)
    manager._join(finishing)
    assert len(manager._zombies) == 1
    # Let the thread die, then park another stuck worker: the prune-on-release
    # pass removes the finished zombie before appending the new one.
    finishing.thread.join(timeout=2.0)
    assert not finishing.thread.is_alive()
    stuck = _stuck_worker("cam-stuck")
    manager._join(stuck)
    assert list(manager._zombies) == [stuck], "finished zombies are pruned on the next release"


# ---------------------------------------------------------------------------
# (e) RTSP transport from settings
# ---------------------------------------------------------------------------


@pytest.fixture()
def fresh_ffmpeg_state(monkeypatch):
    """Reset the module-level once-guard so each test exercises the real path."""
    monkeypatch.setattr(source_mod, "_FFMPEG_ENV_SET", False)
    monkeypatch.setattr(source_mod, "_FFMPEG_ENV_TRANSPORT", None)
    monkeypatch.setattr(source_mod, "_TRANSPORT_MISMATCH_WARNED", set())
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    yield
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)


def test_build_source_uses_settings_transport(fresh_ffmpeg_state):
    settings = Settings(rtsp_transport="udp")
    camera = Camera(name="cam", source_kind="rtsp", source_url="rtsp://example/stream")
    src = build_source(camera, settings)
    assert src.transport == "udp"


def test_build_source_onvif_uses_settings_transport(fresh_ffmpeg_state):
    settings = Settings(rtsp_transport="tcp")
    camera = Camera(
        name="cam",
        source_kind="onvif",
        source_url="rtsp://example/stream",
        onvif=OnvifConfig(endpoint="http://example/onvif", stream_uri="rtsp://example/stream"),
    )
    src = build_source(camera, settings)
    assert src.transport == "tcp"


def test_ffmpeg_options_applied_once_process_global(fresh_ffmpeg_state):
    source_mod._ensure_ffmpeg_options("udp")
    assert source_mod.os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == "rtsp_transport;udp"
    source_mod._ensure_ffmpeg_options("udp")  # second call is a no-op
    assert source_mod.os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == "rtsp_transport;udp"


def test_transport_mismatch_warns_once(fresh_ffmpeg_state, caplog):
    source_mod._ensure_ffmpeg_options("tcp")
    with caplog.at_level(logging.WARNING, logger="nanovision.cameras.source"):
        source_mod._ensure_ffmpeg_options("udp")
        source_mod._ensure_ffmpeg_options("udp")
    warnings = [r for r in caplog.records if "process-global" in r.getMessage()]
    assert len(warnings) == 1, "the mismatch warning must be emitted exactly once per transport"
    # The env keeps the FIRST applied value (documented OpenCV behavior).
    assert source_mod.os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == "rtsp_transport;tcp"
