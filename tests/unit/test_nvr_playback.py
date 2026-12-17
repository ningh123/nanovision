"""Unit tests for the NVR replay relay helpers (offline, no PyAV needed)."""

from __future__ import annotations

import queue
import sys
import threading
from types import SimpleNamespace

import pytest

from nanovision.cameras.nvr_client import (
    NvrClientConfig,
    NvrDependencyError,
    NvrDeviceError,
)
from nanovision.media import nvr_playback

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 8 + b"\xff\xd9"


def test_format_mjpeg_part_matches_live_stream_framing():
    part = nvr_playback.format_mjpeg_part(JPEG)
    assert part == (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(JPEG)).encode() + b"\r\n\r\n" + JPEG + b"\r\n"
    )


def test_seek_supported_skips_timestampless_mjpeg_containers():
    class Fmt:
        flags = 0x80  # AVFMT_NOTIMESTAMPS

    container = SimpleNamespace(format=Fmt(), duration=None)
    stream = SimpleNamespace(duration=None)
    assert nvr_playback._seek_supported(container, stream) is False
    # Known-duration files/recordings (seekable formats) are seekable.
    seekable_fmt = SimpleNamespace(flags=0)
    assert nvr_playback._seek_supported(
        SimpleNamespace(format=seekable_fmt, duration=5.0), stream
    )
    assert nvr_playback._seek_supported(
        SimpleNamespace(format=seekable_fmt, duration=None), SimpleNamespace(duration=5.0)
    )
    # Other formats (RTSP/flags without NOTIMESTAMPS) are attempted.
    other = SimpleNamespace(format=SimpleNamespace(flags=0), duration=None)
    assert nvr_playback._seek_supported(other, stream) is True
    # Missing attrs are treated safely as attemptable.
    assert nvr_playback._seek_supported(SimpleNamespace(), SimpleNamespace()) is True


async def test_replay_session_streams_frames_and_stops_on_sentinel():
    frames: queue.Queue = queue.Queue()
    frames.put(JPEG)
    frames.put(JPEG + b"2")
    frames.put(None)
    stop = threading.Event()

    def worker():
        stop.wait(1.0)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    session = nvr_playback.ReplaySession(
        frames=frames,
        stop_event=stop,
        thread=thread,
        deadline_box=[0.0],
    )
    received = []
    async for frame in session.iter_jpegs():
        received.append(frame)
    await session.aclose()
    assert received == [JPEG, JPEG + b"2"]
    assert stop.is_set()
    assert session.closed is True
    # aclose is idempotent.
    await session.aclose()


async def test_replay_session_deadline_stops_iterator():
    frames: queue.Queue = queue.Queue()

    def worker():
        # Never produces frames; deadline should stop the consumer.
        threading.Event().wait(1.0)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    session = nvr_playback.ReplaySession(
        frames=frames,
        stop_event=threading.Event(),
        thread=thread,
        deadline_box=[0.0],
    )
    session._deadline_box[0] = 1.0  # already expired
    received = []
    async for frame in session.iter_jpegs():
        received.append(frame)
    await session.aclose()
    assert received == []
    assert session.deadline == 1.0


async def test_open_replay_session_missing_av_raises_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    cfg = NvrClientConfig(endpoint="http://192.168.1.10/onvif/device_service", timeout=1.0)
    with pytest.raises(NvrDependencyError) as excinfo:
        await nvr_playback.open_replay_session(None, cfg, 1700000000.0, 10.0)
    assert "not installed" in str(excinfo.value).lower()
    # Not a device error (API maps this to 503 dependency_unavailable).
    assert not isinstance(excinfo.value, NvrDeviceError)


async def test_open_replay_session_validates_duration():
    cfg = NvrClientConfig(endpoint="http://192.168.1.10/onvif/device_service")
    with pytest.raises(Exception) as excinfo:
        await nvr_playback.open_replay_session(None, cfg, 1700000000.0, 0)
    assert "duration" in str(excinfo.value).lower()


async def test_replay_session_worker_error_is_mapped_to_device_error(monkeypatch):
    """Fake the ONVIF client + PyAV open failure to check error cleanup."""
    # Provide lightweight av/cv2 stubs; av.open raises -> worker reports error.
    class FakeAV:
        time_base = 1_000_000

        @staticmethod
        def open(*args, **kwargs):
            raise RuntimeError("rtsp connect failed rtsp://admin:sekret@cam/live")

    class FakeCV2:
        pass

    monkeypatch.setitem(sys.modules, "av", FakeAV)
    monkeypatch.setitem(sys.modules, "cv2", FakeCV2)

    class FakeClient:
        def __init__(self, config):
            self.config = config

        async def get_recording_information(self, token):
            return SimpleNamespace(recording_token=token, start_ts=None, end_ts=None)

        async def get_replay_uri(self, token, start, end):
            return "rtsp://admin:sekret@cam/live"

        async def aclose(self):
            return None

    monkeypatch.setattr(nvr_playback, "NvrClient", FakeClient)
    cfg = NvrClientConfig(
        endpoint="http://192.168.1.10/onvif/device_service",
        username="admin",
        password="sekret",
        timeout=1.0,
    )
    with pytest.raises(NvrDeviceError) as excinfo:
        await nvr_playback.open_replay_session(
            None, cfg, 1700000000.0, 10.0, recording_token="rec-1"
        )
    message = str(excinfo.value)
    assert "sekret" not in message
    assert "could not open NVR replay stream" in message


async def test_replay_session_empty_recording_raises_not_found(monkeypatch):
    class FakeClient:
        def __init__(self, config):
            self.config = config

        async def find_recording_at(self, start):
            return None

        async def aclose(self):
            return None

    # Ensure av/cv2 resolve to the real modules or stubs before client use.
    monkeypatch.setattr(nvr_playback, "NvrClient", FakeClient)
    cfg = NvrClientConfig(endpoint="http://192.168.1.10/onvif/device_service", timeout=1.0)
    from nanovision.cameras.nvr_client import NvrRecordingNotFoundError

    with pytest.raises(NvrRecordingNotFoundError):
        await nvr_playback.open_replay_session(None, cfg, 1700000000.0, 10.0)
