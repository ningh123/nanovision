"""Tests for ClipRecorder: record -> ring -> assemble -> playable clip file."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.media import clips as clips_mod
from nanovision.media.clips import ClipRecorder
from nanovision.media.ring import FrameRing
from nanovision.models import Camera, Event, Rule

pytest.importorskip("cv2")
pytest.importorskip("numpy")

W, H = 320, 240
FPS = 10.0
RING_SECONDS = 3.0
BASE_TS = 1_000.0  # unix seconds for the first synthetic frame


def make_jpeg(color=(30, 120, 200), width=W, height=H, quality=70) -> bytes:
    """One synthetic BGR frame encoded as JPEG."""
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def make_event(started_at: float, camera_id="cam") -> Event:
    return Event(
        kind="rule",
        type="intrusion",
        title="Intrusion detected",
        camera_id=camera_id,
        rule_id="rule_1",
        started_at=started_at,
    )


def make_camera(camera_id="cam") -> Camera:
    return Camera(id=camera_id, name="Cam", source_kind="synthetic", source_url="street")


def make_rule(camera_id="cam") -> Rule:
    return Rule(name="Intrusion", type="intrusion", camera_id=camera_id)


@pytest.fixture()
def recorder(tmp_path) -> ClipRecorder:
    rec = ClipRecorder(Settings(data_dir=tmp_path))
    rec.configure_camera("cam", fps=FPS, ring_seconds=RING_SECONDS, width=W)
    return rec


def feed(recorder: ClipRecorder, count: int, width=W) -> float:
    """Record ``count`` frames at ``1/FPS`` spacing; returns the last ts."""
    jpeg = make_jpeg(width=width)
    ts = BASE_TS
    for i in range(count):
        ts = BASE_TS + i / FPS
        assert recorder.record("cam", ts, jpeg)
    return ts


def read_frame_count(path) -> int:
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), f"VideoCapture could not open {path}"
    count = 0
    try:
        while True:
            ok, _frame = capture.read()
            if not ok:
                break
            count += 1
    finally:
        capture.release()
    return count


# ---------------------------------------------------------------------------
# record()
# ---------------------------------------------------------------------------


def test_record_reuses_small_raw_jpeg_untouched(recorder):
    jpeg = make_jpeg(width=640, height=360)  # <= 900 px wide: must be stored as-is
    assert recorder.record("cam", BASE_TS, jpeg)
    frames = recorder._rings["cam"].dump()
    assert len(frames) == 1
    assert frames[0][1] == jpeg, "small raw JPEGs must be reused without re-encoding"


def test_record_downscales_large_jpeg(recorder):
    jpeg = make_jpeg(width=1200, height=600)  # > 900 px: decode + resize + re-encode
    assert recorder.record("cam", BASE_TS, jpeg)
    frames = recorder._rings["cam"].dump()
    assert len(frames) == 1
    img = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == W, "large frames must be downscaled to the ring width"


def test_record_encodes_bgr_ndarray(recorder):
    img = np.full((240, 1000, 3), (10, 200, 30), dtype=np.uint8)
    assert recorder.record("cam", BASE_TS, img)  # ndarray path (raw encode skipped)
    frames = recorder._rings["cam"].dump()
    assert len(frames) == 1
    assert frames[0][1][:3] == b"\xff\xd8\xff"
    decoded = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[1] == W


def test_record_rejects_none_and_unknown(recorder):
    assert recorder.record("cam", BASE_TS, None) is False
    assert recorder.record("cam", BASE_TS, 12345) is False


def test_unconfigured_camera_gets_default_ring(tmp_path):
    recorder = ClipRecorder(Settings(data_dir=tmp_path))
    assert recorder.record("ghost-cam", BASE_TS, make_jpeg()) is True
    assert len(recorder._rings["ghost-cam"]) == 1


def test_configure_camera_resizes_ring(recorder):
    ring = recorder._rings["cam"]
    assert ring.capacity == FrameRing.capacity_for(FPS, RING_SECONDS)
    recorder.configure_camera("cam", fps=2.0, ring_seconds=2.0, width=W)
    assert recorder._rings["cam"].capacity == 4
    recorder.forget_camera("cam")
    assert "cam" not in recorder._rings
    assert recorder.record("cam", BASE_TS, make_jpeg()) is True  # lazily re-created


# ---------------------------------------------------------------------------
# assemble()
# ---------------------------------------------------------------------------


def test_assemble_writes_playable_mp4(recorder, tmp_path):
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 1.0)  # post window covered by the ring
    rule = make_rule()

    path = recorder.assemble(event, make_camera(), rule, post_seconds=1.0)

    assert path == f"clips/{event.id}.mp4"
    full = tmp_path / "clips" / f"{event.id}.mp4"
    assert full.is_file() and full.stat().st_size > 0
    assert read_frame_count(full) >= 15
    status = recorder.status(event.id)
    assert status["state"] == "ready"
    assert status["path"] == path


def test_assemble_falls_back_to_avi_when_mp4v_fails(recorder, tmp_path, monkeypatch):
    real_open = clips_mod._open_writer

    def failing_mp4(path, fourcc, fps, size):
        return None if fourcc == "mp4v" else real_open(path, fourcc, fps, size)

    # Disable the H.264 PyAV primary path to exercise the cv2 fallback chain.
    monkeypatch.setattr(recorder, "_write_video_av", lambda *a, **k: None)
    monkeypatch.setattr(clips_mod, "_open_writer", failing_mp4)
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 0.5)

    path = recorder.assemble(event, make_camera(), make_rule(), post_seconds=0.5)

    assert path is not None and path.endswith(".avi")
    full = tmp_path / "clips" / f"{event.id}.avi"
    assert full.is_file() and full.stat().st_size > 0
    assert read_frame_count(full) >= 15
    assert recorder.status(event.id) == {"event_id": event.id, "state": "ready", "path": path}


def test_assemble_fails_when_too_few_frames(recorder):
    feed(recorder, 2)
    event = make_event(started_at=BASE_TS + 0.1)
    path = recorder.assemble(event, make_camera(), make_rule(), post_seconds=0.0)
    assert path is None
    status = recorder.status(event.id)
    assert status["state"] == "failed"
    assert "frame" in status.get("detail", "")


def test_assemble_fails_without_ring(tmp_path):
    recorder = ClipRecorder(Settings(data_dir=tmp_path))
    event = make_event(started_at=BASE_TS, camera_id="missing-cam")
    assert recorder.assemble(event, make_camera("missing-cam"), make_rule("missing-cam"), 0.0) is None
    assert recorder.status(event.id)["state"] == "failed"


def test_assemble_when_all_codecs_fail(recorder, monkeypatch):
    monkeypatch.setattr(recorder, "_write_video_av", lambda *a, **k: None)
    monkeypatch.setattr(clips_mod, "_open_writer", lambda *a, **k: None)
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 0.5)
    assert recorder.assemble(event, make_camera(), make_rule(), 0.5) is None
    status = recorder.status(event.id)
    assert status["state"] == "failed"


def test_assemble_writes_h264_mp4(recorder, tmp_path):
    """The primary clip encoder emits real H.264 (not MPEG-4 Part 2)."""
    av = pytest.importorskip("av")
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 1.0)

    path = recorder.assemble(event, make_camera(), make_rule(), post_seconds=1.0)

    assert path == f"clips/{event.id}.mp4"
    full = tmp_path / "clips" / f"{event.id}.mp4"
    with av.open(str(full)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.codec_context.pix_fmt == "yuv420p"
        decoded = sum(1 for _ in container.decode(video=0))
    assert decoded >= 15
    assert read_frame_count(full) >= 15  # still decodable through OpenCV too


def test_assemble_h264_handles_odd_dimensions(recorder, tmp_path):
    """libx264 needs even dimensions; odd-sized ring frames are resized down."""
    av = pytest.importorskip("av")
    jpeg = make_jpeg(width=319, height=239)
    for i in range(30):
        assert recorder.record("cam", BASE_TS + i / FPS, jpeg)
    event = make_event(started_at=BASE_TS + 29 / FPS - 1.0)

    path = recorder.assemble(event, make_camera(), make_rule(), post_seconds=0.0)

    assert path == f"clips/{event.id}.mp4"
    full = tmp_path / "clips" / f"{event.id}.mp4"
    with av.open(str(full)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert (stream.codec_context.width, stream.codec_context.height) == (318, 238)
        assert sum(1 for _ in container.decode(video=0)) >= 15
    assert read_frame_count(full) >= 15


def test_assemble_falls_back_to_cv2_when_av_encoder_unavailable(recorder, tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "_write_video_av", lambda *a, **k: None)
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 0.5)

    path = recorder.assemble(event, make_camera(), make_rule(), post_seconds=0.5)

    assert path == f"clips/{event.id}.mp4"
    assert read_frame_count(tmp_path / "clips" / f"{event.id}.mp4") >= 15


def test_assemble_waits_for_post_event_frames(tmp_path):
    recorder = ClipRecorder(Settings(data_dir=tmp_path))
    recorder.configure_camera("cam", fps=20.0, ring_seconds=2.0, width=W)
    real_now = 10_000.0
    jpeg = make_jpeg()
    # Feed only pre-event frames: the post window is in the future.
    for i in range(10):
        recorder.record("cam", real_now - 1.0 + i / 20.0, jpeg)
    event = make_event(started_at=real_now)

    def producer():
        for i in range(20):  # post-event frames land over the next second
            recorder.record("cam", real_now + 0.05 + i / 20.0, jpeg)

    thread = threading.Thread(target=producer)
    thread.start()
    path = recorder.assemble(event, make_camera(), make_rule(), post_seconds=1.0)
    thread.join()
    assert path == f"clips/{event.id}.mp4"
    frames_written = read_frame_count(tmp_path / "clips" / f"{event.id}.mp4")
    assert frames_written >= 15


# ---------------------------------------------------------------------------
# schedule() / status() / close()
# ---------------------------------------------------------------------------


def test_schedule_transitions_pending_to_ready(recorder, tmp_path):
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 0.5)
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        recorder.schedule(event, make_camera(), make_rule(), executor, post_seconds=0.5)
        early = recorder.status(event.id)
        assert early["state"] in ("pending", "ready")  # race on a fast worker
        assert early["event_id"] == event.id
        deadline = time.monotonic() + 5.0
        while recorder.status(event.id)["state"] == "pending" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert recorder.status(event.id)["state"] == "ready"
    finally:
        executor.shutdown(wait=True)
    assert (tmp_path / "clips" / f"{event.id}.mp4").is_file()


def test_schedule_is_idempotent(recorder):
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 1.0)
    recorder.schedule(event, make_camera(), make_rule(), None, post_seconds=0.0)
    recorder.schedule(event, make_camera(), make_rule(), None, post_seconds=0.0)
    assert recorder.status(event.id)["state"] == "failed"  # no executor -> failed once


def test_status_unavailable_for_unknown_event(recorder):
    assert recorder.status("nope") == {"event_id": "nope", "state": "unavailable"}


def test_status_ready_from_disk_without_job(recorder, tmp_path):
    event_id = "01DiskClip"
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    (clips_dir / f"{event_id}.mp4").write_bytes(b"\x00\x01\x02")
    status = recorder.status(event_id)
    assert status == {"event_id": event_id, "state": "ready", "path": f"clips/{event_id}.mp4"}


def test_status_ready_job_with_missing_file_degrades(recorder, tmp_path):
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 1.0)
    recorder.assemble(event, make_camera(), make_rule(), post_seconds=0.0)
    (tmp_path / "clips" / f"{event.id}.mp4").unlink()
    status = recorder.status(event.id)
    assert status["state"] == "failed"


def test_close_joins_pending_jobs(tmp_path):
    recorder = ClipRecorder(Settings(data_dir=tmp_path))
    recorder.configure_camera("cam", fps=10.0, ring_seconds=3.0, width=W)
    last_ts = feed(recorder, 30)
    event = make_event(started_at=last_ts - 1.0)
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        recorder.schedule(event, make_camera(), make_rule(), executor, post_seconds=0.0)
        recorder.close(timeout=3.0)
        assert recorder.status(event.id)["state"] == "ready"
        recorder.close()  # idempotent
        late = make_event(started_at=last_ts)
        recorder.schedule(late, make_camera(), make_rule(), executor, post_seconds=0.0)
        assert recorder.status(late.id)["state"] == "unavailable"  # closed: no new work
    finally:
        executor.shutdown(wait=True)
