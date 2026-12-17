"""Event clip recording: pre-event ring + post-event collection -> MP4/AVI.

:class:`ClipRecorder` owns one :class:`~nanovision.media.ring.FrameRing` per
analyzed camera. Every pipeline tick feeds :meth:`record` (cheap: the
pipeline's raw JPEG is reused as-is when it is already small enough, anything
bigger is downscaled to the ring width and re-encoded once). When a rule event
raises, the pipeline submits :meth:`assemble` to the action executor: it dumps
the pre-event ring tail, waits (on the worker thread, never on the tick) until
the post-event window elapses, then writes ``data/clips/<event_id>.mp4``.

Encoding: the primary path is H.264 (PyAV ``libx264``, yuv420p, faststart MP4,
atomic temp->rename) — browser-playable H.264. When PyAV/libx264 is
unavailable the writer falls back to ``cv2.VideoWriter`` (mp4v MP4, then
MJPG ``.avi``).

Assembly failures degrade to a ``failed`` job status; nothing here can block
or crash the analysis engine. ``cv2`` is imported lazily so importing this
module stays cheap.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import Executor
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .ring import FrameRing

log = logging.getLogger(__name__)

#: A clip below this many frames is useless; assembly reports "failed".
MIN_CLIP_FRAMES = 4
#: Upper bound for rule-configured post-event windows (seconds).
MAX_POST_SECONDS = 30.0
#: Raw JPEGs at or below this width are stored as-is (reuse the pipeline encode).
REUSE_MAX_WIDTH = 900
#: Poll cadence while waiting for post-event frames to land in the ring.
ASSEMBLE_POLL_SECONDS = 0.1
#: Extra wall-clock wait past ``started_at + post`` for capture/encode lag.
ASSEMBLE_GRACE_SECONDS = 2.0
#: Cap on the whole wait so an offline camera cannot pin a worker forever.
ASSEMBLE_MAX_WAIT_SECONDS = 30.0
#: JPEG re-encode quality for ring frames that must be downscaled/re-encoded.
RING_JPEG_QUALITY = 60
#: Codecs tried in order: (fourcc, file extension).
CODECS: tuple[tuple[str, str], ...] = (("mp4v", ".mp4"), ("MJPG", ".avi"))
#: Cap on tracked clip jobs; terminal (ready/failed) jobs beyond this are
#: pruned oldest-first (the job map must not grow
#: forever). Pending jobs are never pruned.
MAX_TRACKED_JOBS = 200


def _cv2():
    """Lazy ``cv2`` import so importing this module never loads the vision stack."""
    import cv2

    return cv2


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """``(width, height)`` parsed from JPEG SOF markers (no decode); None if unknown."""
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    n = len(data)
    i = 2
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # no payload
            i += 2
            continue
        seg_len = (data[i + 2] << 8) | data[i + 3]
        if seg_len < 2:
            return None
        # SOF0..SOF15 except DHT/JPG/DAC carry the frame dimensions.
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 9 > n:
                return None
            height = (data[i + 5] << 8) | data[i + 6]
            width = (data[i + 7] << 8) | data[i + 8]
            return width, height
        i += 2 + seg_len
    return None


def _open_writer(path: Path, fourcc: str, fps: float, size: tuple[int, int]):
    """Open a ``cv2.VideoWriter``; None when the codec/container is unavailable."""
    cv2 = _cv2()
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (int(size[0]), int(size[1]))
    )
    if not writer.isOpened():
        writer.release()
        return None
    return writer


def _decode_jpeg(data: bytes):
    """Decode JPEG bytes to a BGR image (None on failure)."""
    cv2 = _cv2()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


class ClipRecorder:
    """Records a per-camera ring and assembles event clips on demand."""

    def __init__(self, settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._rings: dict[str, FrameRing] = {}
        self._meta: dict[str, dict[str, float]] = {}
        # event_id -> {"state": pending|ready|failed, "path", "detail", "future"}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._closed = False

    # -- configuration ---------------------------------------------------------

    def configure_camera(self, camera_id: str, fps: float, ring_seconds: float | None = None, width: int | None = None) -> None:
        """(Re)size the camera's ring; frames survive when capacity is unchanged."""
        settings = self._settings
        fps = max(float(fps or 0.0), 0.1)
        if ring_seconds is None:
            ring_seconds = float(getattr(settings, "clip_ring_seconds", 12.0))
        if width is None:
            width = int(getattr(settings, "clip_width", 640))
        ring_seconds = max(1.0, float(ring_seconds))
        width = max(64, int(width))
        capacity = FrameRing.capacity_for(fps, ring_seconds)
        with self._lock:
            self._meta[camera_id] = {"fps": fps, "ring_seconds": ring_seconds, "width": width}
            ring = self._rings.get(camera_id)
            if ring is None:
                self._rings[camera_id] = FrameRing(fps, ring_seconds)
            elif ring.capacity != capacity:
                self._rings[camera_id] = FrameRing(fps, ring_seconds)
        log.debug(
            "clip ring configured for camera %s: fps=%.1f ring=%.1fs width=%d",
            camera_id,
            fps,
            ring_seconds,
            width,
        )

    def forget_camera(self, camera_id: str) -> None:
        """Drop the ring + config of a removed camera."""
        with self._lock:
            self._rings.pop(camera_id, None)
            self._meta.pop(camera_id, None)

    # -- recording ---------------------------------------------------------------

    def record(self, camera_id: str, ts: float, frame: bytes | bytearray | np.ndarray | None) -> bool:
        """Feed one frame into the camera's ring; True when a frame was stored.

        ``frame`` is the pipeline's raw JPEG bytes when available, otherwise the
        raw BGR ``numpy`` frame (raw encoding skipped by the no-clients policy).
        Designed to be cheap: small-enough JPEG bytes are stored untouched;
        anything larger is downscaled to the ring width and encoded once.
        """
        if frame is None:
            return False
        ring, width = self._ring_for(camera_id)
        if ring is None:
            return False
        jpeg = self._to_ring_jpeg(frame, width)
        if not jpeg:
            return False
        ring.append(ts, jpeg)
        return True

    def _ring_for(self, camera_id: str) -> tuple[FrameRing | None, int]:
        """Look up the ring (lazily created with defaults when unconfigured)."""
        with self._lock:
            ring = self._rings.get(camera_id)
            meta = self._meta.get(camera_id)
            if ring is not None and meta is not None:
                return ring, int(meta["width"])
        self.configure_camera(camera_id, fps=8.0)
        with self._lock:
            return self._rings.get(camera_id), int(self._meta.get(camera_id, {}).get("width", 640))

    def _to_ring_jpeg(self, frame, width: int) -> bytes:
        """Normalize any accepted frame type to JPEG bytes for the ring."""
        if isinstance(frame, (bytes, bytearray, memoryview)):
            data = bytes(frame)
            size = jpeg_size(data)
            if size is not None and size[0] <= max(width, REUSE_MAX_WIDTH):
                return data  # already small enough: reuse the pipeline's encode
            img = _decode_jpeg(data)
        elif isinstance(frame, np.ndarray):
            img = frame
        else:
            return b""
        if img is None or img.size == 0 or img.ndim != 3:
            return b""
        cv2 = _cv2()
        height, img_width = img.shape[:2]
        if img_width > width:
            scale = width / float(img_width)
            target = (max(1, int(round(img_width * scale))), max(1, int(round(height * scale))))
            img = cv2.resize(img, target, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), RING_JPEG_QUALITY])
        return buf.tobytes() if ok else b""

    # -- assembly ------------------------------------------------------------

    def schedule(self, event, camera, rule, executor: Executor | None, post_seconds: float | None = None) -> None:
        """Submit :meth:`assemble` on ``executor`` and track the job as pending.

        Idempotent per event id; after :meth:`close` no new work is accepted.
        The future is stored under the same lock that decides acceptance, so
        :meth:`close` can never miss a submitted job.
        """
        event_id = str(getattr(event, "id", "") or "")
        if not event_id:
            return
        with self._lock:
            if self._closed or event_id in self._jobs:
                return
            job: dict[str, Any] = {"state": "pending", "path": None, "detail": "", "future": None}
            self._jobs[event_id] = job
            self._prune_jobs_locked()
            if executor is None:
                self._fail(event_id, "no executor available for clip assembly")
                return
            job["future"] = executor.submit(self.assemble, event, camera, rule, post_seconds)

    def _prune_jobs_locked(self) -> None:
        """Bound the job map: drop oldest TERMINAL jobs past the cap.

        Callers must hold ``self._lock``. Insertion order (Python dicts) is
        oldest-first; ``pending`` jobs are never dropped.
        """
        excess = len(self._jobs) - MAX_TRACKED_JOBS
        if excess <= 0:
            return
        for event_id in list(self._jobs):
            if excess <= 0:
                break
            if self._jobs[event_id].get("state") in ("ready", "failed"):
                self._jobs.pop(event_id, None)
                excess -= 1
        if excess > 0:
            log.debug("clip jobs: %d pending jobs kept beyond cap %d", len(self._jobs), MAX_TRACKED_JOBS)

    def assemble(self, event, camera, rule, post_seconds: float | None = None) -> str | None:
        """Write ``clips/<event_id>.mp4``; returns the data-relative path or None.

        Frames come from the pre-event ring tail (``started_at - pre``) plus a
        live wait on the calling (worker) thread until the post-event window
        elapses. Runs on an executor; never call this from the tick thread.
        """
        event_id = str(getattr(event, "id", "") or "")
        if not event_id:
            return None
        camera_id = str(getattr(event, "camera_id", "") or "")
        started_at = float(getattr(event, "started_at", 0.0) or 0.0)
        with self._lock:
            job = self._jobs.setdefault(event_id, {"state": "pending", "path": None, "detail": "", "future": None})
            ring = self._rings.get(camera_id)
            meta = dict(self._meta.get(camera_id) or {})
        if ring is None:
            return self._fail(event_id, f"no frame ring for camera {camera_id!r}")
        fps = float(meta.get("fps") or 0.0) or 8.0
        ring_seconds = float(meta.get("ring_seconds") or getattr(self._settings, "clip_ring_seconds", 12.0))
        post = self._post_seconds(rule, post_seconds)
        pre = self._pre_seconds(rule, ring_seconds)
        frames = self._collect(ring, started_at - pre, started_at + post)
        if len(frames) < MIN_CLIP_FRAMES:
            return self._fail(event_id, f"only {len(frames)} frame(s) buffered (need {MIN_CLIP_FRAMES})")
        path = self._write_video(event_id, frames, fps)
        if path is None:
            return self._fail(
                event_id,
                "no usable video codec/container (H.264, mp4v and MJPG failed)",
            )
        with self._lock:
            job.update({"state": "ready", "path": path, "detail": ""})
            self._prune_jobs_locked()
        log.info("clip ready for event %s: %s (%d frames @ %.1f fps)", event_id, path, len(frames), fps)
        return path

    def _collect(self, ring: FrameRing, start_ts: float, end_ts: float) -> list[tuple[float, bytes]]:
        """Ring tail plus a bounded live wait until the post window is covered."""
        wait_limit = min(max(end_ts - time.time(), 0.0) + ASSEMBLE_GRACE_SECONDS, ASSEMBLE_MAX_WAIT_SECONDS)
        deadline = time.monotonic() + wait_limit
        while True:
            frames = ring.dump(since_ts=start_ts)
            if frames and frames[-1][0] >= end_ts:
                return frames
            if self._closed or time.monotonic() >= deadline:
                return frames
            time.sleep(ASSEMBLE_POLL_SECONDS)

    def _post_seconds(self, rule, override: float | None) -> float:
        """Post-event window: explicit override > rule params > settings (clamped)."""
        default = float(getattr(self._settings, "clip_post_seconds", 5.0))
        value = override
        if value is None:
            value = (getattr(rule, "params", None) or {}).get("clip_post_seconds", default)
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = default
        return max(0.0, min(value, MAX_POST_SECONDS))

    def _pre_seconds(self, rule, ring_seconds: float) -> float:
        """Pre-event window from rule params, capped by what the ring can hold."""
        value = (getattr(rule, "params", None) or {}).get("clip_pre_seconds", ring_seconds)
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = float(ring_seconds)
        return max(0.0, min(value, ring_seconds))

    def _write_video(self, event_id: str, frames: list[tuple[float, bytes]], fps: float) -> str | None:
        """Encode frames with the first working codec; returns a data-relative path.

        Primary: H.264/MP4 via PyAV (``libx264``). Fallback: cv2 VideoWriter
        mp4v MP4 then MJPG AVI.
        """
        h264_path = self._write_video_av(event_id, frames, fps)
        if h264_path is not None:
            return h264_path
        cv2 = _cv2()
        clips_dir = Path(self._settings.clips_dir)
        clips_dir.mkdir(parents=True, exist_ok=True)
        size = self._first_size(frames)
        if size is None:
            log.warning("clip %s skipped: no frame decoded", event_id)
            return None
        for fourcc, ext in CODECS:
            path = clips_dir / f"{event_id}{ext}"
            writer = _open_writer(path, fourcc, fps, size)
            if writer is None:
                log.debug("clip %s: codec %s unavailable, trying fallback", event_id, fourcc)
                continue
            written = 0
            try:
                for _ts, jpeg in frames:
                    img = _decode_jpeg(jpeg)
                    if img is None:
                        continue
                    if (img.shape[1], img.shape[0]) != size:
                        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                    writer.write(img)
                    written += 1
            finally:
                writer.release()
            if written >= MIN_CLIP_FRAMES and path.is_file() and path.stat().st_size > 0:
                return f"clips/{path.name}"
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        return None

    def _write_video_av(
        self, event_id: str, frames: list[tuple[float, bytes]], fps: float
    ) -> str | None:
        """Encode frames as H.264-in-MP4 with PyAV; None when unavailable/failed.

        Frames are decoded from the ring JPEGs, resized only when odd-sized
        (libx264 needs even dimensions) and encoded with PTS derived from the
        frame timestamps so ring gaps keep truthful playback timing. The file
        is written to a hidden temp path and atomically renamed on success so
        a partial MP4 can never be served or picked up by the disk scan.
        """
        try:
            import av
        except ImportError:
            return None
        clips_dir = Path(self._settings.clips_dir)
        clips_dir.mkdir(parents=True, exist_ok=True)
        final = clips_dir / f"{event_id}.mp4"
        temp = clips_dir / f".{event_id}.mp4.tmp"
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            rate = Fraction(str(fps)).limit_denominator(1001)
        except (ValueError, ZeroDivisionError):
            rate = Fraction(10, 1)
        if float(rate) <= 0:
            rate = Fraction(10, 1)
        container = None
        stream = None
        out_size: tuple[int, int] | None = None
        first_ts: float | None = None
        last_pts = -1
        written = 0
        try:
            for ts, jpeg in frames:
                img = _decode_jpeg(jpeg)
                if img is None or getattr(img, "ndim", 0) != 3:
                    continue
                if out_size is None:
                    height, width = int(img.shape[0]), int(img.shape[1])
                    out_size = (max(2, width - width % 2), max(2, height - height % 2))
                    container = av.open(
                        str(temp), mode="w", format="mp4", options={"movflags": "+faststart"}
                    )
                    stream = container.add_stream("libx264", rate=rate)
                    cc = stream.codec_context
                    cc.width, cc.height, cc.pix_fmt = out_size[0], out_size[1], "yuv420p"
                    cc.options = {"crf": "23", "preset": "veryfast"}
                    cc.gop_size = max(1, int(round(float(rate) * 2)))
                if (img.shape[1], img.shape[0]) != out_size:
                    cv2 = _cv2()
                    img = cv2.resize(img, out_size, interpolation=cv2.INTER_AREA)
                frame = av.VideoFrame.from_ndarray(img, format="bgr24")
                if first_ts is None:
                    first_ts = float(ts)
                pts = int(round((float(ts) - first_ts) * float(rate)))
                pts = max(last_pts + 1, pts)
                last_pts = pts
                frame.pts = pts
                for packet in stream.encode(frame):
                    container.mux(packet)
                written += 1
            if container is not None and stream is not None:
                for packet in stream.encode(None):
                    container.mux(packet)
                container.close()
                container = None
            if written < MIN_CLIP_FRAMES or not temp.is_file() or temp.stat().st_size <= 0:
                temp.unlink(missing_ok=True)
                return None
            os.replace(temp, final)
            return f"clips/{final.name}"
        except Exception:
            log.debug("clip %s: H.264 (PyAV) encode failed, falling back", event_id, exc_info=True)
            if container is not None:
                try:
                    container.close()
                except Exception:  # pragma: no cover - best effort
                    pass
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    @staticmethod
    def _first_size(frames: list[tuple[float, bytes]]) -> tuple[int, int] | None:
        """Output (width, height) taken from the first decodable frame."""
        for _ts, jpeg in frames:
            img = _decode_jpeg(jpeg)
            if img is not None and img.ndim == 3:
                return int(img.shape[1]), int(img.shape[0])
        return None

    # -- status / lifecycle -----------------------------------------------------

    def status(self, event_id: str) -> dict[str, Any]:
        """API status: ``{"event_id", "state", "path"?}`` (+ ``detail`` on failure).

        States: ``pending`` | ``ready`` | ``failed`` (job map) and
        ``unavailable`` (no job and no clip on disk). Clips already written
        survive restarts and report ``ready`` via the disk check.
        """
        event_id = str(event_id or "")
        with self._lock:
            job = self._jobs.get(event_id)
            if job is None:
                path = self._find_on_disk(event_id)
                if path is not None:
                    return {"event_id": event_id, "state": "ready", "path": path}
                return {"event_id": event_id, "state": "unavailable"}
            state = str(job.get("state") or "pending")
            path = job.get("path")
            detail = str(job.get("detail") or "")
        if state == "ready":
            if path and (self._settings.data_dir / path).is_file():
                return {"event_id": event_id, "state": state, "path": path}
            detail = "clip file is missing"
            state, path = "failed", None
        payload: dict[str, Any] = {"event_id": event_id, "state": state}
        if state == "ready" and path:
            payload["path"] = path
        if state == "failed" and detail:
            payload["detail"] = detail
        return payload

    def _find_on_disk(self, event_id: str) -> str | None:
        """Look for a previously written clip (restart-safe status)."""
        for _fourcc, ext in CODECS:
            candidate = Path(self._settings.clips_dir) / f"{event_id}{ext}"
            if candidate.is_file():
                return f"clips/{candidate.name}"
        return None

    def _fail(self, event_id: str, detail: str) -> None:
        """Mark the job failed (when tracked) and return None."""
        with self._lock:
            job = self._jobs.get(event_id)
            if job is not None:
                job.update({"state": "failed", "path": None, "detail": detail})
                self._prune_jobs_locked()
        log.warning("clip for event %s not assembled: %s", event_id, detail)
        return None

    def close(self, timeout: float = 3.0) -> None:
        """Stop accepting work and wait (bounded) for pending assemblies."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = [(eid, job.get("future")) for eid, job in self._jobs.items() if job.get("state") == "pending"]
        deadline = time.monotonic() + max(0.0, float(timeout))
        for event_id, future in pending:
            if future is None:
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                future.cancel()
                continue
            try:
                future.result(timeout=remaining)
            except Exception as exc:
                log.debug("clip job %s unfinished at shutdown: %s", event_id, exc)
