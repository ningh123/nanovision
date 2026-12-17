"""Frame sources and the per-camera capture manager.

This module owns the capture layer:

- :class:`Frame` — the unit that flows through the whole pipeline.
- :class:`RtspSource` — the FFMPEG-backed RTSP source both built-in camera
  kinds use (``rtsp`` streams directly; ``onvif`` cameras through their
  probe-resolved stream URI).
- :func:`register_source_kind` — plugin seam through which test suites (or
  integrations) add extra frame-source kinds; the product itself ships only
  ``rtsp`` and ``onvif``.
- :func:`build_source` — factory mapping a :class:`~nanovision.models.Camera`
  to its source implementation (built-in or registered).
- :class:`LatestFrame` — thread-safe single-slot buffer with peek semantics
  (capture never backpressures; readers always see the most recent frame).
- :class:`CaptureManager` — one daemon worker thread per enabled camera with
  reconnect backoff, status-transition callbacks and rolling capture FPS.

RTSP transport note: the transport
(``settings.rtsp_transport``, env ``NV_RTSP_TRANSPORT``) is applied through
the ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` environment variable, which OpenCV/FFMPEG
reads **process-globally** on the first ``cv2.VideoCapture(url, CAP_FFMPEG)``.
There is no per-source transport in OpenCV: a later source requesting a
different transport can only be honored by changing the env before the FIRST
capture opens, so that case is logged as a warning (once per transport value)
and the process-global value keeps applying.

Failure model: ``read()`` returning ``None`` means "transient hiccup, caller
may retry"; raising :class:`SourceError` means "source is dead, reconnect".
Workers translate those into ``offline``/``error`` status transitions.
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.parse
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..clock import now_unix
from ..config import Settings
from ..models import SOURCE_KINDS_BUILTIN, Camera

try:  # pragma: no cover - trivial import guard
    import cv2
except ImportError as _exc:  # pragma: no cover
    raise ImportError("frame sources require opencv-python (pip install opencv-python)") from _exc

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Frame
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    """One captured frame.

    Attributes:
        data: BGR image, ``numpy.ndarray`` of shape ``(height, width, 3)``.
        ts: unix seconds of the capture moment.
        seq: monotonically increasing per source (never resets on loops).
        width: image width in pixels.
        height: image height in pixels.
        meta: optional source-specific extras (``{"source": "rtsp"}`` for the
            built-in kinds; registered kinds may attach their own keys).
    """

    data: np.ndarray
    ts: float
    seq: int
    width: int
    height: int
    meta: dict = field(default_factory=dict)


class SourceError(Exception):
    """Raised when a frame source cannot be opened or is permanently dead."""


# ---------------------------------------------------------------------------
# FrameSource ABC
# ---------------------------------------------------------------------------


class FrameSource(ABC):
    """Abstract readable frame producer.

    Contract:
        - ``open()`` is idempotent and raises :class:`SourceError` on failure.
        - ``read()`` returns ``None`` on a transient failure (caller retries),
          raises :class:`SourceError` when the source is permanently dead, and
          otherwise returns the next :class:`Frame` (paced in real time where
          it makes sense).
        - ``close()`` releases resources and is safe to call repeatedly.
    """

    #: Human-readable source label (used in logs and stats).
    name: str = "source"

    @abstractmethod
    def open(self) -> None:
        """Open the source. Idempotent; raises SourceError on failure."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Read the next frame (see class docstring for the failure model)."""

    @abstractmethod
    def close(self) -> None:
        """Close the source and release underlying resources."""

    @abstractmethod
    def is_open(self) -> bool:
        """Return True while the source is open."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r} open={self.is_open()}>"


# ---------------------------------------------------------------------------
# RTSP source
# ---------------------------------------------------------------------------

_FFMPEG_ENV_LOCK = threading.Lock()
_FFMPEG_ENV_SET = False
_FFMPEG_ENV_TRANSPORT: str | None = None
_TRANSPORT_MISMATCH_WARNED: set[str] = set()


def _redact_url(url: str | None) -> str:
    """URL with userinfo replaced by ``***`` for logging.

    ``source_url`` frequently embeds rtsp credentials
    (``rtsp://user:pass@host/...``); the registry redacts API responses but
    log lines must not leak them either.
    """
    if not url:
        return ""
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return "***"
    if parts.username is None and parts.password is None:
        return url
    netloc = "***"
    if parts.hostname is not None:
        host = parts.hostname
        if ":" in host and not host.startswith("["):  # bare IPv6
            host = f"[{host}]"
        netloc = f"***@{host}"
        if parts.port:
            netloc += f":{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _ensure_ffmpeg_options(transport: str) -> None:
    """Set ``OPENCV_FFMPEG_CAPTURE_OPTIONS`` once, globally (guarded).

    The variable is applied by OpenCV when creating FFMPEG captures, so it
    must be set before the first ``cv2.VideoCapture(url, cv2.CAP_FFMPEG)``;
    it is a PROCESS-GLOBAL: a later source whose transport differs cannot get
    its own value, and that mismatch logs a one-time warning.
    Format is ``key;value|key;value``.
    """
    global _FFMPEG_ENV_SET, _FFMPEG_ENV_TRANSPORT
    with _FFMPEG_ENV_LOCK:
        if _FFMPEG_ENV_SET:
            if transport != _FFMPEG_ENV_TRANSPORT and transport not in _TRANSPORT_MISMATCH_WARNED:
                _TRANSPORT_MISMATCH_WARNED.add(transport)
                log.warning(
                    "rtsp transport %r requested but OPENCV_FFMPEG_CAPTURE_OPTIONS is already "
                    "applied with %r (process-global env; the applied value wins for this process)",
                    transport,
                    _FFMPEG_ENV_TRANSPORT,
                )
            return
        value = f"rtsp_transport;{transport}"
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = value
        _FFMPEG_ENV_SET = True
        _FFMPEG_ENV_TRANSPORT = transport
        log.debug("set OPENCV_FFMPEG_CAPTURE_OPTIONS=%s", value)


class RtspSource(FrameSource):
    """RTSP camera source backed by OpenCV's FFMPEG capture.

    Args:
        url: RTSP URL (credentials may be embedded).
        transport: RTSP transport, ``"tcp"`` (default, recommended) or ``"udp"``.
        name: optional display name; defaults to the URL.
        decode_width: when set, frames are resized to this width (aspect kept).
        max_open_misses: failed reads tolerated in ``open()`` before failing.
        max_read_misses: consecutive failed ``read()`` calls before the source
            declares itself permanently dead and raises :class:`SourceError`
            (the capture worker then reconnects with backoff).
    """

    def __init__(
        self,
        url: str,
        transport: str = "tcp",
        name: str = "",
        decode_width: int | None = None,
        max_open_misses: int = 20,
        max_read_misses: int = 30,
    ) -> None:
        self.url = url
        self.transport = transport if transport in ("tcp", "udp") else "tcp"
        self.name = name or url
        self.decode_width = int(decode_width) if decode_width else None
        self._max_open_misses = max(1, int(max_open_misses))
        self._max_read_misses = max(1, int(max_read_misses))
        self._cap: cv2.VideoCapture | None = None
        self._seq = 0
        self._misses = 0

    def open(self) -> None:
        """Open the RTSP stream and verify at least one decodable frame."""
        if self._cap is not None:
            return
        _ensure_ffmpeg_options(self.transport)
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"failed to open RTSP stream: {self.url}")
        # Grab one frame to confirm the stream actually decodes; FFMPEG may
        # report success yet never deliver frames on some dead cameras.
        misses = 0
        while misses < self._max_open_misses:
            ok, _img = cap.read()
            if ok and _img is not None:
                break
            misses += 1
        else:
            cap.release()
            raise SourceError(f"no frames from RTSP stream ({misses} failed reads): {self.url}")
        self._cap = cap
        self._seq = 0
        self._misses = 0
        log.info("opened RTSP source %s (transport=%s)", self.name, self.transport)

    def read(self) -> Frame | None:
        if self._cap is None:
            raise SourceError("rtsp source is not open")
        ok, img = self._cap.read()
        if not ok or img is None:
            self._misses += 1
            if self._misses >= self._max_read_misses:
                self._misses = 0
                raise SourceError(f"rtsp stream stalled after {self._max_read_misses} failed reads")
            return None
        self._misses = 0
        if self.decode_width and img.shape[1] > 0 and img.shape[1] != self.decode_width:
            scale = self.decode_width / img.shape[1]
            new_h = max(2, int(round(img.shape[0] * scale)))
            img = cv2.resize(img, (self.decode_width, new_h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        self._seq += 1
        return Frame(data=img, ts=now_unix(), seq=self._seq, width=int(w), height=int(h), meta={"source": "rtsp"})

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # pragma: no cover - defensive
                log.debug("error releasing RTSP capture", exc_info=True)
            self._cap = None
            log.info("closed RTSP source %s", self.name)

    def is_open(self) -> bool:
        return self._cap is not None


# ---------------------------------------------------------------------------
# Custom source kinds (plugin seam)
# ---------------------------------------------------------------------------

#: ``(camera, settings) -> FrameSource`` for one registered kind.
SourceBuilder = Callable[[Camera, Settings], FrameSource]
#: ``(source_url, onvif_payload) -> validated source_url``; raises ValueError.
SourceValidator = Callable[[Any, Any], str]


@dataclass(frozen=True)
class SourceKind:
    """One registered (non built-in) frame-source kind.

    Attributes:
        builder: builds the :class:`FrameSource` for a camera of this kind.
        validate: optional ``registry.create`` validation for ``source_url``
            (returns the cleaned value; raise ``ValueError`` to reject). When
            omitted the URL is only stripped.
    """

    builder: SourceBuilder
    validate: SourceValidator | None = None


_CUSTOM_KINDS: dict[str, SourceKind] = {}
_CUSTOM_KINDS_LOCK = threading.Lock()


def register_source_kind(
    kind: str, builder: SourceBuilder, validate: SourceValidator | None = None
) -> None:
    """Register an extra frame-source kind (test suites, integrations).

    Registered kinds are accepted by ``CameraRegistry.create`` (and listed in
    its ``unknown source_kind`` message) and built by :func:`build_source`.
    Re-registering a name replaces it; built-in names cannot be overridden.
    """
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("source kind must be a non-empty string")
    kind = kind.strip()
    if kind in SOURCE_KINDS_BUILTIN:
        raise ValueError(f"cannot override built-in source kind {kind!r}")
    with _CUSTOM_KINDS_LOCK:
        _CUSTOM_KINDS[kind] = SourceKind(builder=builder, validate=validate)


def unregister_source_kind(kind: str) -> None:
    """Remove a previously registered kind (no-op when unknown)."""
    with _CUSTOM_KINDS_LOCK:
        _CUSTOM_KINDS.pop(kind, None)


def source_kinds() -> tuple[str, ...]:
    """Every accepted ``source_kind``: built-ins first, then registered ones."""
    with _CUSTOM_KINDS_LOCK:
        return SOURCE_KINDS_BUILTIN + tuple(_CUSTOM_KINDS)


def get_source_kind(kind: str) -> SourceKind | None:
    """The registered :class:`SourceKind` for ``kind`` (None for built-ins/unknown)."""
    with _CUSTOM_KINDS_LOCK:
        return _CUSTOM_KINDS.get(kind)


# ---------------------------------------------------------------------------
# Source factory
# ---------------------------------------------------------------------------


def build_source(camera: Camera, settings: Settings) -> FrameSource:
    """Build the frame source for a camera based on its ``source_kind``.

    Built-in kinds are ``rtsp`` and ``onvif`` (both :class:`RtspSource`; an
    ONVIF camera streams through its probe-resolved URI, with credentials
    injected when it lacks userinfo). Any other kind resolves through
    :func:`register_source_kind`.

    Raises:
        SourceError: for unknown kinds, or an ``onvif`` camera whose stream
            URI has not been resolved yet.
    """
    kind = camera.source_kind
    if kind == "rtsp":
        # Transport comes from settings (NV_RTSP_TRANSPORT); OpenCV applies it
        # process-globally on first open (module docstring has the details).
        return RtspSource(
            camera.source_url,
            transport=settings.rtsp_transport,
            name=camera.name,
            decode_width=camera.analysis.decode_width,
        )
    if kind == "onvif":
        cfg = camera.onvif
        if cfg is None or not cfg.stream_uri:
            raise SourceError("onvif stream uri not resolved")
        url = cfg.stream_uri
        if cfg.username and "@" not in (url.split("://", 1)[1].split("/", 1)[0] if "://" in url else ""):
            # Best-effort credential injection for URIs lacking userinfo.
            try:
                parts = urllib.parse.urlsplit(url)
                netloc = f"{cfg.username}:{cfg.password}@{parts.netloc}"
                url = urllib.parse.urlunsplit(
                    (parts.scheme, netloc, parts.path, parts.query, parts.fragment)
                )
            except ValueError:  # pragma: no cover - malformed URI
                log.warning("could not inject onvif credentials into %r", url)
        return RtspSource(url, transport=settings.rtsp_transport, name=camera.name, decode_width=camera.analysis.decode_width)
    custom = get_source_kind(kind)
    if custom is not None:
        return custom.builder(camera, settings)
    raise SourceError(f"unknown source kind: {kind!r}")


# ---------------------------------------------------------------------------
# LatestFrame slot
# ---------------------------------------------------------------------------


class LatestFrame:
    """Thread-safe single-slot buffer with peek semantics.

    ``get()`` does not consume the frame — every reader sees the latest frame
    and slow readers never backpressure the capture thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Frame | None = None

    def set(self, frame: Frame) -> None:
        """Store ``frame`` (replacing any previous one)."""
        with self._lock:
            self._frame = frame

    def get(self) -> Frame | None:
        """Return the latest frame without consuming it (None if empty)."""
        with self._lock:
            return self._frame

    def clear(self) -> None:
        """Drop the stored frame, if any."""
        with self._lock:
            self._frame = None

    def age_seconds(self, now: float) -> float | None:
        """Age of the stored frame relative to ``now`` (None if empty)."""
        with self._lock:
            if self._frame is None:
                return None
            return max(0.0, now - self._frame.ts)


# ---------------------------------------------------------------------------
# Capture manager
# ---------------------------------------------------------------------------

_BACKOFFS = (1.0, 2.0, 5.0, 15.0, 30.0)
_FPS_EMA = 0.15  # smoothing factor for the rolling capture FPS
#: Cap on parked zombie workers (threads that outlived their stop()). A
#: bounded deque drops the OLDEST entry, so the reference bookkeeping can
#: never grow without limit.
ZOMBIE_HISTORY_MAX = 32


def _backoff_delay(attempt: int) -> float:
    """Reconnect backoff: 1s, 2s, 5s, 15s, then capped at 30s."""
    return _BACKOFFS[min(max(attempt, 0), len(_BACKOFFS) - 1)]


class _Worker:
    """Bookkeeping for one camera's capture thread."""

    __slots__ = ("camera", "key", "slot", "thread", "stop", "source", "state", "detail", "fps", "last_frame_at", "seq")

    def __init__(self, camera: Camera, key: tuple[str, str], slot: LatestFrame) -> None:
        self.camera = camera
        self.key = key
        self.slot = slot
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()
        self.source: FrameSource | None = None
        self.state = "offline"
        self.detail = ""
        self.fps = 0.0
        self.last_frame_at = 0.0
        self.seq = -1


class CaptureManager:
    """Owns one daemon capture thread per enabled camera.

    Workers build their source via :func:`build_source`, open it with retries
    (exponential backoff), feed frames into per-camera :class:`LatestFrame`
    slots and report status transitions via the ``on_status`` callback as
    ``(camera_id, state, detail)`` with state in
    ``"online" | "offline" | "connecting" | "error"``.

    Config changes are detected by comparing ``(source_kind, source_url)``:
    when they change, the worker is replaced; other edits (analysis/stream
    settings) take effect on the worker's next (re)connect.
    """

    def __init__(
        self,
        settings: Settings,
        on_status: Callable[[str, str, str], None] | None = None,
        join_timeout: float = 2.0,
        stale_after: float = 5.0,
    ) -> None:
        self._settings = settings
        self._on_status = on_status
        self._lock = threading.RLock()
        self._workers: dict[str, _Worker] = {}
        self._slots: dict[str, LatestFrame] = {}
        # Threads that outlived a stop(): bounded; dropping the oldest entry
        # is safe (it is only a keep-alive reference, never a lease).
        self._zombies: deque[_Worker] = deque(maxlen=ZOMBIE_HISTORY_MAX)
        self._started = False
        self._join_timeout = float(join_timeout)
        self._stale_after = float(stale_after)
        self._stall_frames = 100  # silent None-reads before reconnecting

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Mark the manager started (threads spawn per camera in ``ensure``)."""
        with self._lock:
            if self._started:
                return
            self._started = True
        log.info("capture manager started")

    def stop(self) -> None:
        """Stop and join all workers, close their sources. Idempotent."""
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop.set()
        for w in workers:
            self._join(w)
        log.info("capture manager stopped (%d workers)", len(workers))

    def _join(self, w: _Worker) -> None:
        """Join a worker thread with a timeout; park stragglers as zombies."""
        th = w.thread
        if th is None or th is threading.current_thread():
            return
        if th.is_alive():
            th.join(timeout=self._join_timeout)
        if th.is_alive():
            # RTSP reads can block far longer than the join timeout; the
            # daemon thread will die with the process. Keep a reference so
            # it is not garbage-collected while running, and release any
            # parked zombie whose thread has since finished (prune on
            # release — bounded deque handles the rest by dropping oldest).
            with self._lock:
                still_running = [z for z in self._zombies if z.thread is not None and z.thread.is_alive()]
                self._zombies.clear()
                self._zombies.extend(still_running)
            self._zombies.append(w)
            log.warning("capture worker for camera %s did not stop in %.1fs", w.camera.id, self._join_timeout)

    # -- worker management ---------------------------------------------------

    def ensure(self, camera: Camera) -> None:
        """Start or restart the worker so it matches the camera config.

        A worker is (re)spawned when none exists, the camera is enabled and
        either the source config ``(kind, url)`` changed or the previous
        worker was removed. Disabled cameras never get a worker.
        """
        key = (str(camera.source_kind), str(camera.source_url))
        with self._lock:
            current = self._workers.get(camera.id)
        if current is not None:
            current.camera = camera  # refresh snapshot for the next reconnect
            if current.key == key and camera.enabled:
                return
            self._stop_worker(current)

        if not camera.enabled:
            with self._lock:
                self._workers.pop(camera.id, None)
            slot = self._slots.get(camera.id)
            if slot is not None:
                slot.clear()
            return

        with self._lock:
            worker = _Worker(camera, key, self.slot(camera.id))
            worker.thread = threading.Thread(
                target=self._worker_loop,
                args=(worker,),
                name=f"capture-{camera.id[:8]}",
                daemon=True,
            )
            self._workers[camera.id] = worker
            worker.thread.start()
        log.info(
            "spawned capture worker for camera %s (%s %s)",
            camera.id,
            camera.source_kind,
            _redact_url(camera.source_url),
        )

    def remove(self, camera_id: str) -> None:
        """Stop and drop the worker (and its frames) for a camera."""
        with self._lock:
            worker = self._workers.pop(camera_id, None)
            slot = self._slots.get(camera_id)
        if worker is not None:
            worker.stop.set()
            self._join(worker)
        if slot is not None:
            slot.clear()

    def _stop_worker(self, worker: _Worker) -> None:
        with self._lock:
            if self._workers.get(worker.camera.id) is worker:
                self._workers.pop(worker.camera.id, None)
        worker.stop.set()
        self._join(worker)

    # -- accessors -----------------------------------------------------------

    def slot(self, camera_id: str) -> LatestFrame:
        """Return (creating on demand) the latest-frame slot for a camera."""
        with self._lock:
            slot = self._slots.get(camera_id)
            if slot is None:
                slot = LatestFrame()
                self._slots[camera_id] = slot
            return slot

    def stats(self, camera_id: str) -> dict:
        """Capture stats for a camera:
        ``{"state", "detail", "fps_capture", "last_frame_at", "seq"}``.
        """
        with self._lock:
            worker = self._workers.get(camera_id)
            if worker is None:
                return {"state": "offline", "detail": "", "fps_capture": 0.0, "last_frame_at": 0.0, "seq": -1}
            fps = worker.fps
            last = worker.last_frame_at
            if last > 0 and now_unix() - last > 2.0:
                fps = 0.0  # no frames recently: don't advertise a stale rate
            return {
                "state": worker.state,
                "detail": worker.detail,
                "fps_capture": round(fps, 2),
                "last_frame_at": last,
                "seq": worker.seq,
            }

    def alive(self, camera_id: str) -> bool:
        """True when the worker thread runs and produced a frame recently."""
        with self._lock:
            worker = self._workers.get(camera_id)
            if worker is None:
                return False
            thread = worker.thread
            last = worker.last_frame_at
        if thread is None or not thread.is_alive():
            return False
        return last > 0 and (now_unix() - last) <= self._stale_after

    # -- worker internals ----------------------------------------------------

    def _emit(self, worker: _Worker, state: str, detail: str) -> None:
        """Update worker state and invoke the on_status callback on changes."""
        with self._lock:
            changed = worker.state != state or worker.detail != detail
            worker.state = state
            worker.detail = detail
        if not changed or self._on_status is None:
            return
        try:
            self._on_status(worker.camera.id, state, detail)
        except Exception:  # pragma: no cover - callback must not kill the worker
            log.exception("on_status callback failed for camera %s", worker.camera.id)

    def _on_frame(self, worker: _Worker, frame: Frame) -> None:
        """Deliver a frame to the slot and update rolling stats.

        Deliberately NOT a frame-consumer tap: this runs in the capture hot
        path at full source fps and adding per-consumer callbacks here would
        put non-capture work on the capture thread. Consumers such as the ReID
        collector hook the analysis pipeline instead
        (``AnalysisEngine.register_post_tick``) — the cheapest existing point
        where decoded frames pass per camera (see inference/pipeline.py).
        """
        now = now_unix()
        with self._lock:
            dt = now - worker.last_frame_at
            if 0 < dt < 10.0:
                inst = 1.0 / dt
                worker.fps = inst if worker.fps <= 0 else (1.0 - _FPS_EMA) * worker.fps + _FPS_EMA * inst
            worker.last_frame_at = now
            worker.seq = frame.seq
            first = worker.state != "online"
        worker.slot.set(frame)
        if first:
            self._emit(worker, "online", "")

    def _worker_loop(self, worker: _Worker) -> None:
        """Body of one capture thread: open with backoff, read, deliver."""
        camera_id = worker.camera.id
        log.info("capture worker started for camera %s", camera_id)
        attempt = 0
        self._emit(worker, "connecting", "starting")
        while not worker.stop.is_set():
            try:
                source = build_source(worker.camera, self._settings)
            except SourceError as exc:
                self._emit(worker, "error", str(exc))
                if worker.stop.wait(_backoff_delay(attempt)):
                    break
                attempt += 1
                continue
            except Exception as exc:  # degrade gracefully, never kill the thread
                log.exception("build_source failed unexpectedly for camera %s", camera_id)
                self._emit(worker, "error", f"internal error: {exc}")
                if worker.stop.wait(_backoff_delay(attempt)):
                    break
                attempt += 1
                continue

            self._emit(worker, "connecting", "")
            try:
                source.open()
            except SourceError as exc:
                self._emit(worker, "offline", str(exc))
                try:
                    source.close()
                except Exception:  # pragma: no cover - defensive
                    pass
                if worker.stop.wait(_backoff_delay(attempt)):
                    break
                attempt += 1
                continue

            attempt = 0
            worker.source = source
            misses = 0
            while not worker.stop.is_set():
                try:
                    frame = source.read()
                except SourceError as exc:
                    self._emit(worker, "offline", str(exc))
                    break
                if frame is None:
                    misses += 1
                    if misses >= self._stall_frames:
                        self._emit(worker, "offline", "no frames from source")
                        break
                    worker.stop.wait(0.02)
                    continue
                misses = 0
                self._on_frame(worker, frame)

            try:
                source.close()
            except Exception:  # pragma: no cover - defensive
                log.debug("error closing source for camera %s", camera_id, exc_info=True)
            worker.source = None
            if worker.stop.is_set():
                break
            attempt += 1
            if worker.stop.wait(_backoff_delay(attempt)):
                break

        self._emit(worker, "offline", "capture stopped")
        log.info("capture worker exited for camera %s", camera_id)
