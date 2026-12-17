"""Server-side ONVIF Profile G replay relay.

Flow for one playback request:

1. Resolve the recording token (``GetRecordingInformation`` / cover lookup) and
   ``GetReplayUri`` through :class:`nanovision.cameras.nvr_client.NvrClient`
   (vendor adapter params included).
2. Open the returned URI with PyAV (``av`` imported lazily; missing dependency
   raises :class:`NvrDependencyError` -> API 503 ``dependency_unavailable``).
3. Seek toward the requested start offset where supported; fall back to the
   stream head when the protocol/device refuses the seek.
4. Decode video frames in a background worker thread, resize/JPEG-encode them
   (bounded width/quality/fps, optional timestamp overlay) and push them into a
   small bounded queue consumed by the API's MJPEG generator.
5. Stop at the wall-clock ``duration`` deadline (or when the consumer closes the
   generator / client disconnects) and release the container cleanly.

The worker owns the PyAV container for its entire lifetime, so container
methods are never called concurrently from the event loop.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

from nanovision.cameras import nvr_client
from nanovision.cameras.nvr_client import (
    NvrClient,
    NvrClientConfig,
    NvrDependencyError,
    NvrDeviceError,
    NvrError,
    NvrRecordingNotFoundError,
    NvrValidationError,
)

log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_JPEG_QUALITY",
    "DEFAULT_MAX_FPS",
    "DEFAULT_MAX_WIDTH",
    "MAX_DURATION_SECONDS",
    "MIN_DURATION_SECONDS",
    "ReplaySession",
    "format_mjpeg_part",
    "open_replay_session",
]

DEFAULT_MAX_FPS = 12.0
DEFAULT_MAX_WIDTH = 1280
DEFAULT_JPEG_QUALITY = 75
MIN_DURATION_SECONDS = 5.0
MAX_DURATION_SECONDS = 3600.0
_QUEUE_SIZE = 4
_READY_SLACK_SECONDS = 1.0


def format_mjpeg_part(jpeg: bytes) -> bytes:
    """Frame a JPEG as one ``--frame`` multipart part (same as live stream)."""
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
    )


def _signal_ready(loop: asyncio.AbstractEventLoop, future: asyncio.Future, value: Any) -> None:
    def _set() -> None:
        if not future.done():
            future.set_result(value)

    try:
        loop.call_soon_threadsafe(_set)
    except RuntimeError:
        # Event loop already closed (server/test teardown); nothing to signal.
        pass


def _open_container(
    av: Any,
    uri: str,
    transport: str,
    open_timeout: float,
    read_timeout: float,
) -> Any:
    """Open a replay URI with PyAV (RTSP transport option when applicable)."""
    options: dict[str, str] = {}
    if uri.lower().startswith("rtsp"):
        options["rtsp_transport"] = transport if transport in ("tcp", "udp") else "tcp"
    timeout: Any = (open_timeout, read_timeout)
    kwargs: dict[str, Any] = {"mode": "r", "timeout": timeout}
    if options:
        kwargs["options"] = options
    try:
        return av.open(uri, **kwargs)
    except TypeError:
        # Older PyAV versions only accept a single float timeout.
        kwargs["timeout"] = open_timeout
        return av.open(uri, **kwargs)


def _video_stream(container: Any) -> Any:
    streams = getattr(getattr(container, "streams", None), "video", None)
    try:
        candidates = list(streams or [])
    except TypeError:  # pragma: no cover - defensive
        candidates = []
    if not candidates:
        raise RuntimeError("replay stream has no video stream")
    return candidates[0]


#: FFmpeg ``AVFMT_NOTIMESTAMPS`` (live/multipart MJPEG has no seek timeline).
_AVFMT_NOTIMESTAMPS = 0x80


def _seek_supported(container: Any, stream: Any) -> bool:
    """Best-effort check before calling ``container.seek``.

    Formats flagged ``AVFMT_NOTIMESTAMPS`` (MJPEG-over-HTTP streams such as the
    simulator's replay endpoint) cannot seek by timestamp; calling seek on
    them can block forever reading forward. Known-duration containers (files,
    recording segments) and RTSP replay sessions are attempted; RTSP failures
    are handled by reopening at the stream head.
    """
    fmt = getattr(container, "format", None)
    flags = int(getattr(fmt, "flags", 0) or 0)
    if flags & _AVFMT_NOTIMESTAMPS:
        return False
    if getattr(container, "duration", None) is not None:
        return True
    if getattr(stream, "duration", None) is not None:
        return True
    return True


def _encode_frame(
    cv2: Any,
    frame: Any,
    *,
    max_width: int,
    jpeg_quality: int,
    overlay: bool,
    stamp_ts: float,
) -> bytes:
    """Convert one decoded PyAV frame to a bounded JPEG (optional timestamp)."""
    array = frame.to_ndarray(format="bgr24")
    height, width = array.shape[:2]
    if max_width and width > max_width:
        scale = float(max_width) / float(width)
        target = (int(max_width), max(1, int(round(height * scale))))
        array = cv2.resize(array, target, interpolation=cv2.INTER_AREA)
    if overlay:
        if not array.flags.writeable:
            array = array.copy()
        try:
            text = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp_ts))
        except (OverflowError, OSError, ValueError):
            text = ""
        if text:
            origin = (10, max(18, array.shape[0] - 12))
            cv2.putText(
                array, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                array,
                text,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
    ok, buffer = cv2.imencode(
        ".jpg", array, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not ok:
        raise RuntimeError("JPEG encoding of replay frame failed")
    return buffer.tobytes()


def _put_with_abort(
    target: queue.Queue,
    item: Any,
    stop_event: threading.Event,
    deadline_box: list[float],
    poll: float = 0.1,
) -> bool:
    """Put into a bounded queue unless stopped/deadline; False when aborted."""
    deadline = 0.0
    while True:
        if stop_event.is_set():
            return False
        now = time.monotonic()
        deadline = deadline_box[0]
        if deadline and now >= deadline:
            return False
        wait = poll
        if deadline:
            wait = max(0.01, min(poll, deadline - now))
        try:
            target.put(item, timeout=wait)
            return True
        except queue.Full:
            continue


class ReplaySession:
    """One live replay relay: async JPEG iterator + cleanup handle."""

    def __init__(
        self,
        *,
        frames: queue.Queue,
        stop_event: threading.Event,
        thread: threading.Thread,
        deadline_box: list[float],
    ) -> None:
        self._queue = frames
        self._stop = stop_event
        self._thread = thread
        self._deadline_box = deadline_box
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def deadline(self) -> float:
        return self._deadline_box[0]

    async def iter_jpegs(self) -> AsyncIterator[bytes]:
        """Yield JPEG frames until the recording ends/duration expires/closed."""
        try:
            while True:
                if self._closed:
                    return
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    if not self._thread.is_alive():
                        # Thread exited; one final drain attempt, then stop.
                        try:
                            item = self._queue.get_nowait()
                        except queue.Empty:
                            return
                    else:
                        deadline = self._deadline_box[0]
                        if deadline and time.monotonic() >= deadline:
                            self._stop.set()
                            return
                        await asyncio.sleep(0.02)
                        continue
                if item is None:
                    return
                yield item
        finally:
            # Stop the producer even if the consumer stops early/cancels.
            self._stop.set()

    async def aclose(self) -> None:
        """Stop the worker and wait (bounded) for it to release its container."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            try:
                await asyncio.to_thread(thread.join, 1.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("waiting for replay worker failed: %s", exc)


def _replay_worker(
    *,
    av: Any,
    cv2: Any,
    uri: str,
    transport: str,
    start_ts: float,
    offset_seconds: float,
    duration: float,
    max_fps: float,
    max_width: int,
    jpeg_quality: int,
    overlay: bool,
    secret_password: str,
    open_timeout: float,
    read_timeout: float,
    frames: queue.Queue,
    stop_event: threading.Event,
    deadline_box: list[float],
    loop: asyncio.AbstractEventLoop,
    ready_future: asyncio.Future,
) -> None:
    """Producer thread: owns the container, decodes and queues JPEGs."""
    container: Any = None
    ready_sent = False
    try:
        def _open_and_seek() -> tuple[Any, Any]:
            opened = _open_container(av, uri, transport, open_timeout, read_timeout)
            stream = _video_stream(opened)
            if offset_seconds > 0.25 and _seek_supported(opened, stream):
                try:
                    opened.seek(int(offset_seconds * av.time_base), backward=True)
                except Exception as exc:
                    log.debug(
                        "replay seek to %.1fs unsupported (%s); using stream head",
                        offset_seconds,
                        nvr_client.scrub_text(
                            nvr_client.concise_error(exc), secret_password
                        ),
                    )
                    try:
                        opened.close()
                    except Exception:
                        pass
                    opened = _open_container(av, uri, transport, open_timeout, read_timeout)
                    stream = _video_stream(opened)
            return opened, stream

        container, stream = _open_and_seek()
        decoder = container.decode(stream)
        try:
            first_frame = next(decoder)
        except StopIteration as exc:
            raise RuntimeError("replay stream produced no video frames") from exc

        stream_started = time.monotonic()
        deadline_box[0] = stream_started + max(duration, 0.1)
        first_stamp = start_ts if start_ts > 0 else time.time()
        first_jpeg = _encode_frame(
            cv2,
            first_frame,
            max_width=max_width,
            jpeg_quality=jpeg_quality,
            overlay=overlay,
            stamp_ts=first_stamp,
        )
        if not _put_with_abort(frames, first_jpeg, stop_event, deadline_box):
            return
        _signal_ready(loop, ready_future, None)
        ready_sent = True
        last_emit = time.monotonic()
        interval = 1.0 / max_fps if max_fps and max_fps > 0 else 0.0

        for frame in decoder:
            if stop_event.is_set():
                break
            now = time.monotonic()
            deadline = deadline_box[0]
            if deadline and now >= deadline:
                break
            if interval and (now - last_emit) < interval:
                # Decode/drain quickly to keep up with the source, but only
                # encode+emit at the bounded relay frame rate.
                continue
            stamp = start_ts + (now - stream_started) if start_ts > 0 else time.time()
            jpeg = _encode_frame(
                cv2,
                frame,
                max_width=max_width,
                jpeg_quality=jpeg_quality,
                overlay=overlay,
                stamp_ts=stamp,
            )
            if not _put_with_abort(frames, jpeg, stop_event, deadline_box):
                break
            last_emit = time.monotonic()
    except BaseException as exc:  # noqa: BLE001 - reported via ready_future/log
        if isinstance(exc, asyncio.CancelledError):
            pass
        if not ready_sent:
            _signal_ready(loop, ready_future, exc)
        else:
            log.debug(
                "replay stream ended with error: %s",
                nvr_client.scrub_text(nvr_client.concise_error(exc), secret_password),
            )
    finally:
        if container is not None:
            try:
                container.close()
            except Exception as exc:
                log.debug(
                    "closing replay container failed: %s",
                    nvr_client.scrub_text(
                        nvr_client.concise_error(exc), secret_password
                    ),
                )
        # Sentinel wakes a polling consumer immediately after normal end.
        try:
            frames.put_nowait(None)
        except queue.Full:
            try:
                frames.get_nowait()
                frames.put_nowait(None)
            except Exception:
                pass
        if not ready_sent:
            _signal_ready(loop, ready_future, None)


async def open_replay_session(
    camera: Any,
    connection: NvrClientConfig,
    start_ts: float,
    duration: float,
    recording_token: str | None = None,
    *,
    timeout: float | None = None,
    max_fps: float = DEFAULT_MAX_FPS,
    max_width: int = DEFAULT_MAX_WIDTH,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    overlay: bool = True,
) -> ReplaySession:
    """Resolve a Profile G recording, open PyAV and return a ready session.

    Raises:
      - :class:`NvrDependencyError` when PyAV/OpenCV is unavailable,
      - :class:`NvrRecordingNotFoundError` when no recording covers ``start_ts``,
      - :class:`NvrUnsupportedError` / :class:`NvrDeviceError` for ONVIF errors,
      - :class:`NvrValidationError` for bad parameters.
    """
    del camera  # reserved for call-site symmetry/logging; connection is resolved
    try:
        start = float(start_ts)
    except (TypeError, ValueError) as exc:
        raise NvrValidationError("start must be a unix timestamp") from exc
    try:
        wall_duration = float(duration)
    except (TypeError, ValueError) as exc:
        raise NvrValidationError("duration must be a number of seconds") from exc
    if wall_duration <= 0:
        raise NvrValidationError("duration must be positive")
    wall_duration = min(wall_duration, MAX_DURATION_SECONDS)
    max_fps = max(0.5, min(float(max_fps or DEFAULT_MAX_FPS), 30.0))
    max_width = max(64, min(int(max_width or DEFAULT_MAX_WIDTH), 3840))
    jpeg_quality = max(20, min(int(jpeg_quality or DEFAULT_JPEG_QUALITY), 95))

    # ---- 1. optional deps (lazy; distinct 503 error) -----------------------
    try:
        import av  # type: ignore[import-not-found]
    except ImportError as exc:
        raise NvrDependencyError(
            "PyAV (av) is not installed; NVR replay requires the 'av' package"
        ) from exc
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise NvrDependencyError(
            "OpenCV (cv2) is not installed; NVR replay requires OpenCV"
        ) from exc

    client_cfg = connection
    if timeout is not None:
        client_cfg = replace(connection, timeout=max(float(timeout), 0.1))

    # ---- 2. resolve token/recording + replay URI via Profile G -------------
    client = NvrClient(client_cfg)
    try:
        token = (recording_token or "").strip() or client_cfg.recording_token
        recording = None
        if not token:
            recording = await client.find_recording_at(start)
            if recording is None:
                raise NvrRecordingNotFoundError(
                    f"no NVR recording covers start time {int(start)}"
                )
            token = recording.recording_token
        else:
            try:
                recording = await client.get_recording_information(token)
            except asyncio.CancelledError:
                raise
            except NvrError as exc:
                log.debug(
                    "GetRecordingInformation failed for %s: %s",
                    token,
                    nvr_client.scrub_text(str(exc), client_cfg.password),
                )
                recording = None
        rec_start = recording.start_ts if recording is not None else None
        rec_end = recording.end_ts if recording is not None else None
        end_ts = start + wall_duration
        if rec_end is not None and rec_end > start:
            end_ts = min(end_ts, float(rec_end))
        if end_ts <= start:
            end_ts = start + wall_duration
        uri = await client.get_replay_uri(token, start, end_ts)
    finally:
        await client.aclose()

    offset_seconds = max(0.0, start - float(rec_start)) if rec_start is not None else 0.0

    # ---- 3. spawn worker + wait for the first frame ------------------------
    loop = asyncio.get_running_loop()
    frames: queue.Queue = queue.Queue(maxsize=_QUEUE_SIZE)
    stop_event = threading.Event()
    deadline_box = [0.0]
    ready_future: asyncio.Future = loop.create_future()
    server_timeout = max(float(client_cfg.timeout or 0.1), 1.0)
    open_timeout = max(1.0, min(server_timeout, 8.0))
    read_timeout = max(1.0, min(server_timeout, 5.0))
    thread = threading.Thread(
        target=_replay_worker,
        name="nvr-replay",
        daemon=True,
        kwargs={
            "av": av,
            "cv2": cv2,
            "uri": uri,
            "transport": client_cfg.transport,
            "start_ts": start,
            "offset_seconds": offset_seconds,
            "duration": wall_duration,
            "max_fps": max_fps,
            "max_width": max_width,
            "jpeg_quality": jpeg_quality,
            "overlay": overlay,
            "secret_password": client_cfg.password,
            "open_timeout": open_timeout,
            "read_timeout": read_timeout,
            "frames": frames,
            "stop_event": stop_event,
            "deadline_box": deadline_box,
            "loop": loop,
            "ready_future": ready_future,
        },
    )
    thread.start()
    session = ReplaySession(
        frames=frames,
        stop_event=stop_event,
        thread=thread,
        deadline_box=deadline_box,
    )
    try:
        outcome = await asyncio.wait_for(
            ready_future, timeout=open_timeout + read_timeout + _READY_SLACK_SECONDS
        )
    except TimeoutError as exc:
        await session.aclose()
        raise NvrDeviceError("timed out opening NVR replay stream") from exc
    except asyncio.CancelledError:
        await session.aclose()
        raise
    if isinstance(outcome, BaseException):
        await session.aclose()
        if isinstance(outcome, NvrError):
            raise outcome
        message = nvr_client.scrub_text(
            nvr_client.concise_error(outcome), client_cfg.password
        )
        raise NvrDeviceError(f"could not open NVR replay stream: {message}")
    return session
