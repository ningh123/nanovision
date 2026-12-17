"""MJPEG StreamHub: latest-frame cache + per-client fan-out with drop-oldest.

The analysis engine (worker thread) calls :meth:`StreamHub.update_jpeg` /
:meth:`StreamHub.update_raw`; each update becomes the camera's latest frame and
is pushed to attached clients over ``loop.call_soon_threadsafe``. Every client
gets an ``asyncio.Queue(maxsize=2)``: slow consumers drop the oldest frame
instead of back-pressuring the engine. MJPEG and snapshot endpoints consume
through :meth:`stream_jpegs` and the ``latest_*`` accessors.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator

log = logging.getLogger(__name__)

__all__ = ["StreamHub"]

_QUEUE_SIZE = 2  # per-client frames buffered; drop-oldest beyond that


class _Client:
    """One attached MJPEG consumer."""

    __slots__ = ("handle", "annotated", "queue", "loop")

    def __init__(self, handle: int, annotated: bool, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop) -> None:
        self.handle = handle
        self.annotated = annotated
        self.queue = queue
        self.loop = loop


class _Feed:
    """Per-camera latest frames plus its attached clients."""

    __slots__ = ("annotated", "raw", "clients")

    def __init__(self) -> None:
        self.annotated: tuple[bytes, float] | None = None  # (jpeg, ts)
        self.raw: tuple[bytes, float] | None = None
        self.clients: dict[int, _Client] = {}


def _put_drop_oldest(queue: asyncio.Queue, item: tuple[bytes, float]) -> None:
    """Queue put executed on the event-loop thread; never blocks, never grows."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:  # pragma: no cover - defensive
        pass


class StreamHub:
    """Latest-JPEG cache and fan-out for MJPEG streams and snapshots."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._feeds: dict[str, _Feed] = {}
        self._next_handle = 1

    # -- producer side (called from the engine thread) ------------------------

    def update_jpeg(self, camera_id: str, jpeg: bytes, ts: float) -> None:
        """Store and fan out the latest *annotated* frame (thread-safe)."""
        self._update(camera_id, jpeg, ts, annotated=True)

    def update_raw(self, camera_id: str, jpeg: bytes, ts: float) -> None:
        """Store and fan out the latest *raw* (no overlay) frame (thread-safe)."""
        self._update(camera_id, jpeg, ts, annotated=False)

    def _update(self, camera_id: str, jpeg: bytes, ts: float, annotated: bool) -> None:
        with self._lock:
            feed = self._feeds.get(camera_id)
            if feed is None:
                feed = _Feed()
                self._feeds[camera_id] = feed
            if annotated:
                feed.annotated = (jpeg, ts)
            else:
                feed.raw = (jpeg, ts)
            targets = [c for c in feed.clients.values() if c.annotated == annotated]
        for client in targets:
            try:
                client.loop.call_soon_threadsafe(_put_drop_oldest, client.queue, (jpeg, ts))
            except RuntimeError:
                # Owner event loop is gone; client will be cleaned up by detach.
                pass

    # -- consumer side ---------------------------------------------------------

    def attach(self, camera_id: str, annotated: bool = True) -> int:
        """Register a client for a camera feed; returns a handle for detach."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:  # pragma: no cover - programming error
            raise RuntimeError("StreamHub.attach must be called from async context") from exc
        with self._lock:
            feed = self._feeds.get(camera_id)
            if feed is None:
                feed = _Feed()
                self._feeds[camera_id] = feed
            handle = self._next_handle
            self._next_handle += 1
            client = _Client(handle, annotated, asyncio.Queue(maxsize=_QUEUE_SIZE), loop)
            feed.clients[handle] = client
        return handle

    def detach(self, camera_id: str, handle: int) -> None:
        """Remove a previously attached client."""
        with self._lock:
            feed = self._feeds.get(camera_id)
            if feed is not None:
                feed.clients.pop(handle, None)

    async def stream_jpegs(
        self, camera_id: str, handle: int, max_fps: float | None = None
    ) -> AsyncIterator[bytes]:
        """Yield JPEG frames for one client: latest frame first, then updates.

        ``max_fps`` (when given) throttles delivery for slow clients. Ends when
        the handle is detached or the client generator is closed.
        """
        with self._lock:
            feed = self._feeds.get(camera_id)
            client = feed.clients.get(handle) if feed is not None else None
        if client is None:
            return
        interval = 1.0 / max_fps if max_fps and max_fps > 0 else 0.0

        latest = feed.annotated if client.annotated else feed.raw
        if latest is not None and latest[0]:
            yield latest[0]

        last_yield = time.monotonic()
        while True:
            with self._lock:
                still_attached = feed.clients.get(handle) is client
            if not still_attached:
                return
            try:
                item = await asyncio.wait_for(client.queue.get(), timeout=2.0)
            except TimeoutError:
                continue
            if interval:
                pause = interval - (time.monotonic() - last_yield)
                if pause > 0:
                    await asyncio.sleep(pause)
            jpeg, _ts = item
            last_yield = time.monotonic()
            if jpeg:
                yield jpeg

    # -- accessors --------------------------------------------------------------

    def latest_annotated(self, camera_id: str) -> bytes | None:
        """Latest annotated (overlay) JPEG for a camera, if any."""
        with self._lock:
            feed = self._feeds.get(camera_id)
            return feed.annotated[0] if feed is not None and feed.annotated else None

    def latest_raw(self, camera_id: str) -> bytes | None:
        """Latest raw (no overlay) JPEG for a camera, if any."""
        with self._lock:
            feed = self._feeds.get(camera_id)
            return feed.raw[0] if feed is not None and feed.raw else None

    def raw_snapshot(self, camera_id: str) -> bytes | None:
        """Alias of :meth:`latest_raw` (SPEC section 6 name)."""
        return self.latest_raw(camera_id)

    def clients(self, camera_id: str) -> int:
        """Number of attached stream clients for a camera (annotated + raw)."""
        with self._lock:
            feed = self._feeds.get(camera_id)
            return len(feed.clients) if feed is not None else 0

    def raw_clients(self, camera_id: str) -> int:
        """Number of attached raw (no-overlay) stream clients for a camera.

        The analysis engine uses this to skip raw JPEG re-encoding when nobody
        consumes the raw feed (the annotated stream and snapshots are unaffected).
        """
        with self._lock:
            feed = self._feeds.get(camera_id)
            if feed is None:
                return 0
            return sum(1 for client in feed.clients.values() if not client.annotated)

    def stats(self) -> dict:
        """Hub summary for diagnostics and ``/system/health``."""
        with self._lock:
            per_camera = {}
            total_clients = 0
            for camera_id, feed in self._feeds.items():
                clients = len(feed.clients)
                total_clients += clients
                per_camera[camera_id] = {
                    "clients": clients,
                    "has_annotated": feed.annotated is not None,
                    "has_raw": feed.raw is not None,
                    "last_ts": max(
                        feed.annotated[1] if feed.annotated else 0.0,
                        feed.raw[1] if feed.raw else 0.0,
                    ),
                }
            return {"cameras": len(per_camera), "clients": total_clients, "per_camera": per_camera}
