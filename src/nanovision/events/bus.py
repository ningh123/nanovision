"""In-process asyncio pub/sub bus.

Fan-out is one ``asyncio.Queue`` per subscriber. Worker threads (capture,
analysis engine) enter via ``publish_threadsafe`` -> ``loop.call_soon_threadsafe``,
so all queue manipulation happens on the event loop thread.

Delivery guarantees, per subscriber queue:

- Coalescable messages (``camera.status``, ``detections``, ``stream.stats``,
  ``metrics``) collapse onto the newest per ``(type, camera_id)`` key: an
  older message with the same key already in the queue is replaced by the
  newer one, whether or not the queue is full.
- ``event.created`` / ``event.updated`` are never dropped. When the queue is
  full and no room can be made, the subscriber is marked *overflowed*;
  ``next()`` then raises :class:`BusOverflowError` so the WebSocket layer can
  close the connection (the client resyncs via the ``hello`` bootstrap).
- Overflowed subscribers are garbage-collected: once ``overflow_ttl_seconds``
  (60) have elapsed since the mark, the next fan-out removes them from the
  registry so a dead connection cannot leak a subscriber.

The bus is a pure fan-out: publishers build the message envelope
(``type``/``ts``/payload); the bus adds nothing.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

log = logging.getLogger(__name__)


def _mono() -> float:
    """Monotonic clock (module-level so tests can fake it)."""
    return time.monotonic()


#: Message types that may collapse onto their newest instance per camera.
COALESCABLE_TYPES = frozenset({"camera.status", "detections", "stream.stats", "metrics"})

#: Message types that must never be dropped on a full queue.
PROTECTED_TYPES = frozenset({"event.created", "event.updated"})


class BusOverflowError(RuntimeError):
    """Raised by ``EventBus.next`` after the subscriber queue was closed as overflowed."""


def topic_for(message: dict[str, Any]) -> str:
    """Map a message type to its subscription topic.

    ``event.*`` -> ``"events"``, ``camera.status`` -> ``"cameras"``, everything
    else (``detections``, ``stream.stats``, ``metrics``) maps to its own name.
    """
    message_type = str(message.get("type", ""))
    if message_type.startswith("event."):
        return "events"
    if message_type == "camera.status":
        return "cameras"
    return message_type


def coalesce_key(message: dict[str, Any]) -> tuple[str, str] | None:
    """Coalescing key ``(type, camera_id)`` for coalescable messages, else None.

    ``detections``/``stream.stats``/``metrics`` carry a top-level ``camera_id``;
    ``camera.status`` carries a nested ``camera`` dict, keyed by ``camera["id"]``.
    """
    message_type = str(message.get("type", ""))
    if message_type in ("detections", "stream.stats", "metrics"):
        camera_id = message.get("camera_id")
        return (message_type, str(camera_id)) if camera_id is not None else None
    if message_type == "camera.status":
        camera = message.get("camera")
        if isinstance(camera, dict) and camera.get("id") is not None:
            return (message_type, str(camera["id"]))
    return None


class _Subscriber:
    """One consumer: topic filter plus its bounded queue."""

    __slots__ = ("id", "topics", "queue", "overflowed", "overflowed_at")

    def __init__(self, sub_id: int, topics: set[str] | None, max_queue: int) -> None:
        self.id = sub_id
        self.topics = topics  # None => all topics
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=max_queue)
        self.overflowed = False
        self.overflowed_at: float | None = None


class EventBus:
    """Asyncio pub/sub with a thread bridge and per-camera coalescing."""

    COALESCABLE = set(COALESCABLE_TYPES)

    def __init__(self, max_queue: int = 256, overflow_ttl_seconds: float = 60.0) -> None:
        self._max_queue = max(1, int(max_queue))
        self._overflow_ttl = max(0.0, float(overflow_ttl_seconds))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subs: dict[int, _Subscriber] = {}
        self._next_id = 1
        # Guards subscriber registration; publish paths only read the dict and
        # run on the loop thread.
        self._registry_lock = threading.Lock()

    # -- wiring ---------------------------------------------------------------

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Install the event loop used by ``publish_threadsafe``. Call once at startup."""
        self._loop = loop

    def subscribe(self, topics: set[str] | None = None) -> int:
        """Register a subscriber; ``None`` (default) receives every topic."""
        with self._registry_lock:
            sub_id = self._next_id
            self._next_id += 1
            self._subs[sub_id] = _Subscriber(
                sub_id, set(topics) if topics is not None else None, self._max_queue
            )
            return sub_id

    def unsubscribe(self, sub_id: int) -> None:
        """Remove a subscriber; unknown ids are ignored."""
        with self._registry_lock:
            self._subs.pop(sub_id, None)

    def subscriber_count(self) -> int:
        """Number of currently registered subscribers."""
        return len(self._subs)

    # -- consuming ------------------------------------------------------------

    async def next(self, sub_id: int, timeout: float | None = None) -> dict[str, Any] | None:
        """Await the next message for a subscriber.

        Returns ``None`` on timeout and when the subscriber is unknown.
        Raises :class:`BusOverflowError` once the subscriber's queue has been
        closed as overflowed (the server should close the WebSocket).
        """
        subscriber = self._subs.get(sub_id)
        if subscriber is None:
            return None
        if subscriber.overflowed:
            raise BusOverflowError(f"subscriber {sub_id} queue overflowed")
        try:
            if timeout is None:
                return await subscriber.queue.get()
            return await asyncio.wait_for(subscriber.queue.get(), timeout)
        except TimeoutError:  # asyncio.TimeoutError is the builtin since 3.11
            return None

    # -- producing ------------------------------------------------------------

    async def publish(self, message: dict[str, Any]) -> None:
        """Publish from asyncio code (must run on the loop thread)."""
        self._fan_out(message)

    def publish_threadsafe(self, message: dict[str, Any]) -> None:
        """Publish from any thread.

        Drops the message (debug log) when the loop was never set or is closed;
        otherwise marshals the fan-out onto the loop thread.
        """
        loop = self._loop
        if loop is None:
            log.debug(
                "event bus: dropping %r message (event loop not set)",
                message.get("type"),
            )
            return
        try:
            loop.call_soon_threadsafe(self._fan_out, message)
        except RuntimeError:
            log.debug("event bus: loop closed, dropping %r message", message.get("type"))

    # -- internals (loop thread only) -----------------------------------------

    def _fan_out(self, message: dict[str, Any]) -> None:
        """Deliver a message to every matching, healthy subscriber queue.

        Doubles as the overflow reaper: subscribers marked overflowed longer
        than ``overflow_ttl_seconds`` ago are removed from the registry (the
        WebSocket layer has had ample time to observe the overflow and close;
        GC only prevents registry leaks).
        """
        topic = topic_for(message)
        with self._registry_lock:
            subscribers = list(self._subs.values())
        now = _mono()
        stale_ids: list[int] = []
        for subscriber in subscribers:
            if subscriber.overflowed:
                marked = subscriber.overflowed_at or 0.0
                if self._overflow_ttl <= 0 or now - marked > self._overflow_ttl:
                    stale_ids.append(subscriber.id)
                continue
            if subscriber.topics is not None and topic not in subscriber.topics:
                continue
            self._offer(subscriber, message)
        if stale_ids:
            with self._registry_lock:
                for sub_id in stale_ids:
                    if sub_id in self._subs and self._subs[sub_id].overflowed:
                        del self._subs[sub_id]
            log.info(
                "event bus: garbage-collected %d overflowed subscriber(s) after %.0fs",
                len(stale_ids),
                self._overflow_ttl,
            )

    def _offer(self, subscriber: _Subscriber, message: dict[str, Any]) -> None:
        """Enqueue one message for one subscriber, applying the drop policy."""
        key = coalesce_key(message)
        if key is not None and self._replace_same_key(subscriber, key, message):
            return
        if not subscriber.queue.full():
            subscriber.queue.put_nowait(message)
            return
        message_type = str(message.get("type", ""))
        if message_type in PROTECTED_TYPES:
            subscriber.overflowed = True
            subscriber.overflowed_at = _mono()
            log.warning(
                "event bus: subscriber %s overflowed on %s; closing its queue",
                subscriber.id,
                message_type,
            )
        else:
            log.debug(
                "event bus: subscriber %s queue full; dropping %r message",
                subscriber.id,
                message_type,
            )

    def _replace_same_key(
        self, subscriber: _Subscriber, key: tuple[str, str], message: dict[str, Any]
    ) -> bool:
        """Drop the queued message with the same coalescing key and enqueue the newer one.

        Returns True when the message was enqueued. Scanning replaces proactively
        (not only when full) so a slow consumer always sees just the latest value
        per camera. Preserves the order of untouched messages.
        """
        kept: list[dict[str, Any]] = []
        replaced = False
        while True:
            try:
                old = subscriber.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not replaced and coalesce_key(old) == key:
                replaced = True  # drop the older instance
                continue
            kept.append(old)
        for old in kept:
            subscriber.queue.put_nowait(old)  # cannot fill: net size only shrank
        if not replaced:
            return False
        subscriber.queue.put_nowait(message)  # room is guaranteed (>= 1 slot freed)
        return True
