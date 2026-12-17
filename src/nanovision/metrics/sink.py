"""Metric sink: the engine-facing entry point of the metrics subsystem.

The engine calls the sink as a *plain callable* — exactly::

    metric_sink(camera_id, rule_id, key, value, ts, accumulate)

:class:`MetricSink` implements ``__call__`` with that signature (plus a
``record`` alias and :meth:`emit`), so wiring is::

    sink = MetricSink(store, bus=bus)   # starts the "nv-metrics" thread
    engine = RuleEngine(..., metric_sink=sink)

Behavior:

- ``emit`` is **non-blocking and never raises**: samples go onto a bounded
  ``queue.Queue(4096)``; when full, the oldest sample is dropped first.
- The daemon flusher thread (name ``nv-metrics``) drains the queue into
  ``MetricsStore.record`` (which applies rate limiting + buffering), flushes
  the store every ``flush_seconds`` (2.0), and publishes WS ``metrics``
  messages at most once per ``publish_interval`` (1.0 s) per camera that has
  pending series. Metrics retention is owned by the storage retention worker
  (see ``server/storage_ops.py``), not by this sink.
- WS payload (coalescable, keyed per camera on the bus)::

      {"v": 1, "type": "metrics", "ts": <RFC3339>, "camera_id": <id>,
       "series": {"<key>": {"v": <display value>, "ts": <unix float>}}}

  For accumulate keys ``v`` is the running total (``record``'s display
  value); for gauges it is the sample value. With ``bus=None`` publishing
  is skipped.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from ..clock import iso
from .store import MetricsStore

log = logging.getLogger(__name__)

#: Bounded queue size; overflow drops the OLDEST sample (never blocks).
QUEUE_MAXSIZE = 4096

#: Queue drain budget per loop iteration (safety bound).
_MAX_DRAIN_PER_TICK = 2048


class MetricSink:
    """Bounded-queue metric emitter with a background flusher thread.

    Constructed by the pipeline; the engine receives it as ``metric_sink``
    and calls it per metric sample. Also usable directly in tests and tools.
    """

    def __init__(
        self,
        store: MetricsStore,
        bus: Any | None = None,
        publish_interval: float = 1.0,
        *,
        settings: Any | None = None,
        flush_seconds: float = 2.0,
        poll_seconds: float = 0.2,
        queue_maxsize: int = QUEUE_MAXSIZE,
        retention_hours: float | None = None,
        purge_first_delay: float = 90.0,
        purge_interval: float = 3600.0,
        start: bool = True,
        clock: Any = None,
    ) -> None:
        # ``settings``/``retention_hours``/``purge_*`` are accepted for caller
        # compatibility only: metrics retention is owned by the storage
        # retention worker (server/storage_ops.py), not by this sink.
        _ = (settings, retention_hours, purge_first_delay, purge_interval)
        self._store = store
        self._bus = bus
        self._publish_interval = max(0.05, float(publish_interval))
        self._flush_seconds = max(0.05, float(flush_seconds))
        self._poll_seconds = max(0.02, float(poll_seconds))
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_maxsize)))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._clock = clock or time.monotonic
        self._dropped_queue = 0
        # Cameras with samples drained since the last WS publication.
        self._pending_cameras: set[str] = set()
        self._arm_clocks()
        if start:
            self.start()

    # ------------------------------------------------------- engine surface

    def emit(
        self,
        camera_id: str,
        rule_id: str | None,
        key: str,
        value: float,
        ts: float,
        accumulate: bool = False,
    ) -> None:
        """Queue one sample. Non-blocking; drops the oldest sample when full.

        Never raises — swallows ``queue.Full`` and any downstream error so an
        engine tick can never fail because of metrics.
        """
        try:
            try:
                self._queue.put_nowait(
                    (camera_id, rule_id, key, float(value), float(ts), bool(accumulate))
                )
                return
            except queue.Full:
                pass
            # Drop-oldest: make room, then retry once.
            try:
                self._queue.get_nowait()
                self._dropped_queue += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(
                    (camera_id, rule_id, key, float(value), float(ts), bool(accumulate))
                )
            except queue.Full:
                self._dropped_queue += 1
        except Exception:  # pragma: no cover - metrics must never break the engine
            log.exception("metrics sink: emit failed; sample dropped")

    def record(
        self,
        camera_id: str,
        rule_id: str | None,
        key: str,
        value: float,
        ts: float,
        accumulate: bool = False,
    ) -> None:
        """Alias of :meth:`emit` (call-site compatibility with store naming)."""
        self.emit(camera_id, rule_id, key, value, ts, accumulate)

    def __call__(
        self,
        camera_id: str,
        rule_id: str | None,
        key: str,
        value: float,
        ts: float,
        accumulate: bool = False,
    ) -> None:
        """Engine contract: ``metric_sink(camera_id, rule_id, key, value, ts, accumulate)``."""
        self.emit(camera_id, rule_id, key, value, ts, accumulate)

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start the flusher thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nv-metrics", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the flusher thread, drain the queue, flush pending samples."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        try:
            self._tick()  # queued but never-drained samples still land in the store
        except Exception:
            log.exception("metrics sink: queue drain on close failed")
        try:
            self._store.flush()
        except Exception:
            log.exception("metrics sink: final flush on close failed")

    # ------------------------------------------------------------ internals

    def _run(self) -> None:
        """Flusher loop: one :meth:`_cycle` per poll interval until stopped."""
        while not self._stop.is_set():
            self._cycle()
            self._stop.wait(self._poll_seconds)

    def _cycle(self) -> None:
        """One flusher iteration: drain, flush/publish on their cadences.

        Split from ``_run`` so tests can drive the cadences deterministically
        with a fake clock (``start=False`` + repeated ``_cycle()`` calls).
        """
        now = self._clock()
        try:
            self._tick()
        except Exception:
            log.exception("metrics sink: flusher tick failed")
        if now >= self._next_flush:
            self._next_flush = now + self._flush_seconds
            try:
                self._store.flush()
            except Exception:
                log.exception("metrics sink: periodic flush failed")
        if now >= self._next_publish:
            self._next_publish = now + self._publish_interval
            self._publish_pending()

    def _arm_clocks(self) -> None:
        """Schedule the first flush/publish deadlines from the clock."""
        now = self._clock()
        self._next_flush = now + self._flush_seconds
        self._next_publish = now + self._publish_interval

    def _tick(self) -> None:
        """Drain whatever is currently queued into the store (bounded)."""
        drained = 0
        while drained < _MAX_DRAIN_PER_TICK:
            try:
                camera_id, rule_id, key, value, ts, accumulate = self._queue.get_nowait()
            except queue.Empty:
                break
            drained += 1
            self._pending_cameras.add(camera_id)
            try:
                self._store.record(camera_id, rule_id, key, value, ts, accumulate)
            except Exception:
                log.exception("metrics sink: store.record failed for key %r", key)

    def _publish_pending(self) -> None:
        """Publish one WS ``metrics`` message per camera with recent samples.

        Only cameras that received samples since the last publication are
        included. Series values come from the store's in-memory tail: ``v``
        is the display value (running total for accumulate keys, raw value
        for gauges) and ``ts`` the sample time.
        """
        bus = self._bus
        if bus is None:
            return
        if not self._pending_cameras:
            return
        publish = getattr(bus, "publish_threadsafe", None)
        if not callable(publish):
            return
        try:
            latest = self._store.latest()
        except Exception:
            log.exception("metrics sink: latest() failed; skipping publication")
            return
        pending, self._pending_cameras = self._pending_cameras, set()
        for camera_id in pending:
            series = latest.get(camera_id) or {}
            if not series:
                continue
            payload = {
                "v": 1,
                "type": "metrics",
                "ts": iso(),
                "camera_id": camera_id,
                "series": {
                    key: {"v": entry["v"], "ts": entry["ts"]} for key, entry in series.items()
                },
            }
            try:
                publish(payload)
            except Exception:
                log.exception("metrics sink: WS publication failed for %s", camera_id)

    # ------------------------------------------------------- observability

    def stats(self) -> dict:
        """Queue depth + drop counters (tests / diagnostics)."""
        return {
            "queue_size": self._queue.qsize(),
            "queue_dropped": self._dropped_queue,
            "thread_alive": bool(self._thread and self._thread.is_alive()),
        }
