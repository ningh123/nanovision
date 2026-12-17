"""Metrics subsystem.

``MetricsStore`` buffers metric samples in memory and persists them to the
``metrics`` raw table plus per-minute rollups in ``metrics_1m``. ``MetricSink``
is the engine-facing entry point: a bounded drop-oldest queue drained by a
background flusher thread, so engine ticks never block on SQLite.

Wiring (pipeline/integration, 3 lines)::

    store = MetricsStore(db)
    sink = MetricSink(store, bus=bus)   # starts the "nv-metrics" flusher
    state.metric_store, state.metric_sink = store, sink

The engine forwards ``ctx.metric`` calls to ``sink(camera_id, rule_id, key,
value, ts, accumulate)`` — :class:`MetricSink` is a plain callable.
"""

from .sink import MetricSink
from .store import MetricsStore

__all__ = ["MetricSink", "MetricsStore"]
