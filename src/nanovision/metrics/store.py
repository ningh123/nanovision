"""Metrics store: buffered samples, per-minute rollups, series queries.

Design:

- ``record(camera_id, rule_id, key, value, ts, accumulate=False)`` is
  thread-safe and buffered: samples land in an in-memory list and are written
  to SQLite by :meth:`flush`. ``flush()`` is called inline once the buffer
  reaches ``flush_max_samples`` (512) and periodically (every 2.0 s) by the
  :class:`~nanovision.metrics.sink.MetricSink` flusher thread.

- **accumulate semantics (decision, documented):** ``accumulate=True`` marks
  the sample as a *delta* of a monotonically aggregated counter (e.g.
  ``counting.count_in``). The raw table stores the delta as given. The 1m
  rollup for accumulate keys is computed from a per-(camera, key) *running
  total*: within a flush the running total advances by each delta, and the
  bucket stores ``vavg = sum(deltas)`` (the per-minute increment),
  ``vmin/vmax`` = smallest/largest running total observed in the bucket,
  ``vlast`` = running total after the last delta. Across buckets ``vlast``
  is the all-time cumulative total. The running total is seeded lazily from
  the newest ``metrics_1m.vlast`` row for that key, so counters survive
  process restarts. Gauge keys (``accumulate=False``) aggregate with plain
  ``min/max/avg/last``.

- Rate limiting: at most ``max_rate`` samples per rolling 1.0 s window per
  ``(camera_id, key)``; samples beyond the limit are dropped and counted
  (``drops_total()``).

- In-memory tail: the last ``tail_size`` (600) samples per (camera, key) in
  a ring, bounded to ``max_keys`` (512) keys with LRU eviction (oldest
  touch evicted first; logged once). :meth:`latest` reads from this tail;
  it is rehydrated at startup from the most recent raw row per key
  (LIMIT-bounded query).
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict, deque

from ..config import load_settings
from ..db import Database

log = logging.getLogger(__name__)

#: Rolling rate-limit window in seconds.
_RATE_WINDOW = 1.0

#: Upper bound on raw rows fetched by ``series(agg="raw")`` before
#: downsampling (protects memory on unbounded ranges).
_SERIES_RAW_CAP = 50000

#: Cap for the startup rehydration query (one row per distinct key).
_REHYDRATE_MAX_KEYS = 512


def _bucket(ts: float) -> int:
    """Minute bucket for a unix timestamp: ``floor(ts / 60) * 60``."""
    return int(math.floor(ts / 60.0) * 60)


class _Tail:
    """Ring of recent samples for one (camera, key)."""

    __slots__ = ("samples",)

    def __init__(self, size: int) -> None:
        self.samples: deque[tuple[float, float, str | None]] = deque(maxlen=size)

    def add(self, ts: float, value: float, rule_id: str | None) -> None:
        self.samples.append((ts, value, rule_id))

    def last(self) -> tuple[float, float, str | None] | None:
        return self.samples[-1] if self.samples else None


class MetricsStore:
    """Thread-safe buffered metric store over the ``metrics``/``metrics_1m`` tables."""

    def __init__(
        self,
        db: Database,
        *,
        max_rate: int | None = None,
        flush_max_samples: int = 512,
        tail_size: int = 600,
        max_keys: int = 512,
    ) -> None:
        self._db = db
        settings = load_settings()
        self._max_rate = max(
            1, int(max_rate if max_rate is not None else settings.metrics_max_rate)
        )
        self._flush_max_samples = max(1, int(flush_max_samples))
        self._tail_size = max(1, int(tail_size))
        self._max_keys = max(1, int(max_keys))
        self._lock = threading.Lock()
        # Buffered sample: (camera_id, rule_id, key, value, ts, accumulate, display)
        # where ``display`` is the precomputed post-sample running total for
        # accumulate keys (advanced exactly once, in ``record``).
        self._buffer: list[tuple[str, str | None, str, float, float, bool, float]] = []
        self._flush_lock = threading.Lock()
        # Per (camera, key): rolling window of accepted sample timestamps.
        self._rate_window: dict[tuple[str, str], deque[float]] = {}
        # Per (camera, key): running total for accumulate keys (lazy-seeded).
        self._acc_totals: dict[tuple[str, str], float] = {}
        self._acc_seeded: set[tuple[str, str]] = set()
        # LRU of tails; touch on record and on latest() reads.
        self._tails: OrderedDict[tuple[str, str], _Tail] = OrderedDict()
        self._lru_warned = False
        self._drops = 0
        self._recorded = 0
        self._flushed_batches = 0
        self._closed = False
        # Rehydrate the in-memory tail from the most recent raw row per key
        # (LIMIT-bounded) so /metrics/latest works right after a restart.
        try:
            self.rehydrate()
        except Exception:
            log.exception("metrics: tail rehydration failed; starting with an empty tail")

    # --------------------------------------------------------------- record

    def record(
        self,
        camera_id: str,
        rule_id: str | None,
        key: str,
        value: float,
        ts: float,
        accumulate: bool = False,
    ) -> float | None:
        """Buffer one sample; returns the display value, or ``None`` when dropped.

        The display value equals ``value`` for gauges and the post-update
        running total for accumulate keys — this is what the WS ``metrics``
        publication shows. Returns ``None`` when the sample was rate-limit
        dropped or the store is closed. Called from engine threads; the
        inline flush at ``flush_max_samples`` is the only synchronous write.
        """
        with self._lock:
            if self._closed:
                return None
            now = float(ts)
            ck = (camera_id, key)
            window = self._rate_window.get(ck)
            if window is None:
                window = deque()
                self._rate_window[ck] = window
            while window and now - window[0] >= _RATE_WINDOW:
                window.popleft()
            if len(window) >= self._max_rate:
                self._drops += 1
                return None
            window.append(now)

            value = float(value)
            display = value
            if accumulate:
                display = self._advance_running_total(camera_id, key, value)

            self._buffer.append((camera_id, rule_id, key, value, now, bool(accumulate), display))
            self._recorded += 1
            # The tail keeps the DISPLAY value (running total for accumulate
            # keys) so /metrics/latest and WS chips show cumulative counters.
            self._touch_tail(camera_id, key).add(now, display, rule_id)
            should_flush = len(self._buffer) >= self._flush_max_samples
        if should_flush:
            try:
                self.flush()
            except Exception:
                log.exception("metrics: inline flush failed; samples stay buffered")
                return None
        return display

    def _advance_running_total(self, camera_id: str, key: str, delta: float) -> float:
        """Advance (and lazily seed) the accumulate running total. Lock held."""
        ck = (camera_id, key)
        if ck not in self._acc_seeded:
            self._acc_seeded.add(ck)
            row = self._db.query_one(
                "SELECT vlast FROM metrics_1m WHERE camera_id = ? AND key = ? "
                "ORDER BY bucket DESC LIMIT 1",
                (camera_id, key),
            )
            self._acc_totals[ck] = float(row["vlast"]) if row is not None else 0.0
        total = self._acc_totals[ck] + delta
        self._acc_totals[ck] = total
        return total

    def _touch_tail(self, camera_id: str, key: str) -> _Tail:
        """Return the tail ring for a key, evicting LRU beyond ``max_keys``. Lock held."""
        ck = (camera_id, key)
        tail = self._tails.get(ck)
        if tail is None:
            tail = _Tail(self._tail_size)
            self._tails[ck] = tail
            while len(self._tails) > self._max_keys:
                evicted, _ = self._tails.popitem(last=False)  # oldest-touched
                if not self._lru_warned:
                    self._lru_warned = True
                    log.warning(
                        "metrics: in-memory tail bounded to %d keys; evicted %r/%r "
                        "(oldest-touched LRU, warned once)",
                        self._max_keys,
                        evicted[0],
                        evicted[1],
                    )
        else:
            self._tails.move_to_end(ck)
        return tail

    # ---------------------------------------------------------------- flush

    def flush(self) -> int:
        """Write all buffered samples to ``metrics`` + upsert ``metrics_1m``.

        Returns the number of raw rows written (0 when nothing was buffered).
        Safe to call concurrently: batches are swapped under the store lock
        and writers serialize on a dedicated flush lock so the per-minute
        upserts land in a deterministic order.
        """
        with self._lock:
            if self._closed or not self._buffer:
                return 0
            batch = self._buffer
            self._buffer = []
            self._flushed_batches += 1
        aggregates = self._aggregate(batch)
        try:
            with self._flush_lock:
                self._write(batch, aggregates)
        except Exception:
            # Put the batch back so the samples are retried on the next flush
            # instead of silently lost (log message in record() says so).
            with self._lock:
                if not self._closed:
                    self._buffer[:0] = batch
            raise
        return len(batch)

    def _aggregate(
        self, batch: list[tuple[str, str | None, str, float, float, bool, float]]
    ) -> dict[tuple[str, str, int], dict]:
        """Build partial per-(camera, key, bucket) aggregates for one batch.

        Gauge keys: ``n/sum/min/max/last`` over raw values. Accumulate keys:
        ``vavg`` = delta sum, ``vmin/vmax`` = min/max running total observed
        (totals were advanced exactly once per sample in ``record``),
        ``vlast`` = final running total. A key whose samples mix both modes
        degrades to gauge math for that batch (documented in the module doc).
        """
        # (cam, key, bucket) -> partial aggregate
        partials: dict[tuple[str, str, int], dict] = {}
        # Sort per (cam, key) so running totals and "last" are ts-ordered.
        ordered = sorted(batch, key=lambda s: (s[0], s[2], s[4]))
        for camera_id, _rule_id, key, value, ts, accumulate, display in ordered:
            agg = partials.setdefault(
                (camera_id, key, _bucket(ts)),
                {
                    "n": 0,
                    "sum": 0.0,
                    "vmin": None,
                    "vmax": None,
                    "vlast": None,
                    "acc_n": 0,
                    "acc_sum": 0.0,
                    "acc_min": None,
                    "acc_max": None,
                },
            )
            if accumulate:
                total = display
                agg["acc_n"] += 1
                agg["acc_sum"] += value
                agg["acc_min"] = total if agg["acc_min"] is None else min(agg["acc_min"], total)
                agg["acc_max"] = total if agg["acc_max"] is None else max(agg["acc_max"], total)
                agg["vlast"] = total
            else:
                agg["n"] += 1
                agg["sum"] += value
                agg["vmin"] = value if agg["vmin"] is None else min(agg["vmin"], value)
                agg["vmax"] = value if agg["vmax"] is None else max(agg["vmax"], value)
                agg["vlast"] = value
        out: dict[tuple[str, str, int], dict] = {}
        for gk, agg in partials.items():
            if agg["acc_n"] and not agg["n"]:
                # Pure accumulate group.
                out[gk] = {
                    "accumulate": True,
                    "n": agg["acc_n"],
                    "vavg": agg["acc_sum"],  # per-bucket delta sum
                    "vmin": agg["acc_min"],
                    "vmax": agg["acc_max"],
                    "vlast": agg["vlast"],
                }
            else:
                # Gauge group (mixed groups degrade to gauge math).
                n = agg["n"] or 1
                out[gk] = {
                    "accumulate": False,
                    "n": agg["n"],
                    "vavg": agg["sum"] / n if agg["n"] else agg["vlast"],
                    "vmin": agg["vmin"],
                    "vmax": agg["vmax"],
                    "vlast": agg["vlast"],
                }
        return out

    def _write(
        self,
        batch: list[tuple[str, str | None, str, float, float, bool, float]],
        aggregates: dict[tuple[str, str, int], dict],
    ) -> None:
        """Persist one flush batch: bulk raw insert + per-bucket upserts."""
        if batch:
            rows: list[object] = []
            placeholders = []
            for camera_id, rule_id, key, value, ts, _acc, _display in batch:
                placeholders.append("(?,?,?,?,?)")
                rows.extend((camera_id, rule_id, key, value, ts))
            self._db.execute(
                f"INSERT INTO metrics (camera_id, rule_id, key, value, ts) VALUES "
                f"{', '.join(placeholders)}",
                rows,
            )
        for (camera_id, key, bucket), agg in aggregates.items():
            if agg["accumulate"]:
                self._db.execute(
                    """
                    INSERT INTO metrics_1m (camera_id, key, bucket, vmin, vmax, vavg, vlast, n)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(camera_id, key, bucket) DO UPDATE SET
                      vmin = min(metrics_1m.vmin, excluded.vmin),
                      vmax = max(metrics_1m.vmax, excluded.vmax),
                      vavg = metrics_1m.vavg + excluded.vavg,
                      vlast = excluded.vlast,
                      n = metrics_1m.n + excluded.n
                    """,
                    (
                        camera_id,
                        key,
                        bucket,
                        agg["vmin"],
                        agg["vmax"],
                        agg["vavg"],
                        agg["vlast"],
                        agg["n"],
                    ),
                )
            else:
                self._db.execute(
                    """
                    INSERT INTO metrics_1m (camera_id, key, bucket, vmin, vmax, vavg, vlast, n)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(camera_id, key, bucket) DO UPDATE SET
                      vmin = min(metrics_1m.vmin, excluded.vmin),
                      vmax = max(metrics_1m.vmax, excluded.vmax),
                      vavg = (metrics_1m.vavg * metrics_1m.n + excluded.vavg * excluded.n)
                             / (metrics_1m.n + excluded.n),
                      vlast = excluded.vlast,
                      n = metrics_1m.n + excluded.n
                    """,
                    (
                        camera_id,
                        key,
                        bucket,
                        agg["vmin"],
                        agg["vmax"],
                        agg["vavg"],
                        agg["vlast"],
                        agg["n"],
                    ),
                )

    # --------------------------------------------------------------- queries

    def series(
        self,
        camera_id: str,
        key: str,
        since: float | None = None,
        until: float | None = None,
        agg: str = "raw",
        max_points: int = 300,
        fields: list[str] | None = None,
    ) -> dict:
        """Downsampled series for one (camera, key).

        ``agg="raw"``: stride downsampling over raw rows — uniform index
        buckets, last value in each bucket kept. ``agg="1m"``: one point per
        minute bucket, ``v`` = ``vavg`` plus the extra ``fields`` (subset of
        ``vmin``/``vmax``/``vlast``) when requested. Points are
        ``{"ts": unix_float, "v": value, ...}``.
        """
        since = float(since) if since is not None else 0.0
        until = float(until) if until is not None else math.inf
        until_bound = until if math.isfinite(until) else 2.0**62
        max_points = max(1, int(max_points))
        extra = [f for f in ("vmin", "vmax", "vlast") if fields and f in fields]
        points: list[dict] = []
        if agg == "raw":
            rows = self._db.query(
                "SELECT ts, value FROM metrics WHERE camera_id = ? AND key = ? "
                "AND ts >= ? AND ts <= ? ORDER BY ts ASC LIMIT ?",
                (camera_id, key, since, until_bound, _SERIES_RAW_CAP),
            )
            values = [(float(r["ts"]), float(r["value"])) for r in rows]
            if values:
                stride = math.ceil(len(values) / max_points)
                for i in range(0, len(values), stride):
                    ts, value = values[min(i + stride - 1, len(values) - 1)]
                    points.append({"ts": ts, "v": value})
        elif agg == "1m":
            rows = self._db.query(
                "SELECT bucket, vmin, vmax, vavg, vlast FROM metrics_1m "
                "WHERE camera_id = ? AND key = ? AND bucket >= ? AND bucket <= ? "
                "ORDER BY bucket ASC",
                (camera_id, key, int(since), int(until_bound)),
            )
            for r in rows:
                point: dict = {"ts": float(r["bucket"]), "v": float(r["vavg"])}
                for f in extra:
                    point[f] = float(r[f])
                points.append(point)
        else:
            raise ValueError(f"unknown agg {agg!r} (expected 'raw' or '1m')")
        return {"points": points}

    def latest(self) -> dict[str, dict[str, dict]]:
        """Latest in-memory sample per (camera, key): ``{cam: {key: {v, ts, rule_id}}}``."""
        with self._lock:
            out: dict[str, dict[str, dict]] = {}
            for ck in list(self._tails.keys()):
                tail = self._tails[ck]
                last = tail.last()
                if last is None:
                    continue
                ts, value, rule_id = last
                camera_id, key = ck
                out.setdefault(camera_id, {})[key] = {"v": value, "ts": ts, "rule_id": rule_id}
                self._tails.move_to_end(ck)
            return out

    def rehydrate(self) -> int:
        """Seed the tail from the most recent raw row per (camera, key).

        Called from ``__init__``; exposed for explicit re-runs. LIMIT-bounded
        to ``_REHYDRATE_MAX_KEYS`` keys. Returns the number of keys seeded.
        """
        rows = self._db.query(
            "SELECT camera_id, key, value, ts, rule_id FROM metrics "
            "WHERE id IN (SELECT MAX(id) FROM metrics GROUP BY camera_id, key) "
            "ORDER BY ts DESC LIMIT ?",
            (_REHYDRATE_MAX_KEYS,),
        )
        with self._lock:
            seeded = 0
            for r in rows:
                camera_id, key = r["camera_id"], r["key"]
                ck = (camera_id, key)
                if ck in self._tails:
                    continue  # live tail wins over historical rows
                self._touch_tail(camera_id, key).add(
                    float(r["ts"]), float(r["value"]), r["rule_id"]
                )
                seeded += 1
            return seeded

    def keys(self, camera_id: str | None = None) -> list[str]:
        """Sorted distinct metric keys (DB union in-memory tail), optionally per camera."""
        if camera_id:
            rows = self._db.query(
                "SELECT DISTINCT key FROM metrics WHERE camera_id = ?", (camera_id,)
            )
        else:
            rows = self._db.query("SELECT DISTINCT key FROM metrics")
        found = {str(r["key"]) for r in rows}
        with self._lock:
            for cam, key in self._tails:
                if camera_id is None or cam == camera_id:
                    found.add(key)
        return sorted(found)

    def purge(self, older_than_ts: float, camera_id: str | None = None) -> int:
        """Delete raw samples + 1m buckets older than the cutoff.

        Optionally scoped to one ``camera_id``. Returns the total number of
        rows removed across ``metrics`` and ``metrics_1m``.
        """
        older_than_ts = float(older_than_ts)
        raw_where = "ts < ?"
        raw_params: list = [older_than_ts]
        roll_where = "bucket < ?"
        roll_params: list = [int(older_than_ts)]
        if camera_id:
            raw_where += " AND camera_id = ?"
            raw_params.append(str(camera_id))
            roll_where += " AND camera_id = ?"
            roll_params.append(str(camera_id))
        raw = self._db.query(
            f"SELECT COUNT(*) AS n FROM metrics WHERE {raw_where}", raw_params
        )
        raw_count = int(raw[0]["n"]) if raw else 0
        if raw_count:
            self._db.execute(f"DELETE FROM metrics WHERE {raw_where}", raw_params)
        rolled = self._db.query(
            f"SELECT COUNT(*) AS n FROM metrics_1m WHERE {roll_where}", roll_params
        )
        rolled_count = int(rolled[0]["n"]) if rolled else 0
        if rolled_count:
            self._db.execute(f"DELETE FROM metrics_1m WHERE {roll_where}", roll_params)
        return raw_count + rolled_count

    def count_rows(self, camera_id: str | None = None) -> int:
        """Total rows across raw ``metrics`` + ``metrics_1m`` rollups."""
        if camera_id:
            params: tuple = (str(camera_id),)
            raw = self._db.query_one(
                "SELECT COUNT(*) AS n FROM metrics WHERE camera_id = ?", params
            )
            rolled = self._db.query_one(
                "SELECT COUNT(*) AS n FROM metrics_1m WHERE camera_id = ?", params
            )
        else:
            raw = self._db.query_one("SELECT COUNT(*) AS n FROM metrics")
            rolled = self._db.query_one("SELECT COUNT(*) AS n FROM metrics_1m")
        return int(raw["n"] if raw is not None else 0) + int(
            rolled["n"] if rolled is not None else 0
        )

    def count_older_than(self, older_than_ts: float, camera_id: str | None = None) -> int:
        """Rows that :meth:`purge` would delete for this cutoff (no mutation)."""
        older_than_ts = float(older_than_ts)
        raw_where = "ts < ?"
        raw_params: list = [older_than_ts]
        roll_where = "bucket < ?"
        roll_params: list = [int(older_than_ts)]
        if camera_id:
            raw_where += " AND camera_id = ?"
            raw_params.append(str(camera_id))
            roll_where += " AND camera_id = ?"
            roll_params.append(str(camera_id))
        raw = self._db.query_one(
            f"SELECT COUNT(*) AS n FROM metrics WHERE {raw_where}", raw_params
        )
        rolled = self._db.query_one(
            f"SELECT COUNT(*) AS n FROM metrics_1m WHERE {roll_where}", roll_params
        )
        return int(raw["n"] if raw is not None else 0) + int(
            rolled["n"] if rolled is not None else 0
        )

    def oldest_ts(self, camera_id: str | None = None) -> float | None:
        """Earliest timestamp across raw samples and 1m buckets, or None."""
        if camera_id:
            raw = self._db.query_one(
                "SELECT MIN(ts) AS ts FROM metrics WHERE camera_id = ?", (str(camera_id),)
            )
            rolled = self._db.query_one(
                "SELECT MIN(bucket) AS ts FROM metrics_1m WHERE camera_id = ?", (str(camera_id),)
            )
        else:
            raw = self._db.query_one("SELECT MIN(ts) AS ts FROM metrics")
            rolled = self._db.query_one("SELECT MIN(bucket) AS ts FROM metrics_1m")
        values = []
        if raw is not None and raw["ts"] is not None:
            values.append(float(raw["ts"]))
        if rolled is not None and rolled["ts"] is not None:
            values.append(float(rolled["ts"]))
        return min(values) if values else None

    def _forget_camera_memory(self, camera_id: str | None) -> None:
        """Drop in-memory tails/accumulator state for one camera (or all)."""
        with self._lock:
            if camera_id is None:
                self._tails.clear()
                self._acc_totals.clear()
                self._acc_seeded.clear()
                return
            prefix = (str(camera_id),)
            for ck in [ck for ck in self._tails if ck[0] == prefix[0]]:
                self._tails.pop(ck, None)
            for ck in [ck for ck in self._acc_totals if ck[0] == prefix[0]]:
                self._acc_totals.pop(ck, None)
            for ck in [ck for ck in self._acc_seeded if ck[0] == prefix[0]]:
                self._acc_seeded.discard(ck)

    def delete_all(self, camera_id: str | None = None) -> int:
        """Delete every metrics row (optionally for one camera).

        Returns the number of rows removed from ``metrics`` + ``metrics_1m``.
        """
        total = self.count_rows(camera_id)
        if camera_id:
            self._db.execute("DELETE FROM metrics WHERE camera_id = ?", (str(camera_id),))
            self._db.execute("DELETE FROM metrics_1m WHERE camera_id = ?", (str(camera_id),))
        else:
            self._db.execute("DELETE FROM metrics")
            self._db.execute("DELETE FROM metrics_1m")
        self._forget_camera_memory(camera_id)
        return total

    def delete_for_camera(self, camera_id: str) -> int:
        """Delete all metrics rows so a camera's data cascade also clears metrics."""
        return self.delete_all(camera_id)

    def delete_oldest_rows(self, limit: int, camera_id: str | None = None) -> int:
        """Delete up to ``limit`` oldest rows across raw + 1m tables.

        Ordering is by sample timestamp (``metrics.ts``) / bucket start
        (``metrics_1m.bucket``) across both tables. Returns the number of rows
        selected for deletion.
        """
        limit = max(0, int(limit))
        if limit == 0:
            return 0
        if camera_id:
            sql = (
                "SELECT 'raw' AS kind, id AS ref, ts AS t FROM metrics WHERE camera_id = ? "
                "UNION ALL "
                "SELECT '1m' AS kind, rowid AS ref, bucket AS t FROM metrics_1m "
                "WHERE camera_id = ? "
                "ORDER BY t ASC LIMIT ?"
            )
            params: list = [str(camera_id), str(camera_id), limit]
        else:
            sql = (
                "SELECT 'raw' AS kind, id AS ref, ts AS t FROM metrics "
                "UNION ALL "
                "SELECT '1m' AS kind, rowid AS ref, bucket AS t FROM metrics_1m "
                "ORDER BY t ASC LIMIT ?"
            )
            params = [limit]
        rows = self._db.query(sql, params)
        raw_ids = [row["ref"] for row in rows if row["kind"] == "raw"]
        rollup_ids = [row["ref"] for row in rows if row["kind"] == "1m"]
        if raw_ids:
            placeholders = ",".join("?" * len(raw_ids))
            self._db.execute(f"DELETE FROM metrics WHERE id IN ({placeholders})", raw_ids)
        if rollup_ids:
            placeholders = ",".join("?" * len(rollup_ids))
            self._db.execute(
                f"DELETE FROM metrics_1m WHERE rowid IN ({placeholders})", rollup_ids
            )
        return len(raw_ids) + len(rollup_ids)

    # ------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Flush buffered samples, mark the store closed, flush once more.

        The second flush catches samples recorded in the race window between
        the first flush and the closed flag being set.
        """
        try:
            self.flush()
        except Exception:
            log.exception("metrics: flush on close failed")
        with self._lock:
            self._closed = True
        try:
            self.flush()
        except Exception:
            log.exception("metrics: final flush on close failed")

    # ---------------------------------------------------------- observability

    def drops_total(self) -> int:
        """Samples dropped by the per-(camera, key) rate limiter so far."""
        with self._lock:
            return self._drops

    def stats(self) -> dict:
        """Small introspection dict (tests + a future /system view)."""
        with self._lock:
            return {
                "recorded_total": self._recorded,
                "drops_total": self._drops,
                "buffered": len(self._buffer),
                "tail_keys": len(self._tails),
                "max_rate": self._max_rate,
                "flush_batches": self._flushed_batches,
            }
