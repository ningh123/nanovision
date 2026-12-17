"""Unit tests for MetricsStore: buffering, 1m math, rate limit, series, tail, purge."""

from __future__ import annotations

import logging

import pytest

from nanovision.db import Database
from nanovision.metrics.store import MetricsStore

# Fixed base timestamp: an even minute boundary keeps bucket math transparent.
BASE = 1_800_000_000.0  # divisible by 60
NEXT_MIN = BASE + 60.0


@pytest.fixture()
def db(tmp_path):
    return Database(tmp_path / "metrics.db")


@pytest.fixture()
def store(db):
    # High rate limit by default; rate-limit tests build their own store.
    return MetricsStore(db, max_rate=10_000)


def _raw_rows(db):
    return [dict(r) for r in db.query("SELECT * FROM metrics ORDER BY id")]


def _agg_rows(db):
    return {(r["key"], r["bucket"]): dict(r) for r in db.query("SELECT * FROM metrics_1m")}


# --------------------------------------------------------------------------
# Buffering + flush
# --------------------------------------------------------------------------


def test_record_buffers_until_flush(store, db):
    store.record("cam1", "r1", "zone.count", 3.0, BASE)
    assert _raw_rows(db) == []  # buffered, not yet written
    written = store.flush()
    assert written == 1
    rows = _raw_rows(db)
    assert len(rows) == 1
    assert rows[0]["camera_id"] == "cam1"
    assert rows[0]["rule_id"] == "r1"
    assert rows[0]["key"] == "zone.count"
    assert rows[0]["value"] == 3.0
    assert rows[0]["ts"] == pytest.approx(BASE)


def test_flush_empty_is_noop(store):
    assert store.flush() == 0


def test_inline_flush_at_512_samples(db):
    store = MetricsStore(db, max_rate=10_000)
    for i in range(512):
        store.record("cam1", "r1", "k", float(i), BASE + i)
    # 512th sample triggers the inline flush automatically.
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 512
    store.record("cam1", "r1", "k", 999.0, BASE + 512)
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 512
    store.flush()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 513


# --------------------------------------------------------------------------
# 1m aggregate math: gauges vs accumulates (exact values)
# --------------------------------------------------------------------------


def test_gauge_1m_math_exact(store, db):
    for i, v in enumerate([3.0, 5.0, 7.0]):
        store.record("cam1", "r1", "zone.count", v, BASE + i)
    store.flush()
    agg = _agg_rows(db)[("zone.count", int(BASE))]
    assert agg["vmin"] == 3.0
    assert agg["vmax"] == 7.0
    assert agg["vavg"] == pytest.approx(5.0)
    assert agg["vlast"] == 7.0
    assert agg["n"] == 3
    # Raw table keeps every sample.
    assert len(_raw_rows(db)) == 3


def test_accumulate_1m_math_exact(store, db):
    displays = []
    for i, delta in enumerate([1.0, 2.0, 3.0]):
        displays.append(store.record("cam1", "r1", "counting.count_in", delta, BASE + 10 + i, True))
    # record() returns the running total after each delta.
    assert displays == [1.0, 3.0, 6.0]
    store.flush()
    agg = _agg_rows(db)[("counting.count_in", int(BASE))]
    assert agg["vavg"] == pytest.approx(6.0)  # delta sum = per-minute increment
    assert agg["vmin"] == 1.0  # smallest running total observed
    assert agg["vmax"] == 6.0  # largest running total observed
    assert agg["vlast"] == 6.0  # final cumulative total
    assert agg["n"] == 3
    # Raw rows store the DELTA as given.
    assert sorted(r["value"] for r in _raw_rows(db)) == [1.0, 2.0, 3.0]


def test_accumulate_running_total_across_buckets(store, db):
    store.record("cam1", "r1", "counting.count_in", 4.0, BASE, True)
    store.flush()
    store.record("cam1", "r1", "counting.count_in", 2.0, NEXT_MIN, True)
    store.flush()
    rows = _agg_rows(db)
    assert rows[("counting.count_in", int(BASE))]["vlast"] == 4.0
    assert rows[("counting.count_in", int(NEXT_MIN))]["vlast"] == 6.0
    assert rows[("counting.count_in", int(NEXT_MIN))]["vavg"] == pytest.approx(2.0)


def test_accumulate_seeds_running_total_from_db(db):
    store = MetricsStore(db, max_rate=10_000)
    store.record("cam1", "r1", "counting.count_in", 10.0, BASE, True)
    store.flush()
    # New process/store instance: running total resumes from metrics_1m.vlast.
    store2 = MetricsStore(db, max_rate=10_000)
    display = store2.record("cam1", "r1", "counting.count_in", 5.0, NEXT_MIN, True)
    assert display == 15.0
    store2.flush()
    agg = _agg_rows(db)[("counting.count_in", int(NEXT_MIN))]
    assert agg["vlast"] == 15.0


def test_cross_flush_gauge_weighted_average(store, db):
    for v in [3.0, 5.0, 7.0]:
        store.record("cam1", "r1", "zone.count", v, BASE)
    store.flush()
    store.record("cam1", "r1", "zone.count", 9.0, BASE + 1)
    store.flush()
    agg = _agg_rows(db)[("zone.count", int(BASE))]
    assert agg["vmin"] == 3.0
    assert agg["vmax"] == 9.0
    assert agg["vavg"] == pytest.approx((3.0 + 5.0 + 7.0 + 9.0) / 4.0)
    assert agg["vlast"] == 9.0
    assert agg["n"] == 4


def test_cross_flush_accumulate_sums_deltas(store, db):
    store.record("cam1", "r1", "counting.count_out", 2.0, BASE, True)
    store.flush()
    store.record("cam1", "r1", "counting.count_out", 3.0, BASE + 1, True)
    store.flush()
    agg = _agg_rows(db)[("counting.count_out", int(BASE))]
    assert agg["vavg"] == pytest.approx(5.0)  # delta sums merge
    assert agg["vlast"] == 5.0
    assert agg["n"] == 2


def test_mixed_mode_degrades_to_gauge(store, db):
    # Same key emitted as gauge AND accumulate inside one flush: gauge math.
    store.record("cam1", "r1", "k", 2.0, BASE, False)
    store.record("cam1", "r1", "k", 4.0, BASE + 1, True)
    store.flush()
    agg = _agg_rows(db)[("k", int(BASE))]
    assert agg["n"] == 1  # only the gauge sample counts
    assert agg["vavg"] == pytest.approx(2.0)
    assert agg["vlast"] == 4.0  # running total of the accumulate sample


# --------------------------------------------------------------------------
# Rate limiting
# --------------------------------------------------------------------------


def test_rate_limit_drops_beyond_max(db):
    store = MetricsStore(db, max_rate=2)
    accepted = [
        store.record("cam1", "r1", "k", float(i), BASE + i * 0.1) is not None for i in range(5)
    ]
    assert accepted == [True, True, False, False, False]
    assert store.drops_total() == 3
    store.flush()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 2


def test_rate_limit_is_per_camera_and_key(db):
    store = MetricsStore(db, max_rate=1)
    assert store.record("cam1", "r1", "k", 1.0, BASE) is not None
    assert store.record("cam1", "r1", "k", 2.0, BASE + 0.1) is None  # same cam+key
    assert store.record("cam1", "r1", "other", 3.0, BASE + 0.1) is not None  # other key
    assert store.record("cam2", "r1", "k", 4.0, BASE + 0.1) is not None  # other camera
    assert store.drops_total() == 1


def test_rate_limit_window_slides(db):
    store = MetricsStore(db, max_rate=1)
    assert store.record("cam1", "r1", "k", 1.0, BASE) is not None
    assert store.record("cam1", "r1", "k", 2.0, BASE + 0.5) is None
    assert store.record("cam1", "r1", "k", 3.0, BASE + 1.1) is not None  # window slid


# --------------------------------------------------------------------------
# series()
# --------------------------------------------------------------------------


def test_series_raw_stride_downsampling(store, db):
    for i in range(10):
        store.record("cam1", "r1", "k", float(i), BASE + i)
    store.flush()
    result = store.series("cam1", "k", agg="raw", max_points=3)
    # 10 rows / 3 points -> stride 4, last value of each bucket kept.
    assert [p["v"] for p in result["points"]] == [3.0, 7.0, 9.0]
    assert [p["ts"] for p in result["points"]] == [BASE + 3, BASE + 7, BASE + 9]
    # Extra fields never appear on raw points.
    assert set(result["points"][0]) == {"ts", "v"}


def test_series_raw_window_filter(store, db):
    for i in range(10):
        store.record("cam1", "r1", "k", float(i), BASE + i)
    store.flush()
    result = store.series("cam1", "k", since=BASE + 3, until=BASE + 6, agg="raw")
    assert [p["v"] for p in result["points"]] == [3.0, 4.0, 5.0, 6.0]


def test_series_1m_with_fields(store, db):
    for v in [3.0, 5.0, 7.0]:
        store.record("cam1", "r1", "zone.count", v, BASE)
    store.flush()
    with_fields = store.series("cam1", "zone.count", agg="1m", fields=["vmin", "vmax", "vlast"])
    point = with_fields["points"][0]
    assert point["ts"] == BASE
    assert point["v"] == pytest.approx(5.0)
    assert point["vmin"] == 3.0 and point["vmax"] == 7.0 and point["vlast"] == 7.0
    bare = store.series("cam1", "zone.count", agg="1m")
    assert set(bare["points"][0]) == {"ts", "v"}


def test_series_unknown_key_is_empty(store):
    assert store.series("cam1", "nope", agg="raw")["points"] == []
    assert store.series("cam1", "nope", agg="1m")["points"] == []


def test_series_bad_agg_raises(store):
    with pytest.raises(ValueError):
        store.series("cam1", "k", agg="hourly")


# --------------------------------------------------------------------------
# latest() + tail rehydration + bounds
# --------------------------------------------------------------------------


def test_latest_from_memory_tail(store):
    store.record("cam1", "r1", "a", 1.0, BASE)
    store.record("cam1", "r2", "b", 2.0, BASE + 1)
    store.record("cam2", "r1", "a", 3.0, BASE + 2)
    latest = store.latest()
    assert latest["cam1"]["a"] == {"v": 1.0, "ts": BASE, "rule_id": "r1"}
    assert latest["cam1"]["b"]["v"] == 2.0
    assert latest["cam2"]["a"]["v"] == 3.0


def test_latest_rehydrated_on_startup(db):
    store = MetricsStore(db, max_rate=10_000)
    store.record("cam1", "r1", "zone.count", 4.0, BASE)
    store.record("cam1", "r1", "zone.count", 6.0, BASE + 1)
    store.flush()
    fresh = MetricsStore(db, max_rate=10_000)
    latest = fresh.latest()
    # Most recent raw row per key wins.
    assert latest["cam1"]["zone.count"] == {"v": 6.0, "ts": BASE + 1, "rule_id": "r1"}


def test_rehydration_capped_at_512_keys(db):
    store = MetricsStore(db, max_rate=10_000)
    for i in range(520):
        store.record(f"cam{i // 10}", "r1", f"k.{i}", float(i), BASE + i)
    store.flush()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 520
    fresh = MetricsStore(db, max_rate=10_000)
    total = sum(len(series) for series in fresh.latest().values())
    assert total == 512  # LIMIT-bounded rehydration query


def test_tail_ring_keeps_last_600(db):
    store = MetricsStore(db, max_rate=10_000)
    for i in range(610):
        store.record("cam1", "r1", "k", float(i), BASE + i)
    tail = store._tails[("cam1", "k")]
    assert len(tail.samples) == 600
    assert tail.last()[0] == BASE + 609  # newest ts retained
    assert tail.samples[0][0] == BASE + 10  # oldest ten evicted


def test_tail_lru_evicts_oldest_touched_and_warns_once(db, caplog):
    store = MetricsStore(db, max_rate=10_000, max_keys=3)
    with caplog.at_level(logging.WARNING, logger="nanovision.metrics.store"):
        store.record("cam1", "r1", "a", 1.0, BASE)
        store.record("cam1", "r1", "b", 1.0, BASE)
        store.record("cam1", "r1", "c", 1.0, BASE)
        store.record("cam1", "r1", "b", 2.0, BASE)  # touch b: a is now LRU
        store.record("cam1", "r1", "d", 1.0, BASE)  # evicts a
        keys = {key for _cam, key in store._tails}
        assert keys == {"b", "c", "d"}
        warnings = [r for r in caplog.records if "bounded" in r.getMessage()]
        assert len(warnings) == 1  # logged once
        store.record("cam1", "r1", "e", 1.0, BASE)  # evicts c; no new warning
        assert len([r for r in caplog.records if "bounded" in r.getMessage()]) == 1


def test_keys_union_db_and_tail_with_camera_filter(store, db):
    store.record("cam1", "r1", "buffered", 1.0, BASE)  # tail only
    store.record("cam1", "r1", "flushed", 2.0, BASE)
    store.record("cam2", "r1", "other", 3.0, BASE)
    store.flush()
    store.record("cam1", "r1", "buffered2", 4.0, BASE)  # tail only
    assert store.keys("cam1") == ["buffered", "buffered2", "flushed"]  # sorted
    assert store.keys() == ["buffered", "buffered2", "flushed", "other"]
    assert store.keys("cam2") == ["other"]


# --------------------------------------------------------------------------
# purge + close
# --------------------------------------------------------------------------


def test_purge_removes_raw_and_1m(store, db):
    store.record("cam1", "r1", "old", 1.0, BASE)
    # Two "new" samples inside the SAME later minute bucket.
    store.record("cam1", "r1", "new", 2.0, BASE + 7200)
    store.record("cam1", "r1", "new", 3.0, BASE + 7259)
    store.flush()
    cutoff = BASE + 3600
    removed = store.purge(cutoff)
    assert removed == 1 + 1  # one old raw row + one old 1m bucket
    assert [r["key"] for r in _raw_rows(db)] == ["new", "new"]
    assert set(_agg_rows(db)) == {("new", int(BASE + 7200))}
    assert store.purge(cutoff) == 0


def test_close_flushes_and_rejects(store, db):
    store.record("cam1", "r1", "k", 1.0, BASE)
    store.close()
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 1
    assert store.record("cam1", "r1", "k", 2.0, BASE + 1) is None  # closed


def test_stats_counters(store, db):
    store.record("cam1", "r1", "k", 1.0, BASE)
    store.flush()
    stats = store.stats()
    assert stats["recorded_total"] == 1
    assert stats["drops_total"] == 0
    assert stats["buffered"] == 0
    assert stats["tail_keys"] == 1
    assert stats["flush_batches"] == 1
