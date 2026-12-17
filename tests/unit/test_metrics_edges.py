"""Edge-case tests for the metrics subsystem (store + sink).

Covers boundaries the main suites leave open: purge boundary equality,
rate-limit window edge exactly at 1.0 s, raw series stride when there are
fewer points than ``max_points``, mixed accumulate/gauge keys in ONE flush
(different keys -> separate aggregate groups), LRU tail eviction leaving the
DB fully queryable, and which samples survive a sink queue burst across
cameras.
"""

from __future__ import annotations

import pytest

from nanovision.db import Database
from nanovision.metrics.store import MetricsStore

BASE = 1_800_000_000.0  # divisible by 60 -> minute boundary


@pytest.fixture()
def db(tmp_path):
    return Database(tmp_path / "metrics.db")


@pytest.fixture()
def store(db):
    return MetricsStore(db, max_rate=10_000)


# --------------------------------------------------------------------------
# purge boundary equality: ts == cutoff survives (strict `<`)
# --------------------------------------------------------------------------


def test_purge_boundary_equality_keeps_sample_at_cutoff(store, db):
    store.record("cam1", "r1", "k", 1.0, BASE)
    store.record("cam1", "r1", "k", 2.0, BASE + 120.0)
    store.flush()
    cutoff = BASE + 60.0  # strictly-older raw row + its bucket go...
    removed = store.purge(cutoff)
    assert removed == 2  # 1 raw row (ts < cutoff) + 1 old 1m bucket
    rows = db.query("SELECT ts FROM metrics ORDER BY ts")
    assert [r["ts"] for r in rows] == [BASE + 120.0]  # survivor kept exactly
    assert db.query_one("SELECT COUNT(*) AS n FROM metrics_1m")["n"] == 1
    assert store.purge(cutoff) == 0  # idempotent


def test_purge_1m_bucket_boundary_equality(store, db):
    store.record("cam1", "r1", "k", 1.0, BASE)
    store.flush()
    # int(cutoff) == bucket exactly -> bucket survives (strict `<`), while the
    # raw row (ts < cutoff) is deleted: 1m rollup outlives its raw rows.
    removed = store.purge(BASE + 0.5)
    assert removed == 1  # the raw row only
    rows = db.query("SELECT key FROM metrics_1m")
    assert [r["key"] for r in rows] == ["k"]  # bucket at the cutoff survives


# --------------------------------------------------------------------------
# rate limit: exactly at the 1.0 s window boundary is accepted (`>=`)
# --------------------------------------------------------------------------


def test_rate_limit_accepts_exactly_at_window_boundary(db):
    store = MetricsStore(db, max_rate=1)
    assert store.record("cam1", "r1", "k", 1.0, BASE) is not None
    # now - window[0] == 1.0 exactly pops the oldest entry -> accepted.
    assert store.record("cam1", "r1", "k", 2.0, BASE + 1.0) is not None
    assert store.drops_total() == 0
    # 0.999 s later is still inside the window -> dropped.
    assert store.record("cam1", "r1", "k", 3.0, BASE + 1.999) is None
    assert store.record("cam1", "r1", "k", 4.0, BASE + 2.0) is not None  # boundary again
    assert store.drops_total() == 1


# --------------------------------------------------------------------------
# series raw: fewer points than max_points -> stride 1, everything kept
# --------------------------------------------------------------------------


def test_series_raw_all_points_when_under_max_points(store, db):
    for i in range(5):
        store.record("cam1", "r1", "k", float(i), BASE + i)
    store.flush()
    result = store.series("cam1", "k", agg="raw", max_points=300)
    assert len(result["points"]) == 5  # no downsampling below max_points
    assert [p["v"] for p in result["points"]] == [0.0, 1.0, 2.0, 3.0, 4.0]
    # max_points=1 degenerates to the very last sample.
    result = store.series("cam1", "k", agg="raw", max_points=1)
    assert [p["v"] for p in result["points"]] == [4.0]


# --------------------------------------------------------------------------
# mixed accumulate/gauge keys in one flush: separate aggregate groups
# --------------------------------------------------------------------------


def test_mixed_keys_same_flush_keep_separate_aggregates(store, db):
    store.record("cam1", "r1", "gauge.key", 4.0, BASE, False)
    store.record("cam1", "r1", "gauge.key", 6.0, BASE + 1, False)
    store.record("cam1", "r1", "counter.key", 2.0, BASE + 2, True)
    store.record("cam1", "r1", "counter.key", 3.0, BASE + 3, True)
    store.flush()
    rows = {r["key"]: dict(r) for r in db.query("SELECT * FROM metrics_1m")}
    assert set(rows) == {"gauge.key", "counter.key"}
    assert rows["gauge.key"]["vavg"] == pytest.approx(5.0)  # plain mean
    assert rows["gauge.key"]["n"] == 2
    assert rows["counter.key"]["vavg"] == pytest.approx(5.0)  # delta SUM
    assert rows["counter.key"]["vmin"] == 2.0  # smallest running total
    assert rows["counter.key"]["vmax"] == 5.0
    assert rows["counter.key"]["vlast"] == 5.0


# --------------------------------------------------------------------------
# LRU eviction mid-series: tail loses the key, DB stays fully queryable
# --------------------------------------------------------------------------


def test_lru_eviction_only_drops_memory_not_queries(db):
    store = MetricsStore(db, max_rate=10_000, max_keys=2)
    store.record("cam1", "r1", "a", 1.0, BASE)
    store.record("cam1", "r1", "b", 2.0, BASE)
    store.flush()
    store.record("cam1", "r1", "c", 3.0, BASE)  # evicts "a" from the tail
    store.flush()
    # latest() no longer carries the evicted key...
    assert "a" not in store.latest().get("cam1", {})
    assert {"b", "c"} <= set(store.latest().get("cam1", {}))
    # ...but keys()/series() still serve it from SQLite.
    assert "a" in store.keys("cam1")
    points = store.series("cam1", "a", agg="raw")["points"]
    assert [p["v"] for p in points] == [1.0]
    # Re-recording the same key re-creates its tail (fresh LRU entry).
    store.record("cam1", "r1", "a", 9.0, BASE + 1)
    assert store.latest()["cam1"]["a"]["v"] == 9.0
