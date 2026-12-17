"""Unit tests for the ReidStore."""

from __future__ import annotations

import time

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.db import Database
from nanovision.reid.store import ReidStore

KIND = "colorhist_v1"


def _vec(seed: int, dim: int = 176) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture()
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture()
def store(settings, tmp_path):
    db = Database(tmp_path / "nanovision.db")
    s = ReidStore(db, settings, flush_seconds=3600.0)  # no time-based flush in tests
    s._db = db  # exposed for buffered-state assertions (counts() flushes by design)
    yield s
    s.close()


def _db_count(store: ReidStore) -> int:
    return int(store._db.query_one("SELECT COUNT(*) AS n FROM reid_tracks")["n"])


class TestAddSearch:
    def test_exact_topk_ordering(self, store):
        vectors = [_vec(i) for i in range(6)]
        for i, v in enumerate(vectors):
            store.add("cam1", i, 100.0 + i, [0.0, 0.0, 0.5, 1.0], None, v, 0.7, kind=KIND)
        # Query is vector 3 plus tiny noise: row 3 must rank first, results
        # sorted by descending cosine, scores in [0, 1].
        query = (vectors[3] + np.random.default_rng(99).normal(size=176) * 1e-4).astype(np.float32)
        results = store.search(query, KIND, top_k=6, min_score=-1.0)
        assert results[0]["track_key"] == 3
        assert abs(results[0]["score"] - 1.0) < 1e-3
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)
        assert len(results) == 6

    def test_top_k_limits_results(self, store):
        for i in range(10):
            store.add("cam1", i, 100.0 + i, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND)
        query = _vec(4)
        results = store.search(query, KIND, top_k=3, min_score=-1.0)
        assert len(results) == 3
        assert results[0]["track_key"] == 4

    def test_dedup_by_camera_and_track_key(self, store):
        v = _vec(7)
        store.add("cam1", 42, 100.0, [0, 0, 1, 1], None, v, 0.5, kind=KIND)
        store.add("cam1", 42, 108.0, [0, 0, 1, 1], None, v * 0.5, 0.5, kind=KIND)
        store.add("cam1", 43, 101.0, [0, 0, 1, 1], None, _vec(8), 0.5, kind=KIND)
        results = store.search(v, KIND, top_k=50, min_score=-1.0)
        keys = [(r["camera_id"], r["track_key"]) for r in results]
        assert keys.count(("cam1", 42)) == 1
        assert len(keys) == 2  # one per (camera, track) pair

    def test_kind_isolation(self, store):
        store.add("cam1", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        store.add("cam1", 2, 100.0, [0, 0, 1, 1], None, _vec(2, dim=512), 0.5, kind="osnet_x0_25")
        # A colorhist vector never matches osnet rows (and vice versa); a
        # mismatched dim is rejected, not crashed on.
        assert store.search(_vec(1), "osnet_x0_25", min_score=0.0) == []
        assert store.search(_vec(2, dim=512), KIND, min_score=0.0) == []
        osnet_hits = store.search(_vec(2, dim=512), "osnet_x0_25", min_score=-1.0)
        assert [r["track_key"] for r in osnet_hits] == [2]

    def test_unknown_dim_without_kind_raises(self, store):
        with pytest.raises(ValueError, match="kind"):
            store.add("cam1", 1, 100.0, [0, 0, 1, 1], None, _vec(3, dim=77), 0.5)

    def test_filters_camera_since_until_min_score(self, store):
        store.add("cam-a", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        store.add("cam-a", 2, 200.0, [0, 0, 1, 1], None, _vec(2), 0.5, kind=KIND)
        store.add("cam-b", 1, 150.0, [0, 0, 1, 1], None, _vec(3), 0.5, kind=KIND)
        query = _vec(1)

        results = store.search(query, KIND, min_score=-1.0)
        assert len(results) == 3
        assert results[0]["camera_id"] == "cam-a" and results[0]["track_key"] == 1
        only_b = store.search(query, KIND, camera_ids=["cam-b"], min_score=-1.0)
        assert [r["camera_id"] for r in only_b] == ["cam-b"]
        multi = store.search(query, KIND, camera_ids=["cam-a", "cam-b"], min_score=-1.0)
        assert len(multi) == 3

        # ts is 100 for the query row: window (50, 120] matches it only.
        early = store.search(query, KIND, since=50.0, until=120.0, min_score=-1.0)
        assert [r["track_key"] for r in early] == [1]
        # since=180 keeps rows still active at/after 180 (overlap semantics:
        # last_ts >= since AND ts <= until) — the ts=200 sighting.
        late = store.search(query, KIND, since=180.0, min_score=-1.0)
        assert [r["track_key"] for r in late] == [2]
        # min_score: at 0.9 only the exact self-match survives; independent
        # random vectors sit far below it.
        assert [r["track_key"] for r in store.search(query, KIND, min_score=0.9)] == [1]

    def test_zero_and_mismatched_query_vectors(self, store):
        store.add("cam1", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        assert store.search(np.zeros(176, np.float32), KIND, min_score=0.0) == []
        assert store.search(_vec(1, dim=999), KIND, min_score=0.0) == []

    def test_result_payload_shape(self, store):
        store.add("cam9", 5, 123.0, [0.1, 0.2, 0.3, 0.9], None, _vec(5), 0.4, kind=KIND)
        (hit,) = store.search(_vec(5), KIND, min_score=-1.0)
        assert set(hit) == {
            "id",
            "camera_id",
            "track_key",
            "ts",
            "last_ts",
            "score",
            "crop_path",
            "bbox",
        }
        assert hit["id"].startswith("rt.")
        assert hit["ts"] == 123.0 and hit["last_ts"] == 123.0
        assert hit["bbox"] == [0.1, 0.2, 0.3, 0.9]


class TestPersistence:
    def test_row_count_flush(self, store):
        for i in range(255):
            store.add("cam1", i, 100.0 + i, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND)
        assert _db_count(store) == 0  # still buffered
        store.add("cam1", 999, 999.0, [0, 0, 1, 1], None, _vec(999), 0.5, kind=KIND)
        # 256 buffered rows cross the batch threshold -> flushed inside add().
        assert store._pending == []
        assert _db_count(store) == 256

    def test_close_flushes(self, store):
        store.add("cam1", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        assert _db_count(store) == 0
        store.close()
        assert _db_count(store) == 1

    def test_time_based_flush(self, tmp_path, settings):
        db = Database(tmp_path / "nanovision.db")
        store = ReidStore(db, settings, flush_seconds=0.05)
        store.add("cam1", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        assert _db_count(store) == 0
        time.sleep(0.08)
        store.add("cam1", 2, 101.0, [0, 0, 1, 1], None, _vec(2), 0.5, kind=KIND)
        assert _db_count(store) == 2
        store.close()

    def test_rows_reload_on_reopen(self, store, settings, tmp_path):
        store.add("cam1", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        store.flush()
        reopened = ReidStore(Database(tmp_path / "nanovision.db"), settings)
        assert reopened.counts() == {"total": 1, KIND: 1}
        hits = reopened.search(_vec(1), KIND, min_score=-1.0)
        assert len(hits) == 1
        reopened.close()

    def test_crop_files_written_atomically(self, store, settings):
        crop = np.full((60, 30, 3), 90, dtype=np.uint8)
        row_id = store.add("cam1", 1, 100.0, [0, 0, 1, 1], crop, _vec(1), 0.5, kind=KIND)
        relative = store.crop_path_for(row_id)
        assert relative == f"reid/crops/{row_id}.jpg"
        full = settings.data_dir / relative
        assert full.is_file()
        assert not list(settings.data_dir.glob("reid/crops/*.tmp"))  # no temp leftovers


class TestEvictionAndDelete:
    def test_eviction_at_cap_removes_db_rows_and_files(self, tmp_path):
        settings = Settings(data_dir=tmp_path / "data", reid_max_tracks=3)
        db = Database(tmp_path / "nanovision.db")
        store = ReidStore(db, settings, flush_seconds=3600.0)
        ids = []
        for i in range(4):
            crop = np.zeros((10, 5, 3), dtype=np.uint8)
            ids.append(store.add("cam1", i, 100.0 + i, [0, 0, 1, 1], crop, _vec(i), 0.5, kind=KIND))
            store.flush()
        # Oldest row (ts=100) evicted when the 4th crossed the cap.
        assert store.counts() == {"total": 3, KIND: 3}
        assert store.crop_path_for(ids[0]) is None  # evicted from the DB
        crop_dir = settings.data_dir / "reid" / "crops"
        assert not (crop_dir / f"{ids[0]}.jpg").exists()
        for row_id in ids[1:]:
            assert (crop_dir / f"{row_id}.jpg").exists()
        # The query vector of the evicted row no longer matches.
        assert store.search(_vec(0), KIND, min_score=0.0) == []
        store.close()

    def test_delete_by_camera_and_until(self, store):
        store.add("cam-a", 1, 100.0, [0, 0, 1, 1], None, _vec(1), 0.5, kind=KIND)
        store.add("cam-a", 2, 300.0, [0, 0, 1, 1], None, _vec(2), 0.5, kind=KIND)
        store.add("cam-b", 1, 200.0, [0, 0, 1, 1], None, _vec(3), 0.5, kind=KIND)
        assert store.delete(camera_id="cam-a", until=250.0) == 1
        assert store.counts() == {"total": 2, KIND: 2}
        assert store.delete(camera_id="cam-a") == 1
        assert store.counts() == {"total": 1, KIND: 1}
        assert store.delete() == 1
        assert store.counts() == {"total": 0}
        assert store.delete() == 0

    def test_delete_removes_crop_files(self, store, settings):
        crop = np.zeros((10, 5, 3), dtype=np.uint8)
        row_id = store.add("cam1", 1, 100.0, [0, 0, 1, 1], crop, _vec(1), 0.5, kind=KIND)
        full = settings.data_dir / "reid" / "crops" / f"{row_id}.jpg"
        assert full.exists()
        assert store.delete(camera_id="cam1") == 1
        assert not full.exists()


class TestTracksPagination:
    def _seed(self, store, n: int, camera_id: str = "cam1", start_ts: float = 100.0):
        for i in range(n):
            store.add(camera_id, i, start_ts + i * 0.5, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND)
        store.flush()

    def test_keyset_pagination_no_overlap(self, store):
        self._seed(store, 30)
        seen: set[str] = set()
        cursor = None
        pages = 0
        while True:
            items, cursor = store.tracks(limit=10, cursor=cursor)
            pages += 1
            ids = {item["id"] for item in items}
            assert ids.isdisjoint(seen)
            seen |= ids
            timestamps = [item["ts"] for item in items]
            assert timestamps == sorted(timestamps, reverse=True)
            if cursor is None:
                break
        assert pages == 3
        assert len(seen) == 30

    def test_tied_timestamps_do_not_skip_rows(self, store):
        # Same ts for every row: the (ts, id) keyset must still page through.
        for i in range(12):
            store.add("cam1", i, 100.0, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND)
        store.flush()
        seen = []
        cursor = None
        while True:
            items, cursor = store.tracks(limit=5, cursor=cursor)
            seen.extend(item["id"] for item in items)
            if cursor is None:
                break
        assert len(seen) == 12

    def test_filters(self, store):
        self._seed(store, 5, camera_id="cam-a", start_ts=100.0)
        self._seed(store, 5, camera_id="cam-b", start_ts=200.0)
        items, _ = store.tracks(camera_id="cam-b")
        assert {item["camera_id"] for item in items} == {"cam-b"}
        items, _ = store.tracks(since=200.0)
        assert all(item["ts"] >= 200.0 for item in items)
        items, _ = store.tracks(until=175.0)
        assert items and all(item["ts"] <= 175.0 for item in items)
        with pytest.raises(ValueError, match="cursor"):
            store.tracks(cursor="@@@not-a-cursor@@@")

    def test_limit_clamped(self, store):
        self._seed(store, 10)
        items, _ = store.tracks(limit=500)
        assert len(items) <= 200


class TestSavedSearches:
    def test_add_and_get_search(self, store, settings):
        crop = np.zeros((20, 10, 3), dtype=np.uint8)
        search_id = store.add_search(_vec(1), KIND, 3, crop_bgr=crop, note="queries=1")
        assert search_id.startswith("rs.")
        saved = store.get_search(search_id)
        assert saved is not None
        assert saved["embedding_kind"] == KIND
        assert np.allclose(saved["embedding"], _vec(1), atol=1e-6)
        assert saved["result_count"] == 3
        assert saved["crop_path"] == f"reid/crops/{search_id}.jpg"
        assert (settings.data_dir / saved["crop_path"]).is_file()
        assert store.get_search("rs.missing") is None

    def test_search_persists_without_crop(self, store):
        search_id = store.add_search(_vec(2), KIND, 0)
        saved = store.get_search(search_id)
        assert saved["crop_path"] is None


class TestPerf:
    @staticmethod
    def _seed_many(store, n: int, dim: int = 512, kind: str = "osnet_x0_25") -> None:
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(n, dim)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        for i in range(n):
            store.add(
                f"cam{i % 4}", i % 2000, float(i), [0, 0, 1, 1], None, matrix[i], 0.5, kind=kind
            )

    def test_search_10k_rows_under_200ms(self, tmp_path):
        settings = Settings(data_dir=tmp_path / "data")
        store = ReidStore(Database(tmp_path / "nanovision.db"), settings, flush_seconds=3600.0)
        try:
            t0 = time.perf_counter()
            self._seed_many(store, 10_000)
            seed_seconds = time.perf_counter() - t0
            query = _vec(1, dim=512)
            t0 = time.perf_counter()
            results = store.search(query, "osnet_x0_25", top_k=50, min_score=0.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            assert len(results) == 50
            assert elapsed_ms < 200, f"10k search took {elapsed_ms:.1f} ms"
            print(f"\nperf: 10k seed={seed_seconds:.1f}s search={elapsed_ms:.1f}ms")
        finally:
            store.close()

    def test_search_50k_rows_under_200ms_ci_margin(self, tmp_path):
        settings = Settings(data_dir=tmp_path / "data")
        store = ReidStore(Database(tmp_path / "nanovision.db"), settings, flush_seconds=3600.0)
        try:
            self._seed_many(store, 50_000)
            query = _vec(2, dim=512)
            # Warm-up pass (numpy threading setup), then the measured pass.
            store.search(query, "osnet_x0_25", top_k=50, min_score=0.0)
            t0 = time.perf_counter()
            results = store.search(query, "osnet_x0_25", top_k=50, min_score=0.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            assert len(results) == 50
            # Loose CI margin; the local target is < 50 ms (see task report).
            assert elapsed_ms < 200, f"50k search took {elapsed_ms:.1f} ms"
            print(f"\nperf: 50k search={elapsed_ms:.1f}ms")
        finally:
            store.close()
