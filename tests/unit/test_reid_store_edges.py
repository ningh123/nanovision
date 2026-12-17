"""Edge-case tests for ReidStore: thread concurrency, cursor stability across
deletions, dual-kind isolation with combined filters, and bounded rehydration.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.db import Database
from nanovision.reid.store import ReidStore

KIND_A = "colorhist_v1"
KIND_B = "osnet_x0_25"
DIM_A = 176
DIM_B = 512


def _vec(seed: int, dim: int = DIM_A) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture()
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture()
def store(settings, tmp_path):
    db = Database(tmp_path / "nanovision.db")
    s = ReidStore(db, settings, flush_seconds=3600.0)
    yield s
    s.close()


# --------------------------------------------------------------------------
# Concurrency: add during search from two threads
# --------------------------------------------------------------------------


def test_add_and_search_concurrent_threads(store):
    """add() and search() take the same lock: interleaved bursts must never
    corrupt the matrix or raise, and every added row stays searchable."""
    errors: list[Exception] = []
    added: list[str] = []
    start = threading.Barrier(2)

    def writer():
        try:
            start.wait()
            for i in range(40):
                added.append(store.add("cam1", i, 100.0 + i, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND_A))
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def reader():
        try:
            start.wait()
            for _ in range(40):
                store.search(_vec(0), KIND_A, top_k=10, min_score=-1.0)
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert errors == []
    assert len(added) == 40
    store.flush()
    result = store.search(_vec(5), KIND_A, top_k=50, min_score=-1.0)
    assert len(result) == 40  # every row (incl. concurrent adds) is searchable
    assert result[0]["track_key"] == 5  # exact nearest neighbour first


# --------------------------------------------------------------------------
# Cursor pagination stability when rows vanish mid-walk
# --------------------------------------------------------------------------


def test_cursor_pagination_survives_deleted_rows(store):
    """Deleting the rows a cursor already passed must not corrupt later
    pages: keyset positioning keeps the remaining walk duplicate-free."""
    for i, cam in enumerate(["cam1"] * 3 + ["cam2"] * 3):
        store.add(cam, i, 100.0 + i, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND_A)
    store.flush()

    page1, cursor = store.tracks(limit=2)  # newest two: ts 105, 104 (cam2)
    assert [r["ts"] for r in page1] == [105.0, 104.0]

    # Rows vanish mid-walk: one ALREADY visited (ts 104) and one still ahead
    # (ts 103) are deleted while the walk holds a cursor past ts 104.
    assert store.delete(camera_id="cam2", until=105.0) == 2

    page2, cursor = store.tracks(limit=2, cursor=cursor)
    assert [r["ts"] for r in page2] == [102.0, 101.0]  # deleted rows never appear
    page3, cursor = store.tracks(limit=2, cursor=cursor)
    assert [r["ts"] for r in page3] == [100.0]
    assert cursor is None
    seen = [r["id"] for r in page1 + page2 + page3]
    assert len(seen) == len(set(seen)) == 5  # no duplicates across the walk


# --------------------------------------------------------------------------
# Kind isolation with BOTH kinds present + combined camera filter
# --------------------------------------------------------------------------


def test_both_kinds_present_with_camera_filter(store):
    for i in range(2):
        store.add("cam1", i, 100.0 + i, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND_A)
    for i in range(2):
        store.add("cam1", 10 + i, 200.0 + i, [0, 0, 1, 1], None, _vec(i, DIM_B), 0.5, kind=KIND_B)
    store.add("cam2", 20, 300.0, [0, 0, 1, 1], None, _vec(9), 0.5, kind=KIND_A)

    # Same query vector family, kind gate AND camera filter combined.
    hits_a = store.search(_vec(0), KIND_A, top_k=10, camera_ids=["cam1"], min_score=-1.0)
    assert {h["track_key"] for h in hits_a} == {0, 1}  # cam2 row of kind A excluded
    hits_b = store.search(_vec(0, DIM_B), KIND_B, top_k=10, camera_ids=["cam1"], min_score=-1.0)
    assert {h["track_key"] for h in hits_b} == {10, 11}
    # A kind-A query never surfaces kind-B rows and vice versa.
    assert all(h["id"] for h in hits_a) and len(hits_a) == 2
    cam2_hits = store.search(_vec(9), KIND_A, top_k=10, camera_ids=["cam2"], min_score=-1.0)
    assert {h["track_key"] for h in cam2_hits} == {20}


# --------------------------------------------------------------------------
# Rehydration bounded when the DB holds more rows than max_tracks
# --------------------------------------------------------------------------


def test_rehydration_bounded_to_max_tracks(settings, tmp_path):
    db = Database(tmp_path / "nanovision.db")
    store1 = ReidStore(db, settings, flush_seconds=3600.0)
    for i in range(6):
        store1.add("cam1", i, 100.0 + i, [0, 0, 1, 1], None, _vec(i), 0.5, kind=KIND_A)
    store1.close()  # everything persisted

    capped = Settings(data_dir=settings.data_dir, reid_max_tracks=4)
    store2 = ReidStore(db, capped, flush_seconds=3600.0)
    in_memory = sum(index.size for index in store2._kinds.values())
    assert in_memory == 4  # memory bound, newest-by-last_ts kept
    # Newest rows searchable; the two oldest are memory-evicted but NOT
    # deleted from the DB (rehydration never deletes data).
    result = store2.search(_vec(5), KIND_A, min_score=-1.0)
    assert {h["ts"] for h in result} == {102.0, 103.0, 104.0, 105.0}
    n_db = int(db.query_one("SELECT COUNT(*) AS n FROM reid_tracks")["n"])
    assert n_db == 6
    store2.close()
