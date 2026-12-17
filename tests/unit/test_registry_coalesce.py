"""Unit tests: SQLite write coalescing in ``CameraRegistry.set_status_stats``.

The analysis engine persists per-camera stats on every analysis tick
(~8-15 Hz per camera). The registry must update its in-memory model on
every call while writing the ``cameras`` row to SQLite at most once per
second per camera. State transitions (``set_status``) and API mutations
(``update``) keep persisting immediately.
"""

import threading
import time

import pytest

from nanovision.cameras.registry import CameraRegistry
from nanovision.config import Settings
from nanovision.db import Database

_WRITE_HEADS = ("INSERT", "UPDATE", "DELETE")


class CountingDatabase(Database):
    """Database that counts mutating statements (INSERT/UPDATE/DELETE)."""

    def __init__(self, path) -> None:
        super().__init__(path)
        self._write_lock = threading.Lock()
        self.write_count = 0

    def execute(self, sql, params=()):
        if sql.lstrip().upper().startswith(_WRITE_HEADS):
            with self._write_lock:
                self.write_count += 1
        return super().execute(sql, params)


@pytest.fixture
def db(tmp_path) -> CountingDatabase:
    database = CountingDatabase(tmp_path / "coalesce.db")
    yield database
    database.close()


@pytest.fixture
def registry(db) -> CameraRegistry:
    reg = CameraRegistry(db, Settings(data_dir=db.path.parent))
    reg.load()
    return reg


def _synthetic(name: str = "Coalesce Cam") -> dict:
    return {"name": name, "source_kind": "synthetic", "source_url": "street"}


def _reload(db) -> CameraRegistry:
    fresh = CameraRegistry(db, Settings(data_dir=db.path.parent))
    fresh.load()
    return fresh


# ---------------------------------------------------------------------------
# Coalescing behavior
# ---------------------------------------------------------------------------


def test_100_stats_updates_cost_few_writes(db, registry) -> None:
    """Micro-benchmark: 100 ticks must not mean 100 row writes."""
    cam = registry.create(_synthetic())
    db.write_count = 0  # ignore the create()
    for i in range(100):
        registry.set_status_stats(cam.id, fps_capture=10.0 + i, last_frame_at=1000.0 + i)
    assert db.write_count < 50, f"expected coalesced writes, saw {db.write_count}"
    # The in-memory model reflects EVERY call, not only the persisted ones.
    got = registry.get(cam.id)
    assert got.status.fps_capture == 109.0
    assert got.status.last_frame_at == 1099.0


def test_first_stats_update_persists_immediately(db, registry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status_stats(cam.id, fps_capture=12.5, last_frame_at=555.0)
    loaded = _reload(db).get(cam.id)
    assert loaded is not None
    assert loaded.status.fps_capture == 12.5
    assert loaded.status.last_frame_at == 555.0


def test_stats_within_window_are_pending_until_flush(db, registry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status_stats(cam.id, fps_capture=20.0)  # first: persisted
    writes_after_first = db.write_count
    assert writes_after_first >= 1

    registry.set_status_stats(cam.id, fps_capture=21.0)  # inside window: pending
    assert db.write_count == writes_after_first
    assert _reload(db).get(cam.id).status.fps_capture == 20.0

    registry.flush_pending()  # shutdown path: pending row reaches SQLite
    assert db.write_count == writes_after_first + 1
    assert _reload(db).get(cam.id).status.fps_capture == 21.0
    assert registry._status_pending == set()


def test_coalesce_window_expires_after_one_second(db, registry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status_stats(cam.id, fps_capture=1.0)
    baseline = db.write_count

    registry.set_status_stats(cam.id, fps_capture=2.0)  # fresh: coalesced away
    assert db.write_count == baseline

    # Simulate the 1s coalesce window elapsing instead of sleeping.
    with registry._lock:
        registry._status_persisted_at[cam.id] = time.monotonic() - 2.0
    registry.set_status_stats(cam.id, fps_capture=3.0)
    assert db.write_count == baseline + 1
    assert _reload(db).get(cam.id).status.fps_capture == 3.0


def test_set_status_persists_immediately_and_clears_pending(db, registry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status_stats(cam.id, fps_capture=5.0)  # first stats write
    registry.set_status_stats(cam.id, fps_capture=6.0)  # coalesced -> pending
    assert registry._status_pending == {cam.id}

    baseline = db.write_count
    registry.set_status(cam.id, "online", "streaming")  # transition: immediate
    assert db.write_count == baseline + 1
    assert registry._status_pending == set()
    loaded = _reload(db).get(cam.id)
    assert loaded.status.state == "online"
    assert loaded.status.fps_capture == 6.0  # coalesced value rode along


def test_update_still_persists_immediately(db, registry) -> None:
    cam = registry.create(_synthetic())
    db.write_count = 0
    updated = registry.update(cam.id, {"name": "Renamed"})
    assert db.write_count == 1
    assert updated.revision == 2
    assert _reload(db).get(cam.id).name == "Renamed"


def test_delete_drops_coalesce_state(db, registry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status_stats(cam.id, fps_capture=1.0)
    registry.set_status_stats(cam.id, fps_capture=2.0)  # pending
    registry.delete(cam.id)
    assert registry._status_pending == set()
    assert cam.id not in registry._status_persisted_at
    with pytest.raises(KeyError):
        registry.set_status_stats(cam.id, fps_capture=3.0)
