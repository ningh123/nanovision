"""Concurrency tests for the camera registry (no lost updates).

``CameraRegistry.update`` / ``set_status`` / ``apply_onvif_probe`` must run
their whole snapshot -> mutate -> persist cycle under the registry lock, so
concurrent writers never lose an update: every successful PATCH bumps the
revision by exactly one, and the in-memory model matches the persisted rows.
"""

import threading

import pytest

from nanovision.cameras.registry import CameraRegistry, RevisionConflict
from nanovision.config import Settings
from nanovision.db import Database

WORKERS = 8
PATCHES_PER_WORKER = 25


@pytest.fixture
def db(tmp_path) -> Database:
    database = Database(tmp_path / "race.db")
    yield database
    database.close()


@pytest.fixture
def registry(db) -> CameraRegistry:
    reg = CameraRegistry(db, Settings(data_dir=db.path.parent))
    reg.load()
    return reg


def _synthetic(name: str = "Race Cam") -> dict:
    return {"name": name, "source_kind": "synthetic", "source_url": "street"}


def _run_workers(worker, count: int = WORKERS) -> list[BaseException]:
    """Start ``count`` worker threads released together by a barrier."""
    barrier = threading.Barrier(count)
    errors: list[BaseException] = []
    started = threading.Event()

    def wrapped(n: int) -> None:
        started.wait(timeout=5)
        barrier.wait(timeout=5)
        try:
            worker(n)
        except BaseException as exc:  # collected, asserted below
            errors.append(exc)

    threads = [threading.Thread(target=wrapped, args=(n,)) for n in range(count)]
    for thread in threads:
        thread.start()
    started.set()
    for thread in threads:
        thread.join(timeout=30)
    return errors


def _reload(db: Database) -> CameraRegistry:
    fresh = CameraRegistry(db, Settings(data_dir=db.path.parent))
    fresh.load()
    return fresh


# ---------------------------------------------------------------------------
# PATCH stress
# ---------------------------------------------------------------------------


def test_concurrent_patches_do_not_lose_updates(db, registry) -> None:
    """8 workers x 25 PATCHes on one camera -> revision advances by exactly 200."""
    cam = registry.create(_synthetic("Patch Storm"))
    revisions: set[int] = set()
    revisions_lock = threading.Lock()

    def worker(n: int) -> None:
        for i in range(PATCHES_PER_WORKER):
            updated = registry.update(cam.id, {"location": f"worker-{n}-iter-{i}"})
            with revisions_lock:
                revisions.add(updated.revision)

    errors = _run_workers(worker)

    assert errors == []
    total = WORKERS * PATCHES_PER_WORKER
    final = registry.get(cam.id)
    assert final.revision == 1 + total, "every successful PATCH must bump revision by 1"
    assert len(revisions) == total, "returned revisions must be unique (no lost updates)"
    assert revisions == set(range(2, 2 + total))

    # In-memory and on-disk state agree after the storm.
    reloaded = _reload(db).get(cam.id)
    assert reloaded.revision == final.revision
    assert reloaded.location == final.location


def test_concurrent_patches_with_optimistic_revision_exactly_one_wins(db, registry) -> None:
    """All workers PATCH with the same `revision` guard: only one may succeed."""
    cam = registry.create(_synthetic("Guarded"))
    wins: list[int] = []
    conflicts: list[RevisionConflict] = []
    lock = threading.Lock()

    def worker(_n: int) -> None:
        try:
            registry.update(cam.id, {"location": "won"}, revision=cam.revision)
            with lock:
                wins.append(1)
        except RevisionConflict:
            with lock:
                conflicts.append(RevisionConflict("stale"))

    errors = _run_workers(worker)

    assert errors == []
    assert len(wins) == 1
    assert len(conflicts) == WORKERS - 1
    assert registry.get(cam.id).revision == cam.revision + 1


def test_concurrent_patch_and_stats_do_not_corrupt_state(db, registry) -> None:
    """PATCH writers (revision bumps) race stats writers (no revision bump).

    Stats must never resurrect an old revision or overwrite a PATCH while
    holding a stale snapshot.
    """
    cam = registry.create(_synthetic("Mixed"))
    stop = threading.Event()

    def patcher(n: int) -> None:
        i = 0
        while not stop.is_set() and i < PATCHES_PER_WORKER:
            registry.update(cam.id, {"location": f"p{n}-{i}"})
            i += 1

    def stat_writer(n: int) -> None:
        tick = 0
        while not stop.is_set() and tick < PATCHES_PER_WORKER * 4:
            registry.set_status_stats(
                cam.id, fps_capture=float(tick % 30), last_frame_at=float(tick)
            )
            tick += 1

    def status_flipperr(_n: int) -> None:
        for i in range(PATCHES_PER_WORKER):
            registry.set_status(cam.id, "online" if i % 2 == 0 else "offline", f"flip-{i}")

    errors: list[BaseException] = []
    barrier = threading.Barrier(WORKERS)

    def run(kind: int):
        def wrapped(n: int) -> None:
            barrier.wait(timeout=5)
            try:
                if kind == 0:
                    patcher(n)
                elif kind == 1:
                    stat_writer(n)
                else:
                    status_flipperr(n)
            except BaseException as exc:
                errors.append(exc)

        return wrapped

    threads = [threading.Thread(target=run(0), args=(n,)) for n in range(3)]
    threads += [threading.Thread(target=run(1), args=(n,)) for n in range(2)]
    threads += [threading.Thread(target=run(2), args=(n,)) for n in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    stop.set()

    assert errors == []
    final = registry.get(cam.id)
    patches = 3 * PATCHES_PER_WORKER
    assert final.revision == 1 + patches, "stats/status writers must not touch revision"
    reloaded = _reload(db).get(cam.id)
    assert reloaded.revision == final.revision
    # Status must be one of the flipped states and internally consistent.
    assert final.status.state in ("online", "offline")
    assert reloaded.status.state == final.status.state


def test_concurrent_apply_onvif_probe_preserves_merge_semantics(db, registry) -> None:
    """Parallel probe merges never drop credentials or lose a revision."""
    cam = registry.create(
        {
            "name": "Probe Race",
            "source_kind": "onvif",
            "onvif": {
                "endpoint": "http://192.168.1.64/onvif/device_service",
                "username": "admin",
                "password": "sekret",
            },
        }
    )
    revisions: set[int] = set()
    lock = threading.Lock()

    def worker(n: int) -> None:
        for i in range(PATCHES_PER_WORKER):
            updated = registry.apply_onvif_probe(
                cam.id,
                {
                    "endpoint": f"http://192.168.1.64/ep-{n}-{i}",
                    "ptz": bool(i % 2),
                    "device_info": {"manufacturer": f"m{n}", "profiles": [{"token": f"t{n}"}]},
                },
            )
            with lock:
                revisions.add(updated.revision)

    errors = _run_workers(worker)

    assert errors == []
    total = WORKERS * PATCHES_PER_WORKER
    final = registry.get(cam.id)
    assert final.revision == 1 + total
    assert len(revisions) == total
    # Credentials preserved through every merge.
    assert final.onvif.username == "admin"
    assert final.onvif.password == "sekret"
    reloaded = _reload(db).get(cam.id)
    assert reloaded.onvif.password == "sekret"
    assert reloaded.onvif.username == "admin"


def test_update_unknown_camera_raises_key_error(registry) -> None:
    with pytest.raises(KeyError):
        registry.update("missing", {"name": "X"})


def test_locked_update_mutator_exception_leaves_state_untouched(db, registry) -> None:
    """A failing mutator aborts the update: no in-memory or on-disk change."""
    cam = registry.create(_synthetic("Atomic"))

    def boom(_cam):
        raise RuntimeError("validation exploded")

    with pytest.raises(RuntimeError):
        registry._locked_update(cam.id, boom)

    got = registry.get(cam.id)
    assert got.revision == 1
    assert got.name == "Atomic"
    assert _reload(db).get(cam.id).revision == 1
