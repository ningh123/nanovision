"""Runtime storage retention worker tests.

The worker reloads ``storage_rules_v1`` from the settings table each cycle,
skips sweeping when ``enabled`` is false, and runs ``storage_ops.sweep`` on
its ``sweep_interval_seconds`` cadence or when woken by ``PUT /storage/rules``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanovision.clock import now_unix
from nanovision.models import Event
from nanovision.server import storage_ops
from nanovision.server.app import (
    _next_sweep_interval,
    _retention_worker,
    _run_storage_sweep,
)

pytest.importorskip("fastapi")


def _make_event(event_id: str, started_at: float) -> Event:
    return Event(
        id=event_id,
        type="intrusion",
        title="retention",
        camera_id="cam-1",
        rule_id="rule-1",
        started_at=started_at,
        snapshot_path=f"snapshots/evidence/{event_id}.jpg",
    )


def test_sweep_purges_old_events_and_files(settings, state):
    storage_ops.save_rules(state.db, {"event_keep_days": 1})
    store = state.event_store
    old = store.create(_make_event("ev_old", now_unix() - 2 * 86400.0))
    fresh = store.create(_make_event("ev_fresh", now_unix() - 10.0))

    evidence = Path(settings.evidence_dir) / "ev_old.jpg"
    evidence.write_bytes(b"jpeg")
    clip_mp4 = Path(settings.clips_dir) / "ev_old.mp4"
    clip_mp4.write_bytes(b"mp4")
    clip_avi = Path(settings.clips_dir) / "ev_fresh.avi"
    clip_avi.write_bytes(b"avi")

    result = _run_storage_sweep(settings, state)
    assert result["dry_run"] is False
    assert result["deleted"]["events"] == 1
    assert result["deleted"]["evidence_files"] == 1
    assert result["deleted"]["clips"] == 1
    assert store.get(old.id) is None
    assert store.get(fresh.id) is not None
    assert not evidence.exists()
    assert not clip_mp4.exists()
    assert clip_avi.exists()


def test_sweep_disabled_rules_skip(settings, state):
    storage_ops.save_rules(state.db, {"enabled": False, "event_keep_days": 1})
    store = state.event_store
    event = store.create(_make_event("ev_keep", now_unix() - 999999.0))
    evidence = Path(settings.evidence_dir) / "ev_keep.jpg"
    evidence.write_bytes(b"jpeg")

    result = _run_storage_sweep(settings, state)
    assert result["deleted"]["events"] == 0
    assert store.get(event.id) is not None
    assert evidence.exists()


def test_sweep_zero_days_disables_age_purge(settings, state):
    storage_ops.save_rules(
        state.db,
        {
            "event_keep_days": 0,
            "reid_keep_days": 0,
            "metrics_keep_days": 0,
            "logs_keep_days": 0,
        },
    )
    store = state.event_store
    event = store.create(_make_event("ev_ancient", 1.0))
    result = _run_storage_sweep(settings, state)
    assert result["deleted"]["events"] == 0
    assert store.get(event.id) is not None


def test_next_sweep_interval_uses_rules_and_falls_back():
    assert _next_sweep_interval({"sweep_interval_seconds": 120}) == 120.0
    assert _next_sweep_interval({}) == 3600.0
    assert _next_sweep_interval({"sweep_interval_seconds": "bad"}) == 3600.0


def test_run_storage_sweep_missing_store_tolerates(settings, state):
    """Sweep still works when optional stores were not constructed."""
    state.event_store = None
    result = _run_storage_sweep(settings, state)
    assert set(result) == {"dry_run", "targets", "deleted", "freed_bytes", "vacuumed"}


async def test_retention_worker_runs_on_startup_and_wakes(settings, state):
    storage_ops.save_rules(
        state.db,
        {
            "event_keep_days": 1,
            "reid_keep_days": 0,
            "metrics_keep_days": 0,
            "logs_keep_days": 0,
            "sweep_interval_seconds": 3600,
        },
    )
    store = state.event_store
    store.create(_make_event("ev_startup", now_unix() - 3 * 86400.0))
    wake_event = asyncio.Event()
    fake_state = SimpleNamespace(
        db=state.db,
        event_store=store,
        metric_store=state.metric_store,
        reid_store=None,
        storage_wake_event=wake_event,
    )
    task = asyncio.create_task(_retention_worker(settings, fake_state, first_run_delay=0))
    try:
        for _ in range(100):
            if store.get("ev_startup") is None:
                break
            await asyncio.sleep(0.02)
        assert store.get("ev_startup") is None, "worker did not sweep on startup"

        # A later event is picked up when PUT /storage/rules wakes the worker.
        store.create(_make_event("ev_woken", now_unix() - 3 * 86400.0))
        wake_event.set()
        for _ in range(100):
            if store.get("ev_woken") is None:
                break
            await asyncio.sleep(0.02)
        assert store.get("ev_woken") is None, "worker did not sweep after wake"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_lifespan_cancels_worker_cleanly(settings):
    """Boot + shutdown with default runtime rules must not hang or raise."""
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    app = create_app(settings)
    with TestClient(app):
        pass  # shutdown path cancels the sleeping worker task


def test_lifespan_with_disabled_rules_boots(settings):
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    app = create_app(settings)
    with TestClient(app) as client:
        response = client.put("/api/v1/storage/rules", json={"enabled": False})
        assert response.status_code == 200
        assert response.json()["enabled"] is False
    # No hanging task on shutdown.
