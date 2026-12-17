"""Unit tests for server/storage_ops.py (rules, usage, cleanup, sweep)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from nanovision.clock import now_unix
from nanovision.config import Settings
from nanovision.db import Database
from nanovision.events.store import EventStore
from nanovision.metrics.store import MetricsStore
from nanovision.models import Event
from nanovision.server import storage_ops

MB = 1024 * 1024


@pytest.fixture()
def settings(tmp_path):
    value = Settings(data_dir=tmp_path / "data")
    value.ensure_dirs()
    return value


@pytest.fixture()
def db(settings):
    database = Database(settings.db_path)
    yield database
    database.close()


@pytest.fixture()
def state(settings, db):
    return SimpleNamespace(
        db=db,
        event_store=EventStore(db),
        metric_store=MetricsStore(db, max_rate=10_000),
        reid_store=None,
        registry=None,
    )


def _event(event_id: str, started_at: float, camera_id: str = "cam-1") -> Event:
    return Event(
        id=event_id,
        type="intrusion",
        title="t",
        camera_id=camera_id,
        started_at=started_at,
    )


def _write(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def _insert_track(db, track_id: str, last_ts: float, crop_path: str | None = None, camera_id="cam-1"):
    db.execute(
        "INSERT INTO reid_tracks (id, camera_id, track_key, ts, last_ts, bbox_json, "
        "crop_path, embedding, embedding_kind, quality) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (track_id, camera_id, 1, last_ts, last_ts, "[0,0,1,1]", crop_path, b"\x00\x00\x80?", "colorhist_v1", 0.5),
    )


def _insert_metric(db, ts: float, value: float = 1.0, camera_id: str = "cam-1") -> None:
    db.execute(
        "INSERT INTO metrics (camera_id, rule_id, key, value, ts) VALUES (?,?,?,?,?)",
        (camera_id, "r", "k", value, ts),
    )


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


class TestStorageRules:
    def test_defaults(self, db):
        rules = storage_ops.load_rules(db)
        assert rules == {
            **storage_ops.DEFAULT_RULES,
            "updated_at": None,
        }

    def test_save_partial_and_reload(self, db):
        saved = storage_ops.save_rules(db, {"event_keep_days": 5, "global_max_mb": 128.5})
        assert saved["event_keep_days"] == 5
        assert saved["global_max_mb"] == 128.5
        assert saved["updated_at"] and saved["updated_at"].endswith("Z")
        assert storage_ops.load_rules(db) == saved

    def test_invalid_stored_values_fall_back_to_defaults(self, db):
        db.execute(
            "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
            (
                storage_ops.STORAGE_RULES_KEY,
                db.dumps({"enabled": "bad", "event_keep_days": 99999, "reid_keep_days": 3}),
                "2026-01-01T00:00:00.000Z",
            ),
        )
        rules = storage_ops.load_rules(db)
        assert rules["enabled"] is True
        assert rules["event_keep_days"] == 30
        assert rules["reid_keep_days"] == 3

    @pytest.mark.parametrize(
        "patch",
        [
            {"bogus": 1},
            {"updated_at": "x"},
            {"enabled": "true"},
            {"event_keep_days": 1.5},
            {"event_keep_days": -1},
            {"reid_keep_days": 3651},
            {"reid_max_mb": -1},
            {"logs_max_mb": 1048577},
            {"sweep_interval_seconds": 59},
            {"sweep_interval_seconds": 86401},
        ],
    )
    def test_save_rejects_invalid(self, db, patch):
        with pytest.raises(storage_ops.StorageValidationError):
            storage_ops.save_rules(db, patch)

    def test_save_rejects_non_dict(self, db):
        with pytest.raises(storage_ops.StorageValidationError):
            storage_ops.save_rules(db, ["x"])


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


class TestUsageOps:
    def test_empty_usage_shape_and_zeros(self, settings, state):
        usage = storage_ops.storage_usage(settings, state)
        assert usage["camera_id"] is None
        assert set(usage["bytes"]) == {
            "db_bytes",
            "evidence_bytes",
            "clips_bytes",
            "reid_bytes",
            "logs_bytes",
            "models_bytes",
            "snapshots_bytes",
            "data_files_bytes",
            "free_bytes",
        }
        assert usage["bytes"]["data_files_bytes"] == 0
        assert usage["bytes"]["free_bytes"] > 0
        assert usage["counts"] == {
            "events": 0,
            "events_open": 0,
            "event_clips": 0,
            "reid_tracks": 0,
            "reid_searches": 0,
            "metrics_rows": 0,
            "log_files": 0,
        }
        assert usage["oldest"] == {
            "event_started_at": None,
            "reid_first_ts": None,
            "metrics_ts": None,
        }
        assert "camera" not in usage

    def test_usage_survives_missing_dirs(self, settings, state):
        import shutil

        shutil.rmtree(settings.clips_dir, ignore_errors=True)
        shutil.rmtree(settings.evidence_dir, ignore_errors=True)
        shutil.rmtree(settings.logs_dir, ignore_errors=True)
        usage = storage_ops.storage_usage(settings, state)
        assert usage["bytes"]["clips_bytes"] == 0
        assert usage["bytes"]["evidence_bytes"] == 0
        assert usage["bytes"]["logs_bytes"] == 0

    def test_usage_camera_unknown_raises_keyerror(self, settings, state):
        with pytest.raises(KeyError):
            storage_ops.storage_usage(settings, state, camera_id="missing")


# ---------------------------------------------------------------------------
# Cleanup edge cases
# ---------------------------------------------------------------------------


class TestCleanupEdges:
    def test_before_rfc3339_accepted(self, settings, state):
        old = state.event_store.create(_event("ev_old", 1_600_000_000.0))
        result = storage_ops.cleanup(
            settings,
            state,
            targets=["events"],
            before="2020-10-01T00:00:00.000Z",
        )
        assert result["deleted"]["events"] == 1
        assert state.event_store.get(old.id) is None

    def test_before_invalid_rejected(self, settings, state):
        with pytest.raises(storage_ops.StorageValidationError):
            storage_ops.cleanup(settings, state, targets=["events"], before="bad")

    def test_events_cleanup_dry_run_does_not_delete(self, settings, state):
        ev = state.event_store.create(_event("ev1", now_unix()))
        f = _write(settings.evidence_dir / f"{ev.id}.jpg", 42)
        result = storage_ops.cleanup(
            settings, state, targets=["events"], all=True, dry_run=True
        )
        assert result["deleted"]["events"] == 1
        assert result["deleted"]["evidence_files"] == 1
        assert result["freed_bytes"] == 42
        assert f.exists()
        assert state.event_store.get(ev.id) is not None

    def test_metrics_cleanup_with_real_store(self, settings, state):
        cutoff = 1000.0
        state.metric_store.record("cam-1", "r", "k", 1.0, 100.0)
        state.metric_store.record("cam-1", "r", "k", 2.0, 2000.0)
        state.metric_store.flush()
        state.metric_store.record("cam-1", "r", "k", 3.0, 50.0)  # buffered, flushed by cleanup
        result = storage_ops.cleanup(
            settings, state, targets=["metrics"], before=cutoff
        )
        # 2 old raw rows (100, 50) + 2 old 1m buckets (60, 0).
        assert result["deleted"]["metrics_rows"] == 4
        assert state.metric_store.count_rows() == 2  # fresh raw 2000 + bucket 1980

    def test_cleanup_per_target_error_is_contained(self, settings, state, monkeypatch):
        def boom(*_args, **_kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(storage_ops, "_cleanup_events", boom)
        ev = state.event_store.create(_event("ev1", now_unix()))
        result = storage_ops.cleanup(
            settings, state, targets=["events", "orphans"], all=True
        )
        assert isinstance(result, dict)
        assert state.event_store.get(ev.id) is not None  # failed target did not abort

    def test_vacuum_dry_run_and_execute(self, settings, state):
        dry = storage_ops.cleanup(settings, state, targets=["vacuum"], dry_run=True)
        assert dry["vacuumed"] is False
        real = storage_ops.cleanup(settings, state, targets=["vacuum"])
        assert real["vacuumed"] is True

    def test_logs_cleanup_without_cutoff_is_noop(self, settings, state):
        log = _write(settings.logs_dir / "a.log", 10)
        result = storage_ops.cleanup(settings, state, targets=["logs"])
        assert result["deleted"]["log_files"] == 0
        assert log.exists()


# ---------------------------------------------------------------------------
# Sweep: age + capacity caps + global cap
# ---------------------------------------------------------------------------


class TestSweepCaps:
    def test_event_max_mb_deletes_oldest_first(self, settings, state):
        now = 1_800_000_000.0
        ev1 = state.event_store.create(_event("ev1", now - 300))
        ev2 = state.event_store.create(_event("ev2", now - 200))
        ev3 = state.event_store.create(_event("ev3", now - 100))
        _write(settings.evidence_dir / f"{ev1.id}.jpg", 100)
        _write(settings.evidence_dir / f"{ev2.id}.jpg", 100)
        _write(settings.evidence_dir / f"{ev3.id}.jpg", 100)
        rules = storage_ops.save_rules(
            state.db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 0,
                "logs_keep_days": 0,
                "event_max_mb": 250 / MB,
            },
        )
        preview = storage_ops.sweep(settings, state, rules=rules, dry_run=True, now=now)
        assert preview["deleted"]["events"] == 1
        assert preview["deleted"]["evidence_files"] == 1
        assert preview["freed_bytes"] == 100
        assert state.event_store.get(ev1.id) is not None

        result = storage_ops.sweep(settings, state, rules=rules, now=now)
        assert result["deleted"]["events"] == 1
        assert result["freed_bytes"] == 100
        assert state.event_store.get(ev1.id) is None
        assert state.event_store.get(ev2.id) is not None
        assert state.event_store.get(ev3.id) is not None

    def test_reid_max_mb_deletes_oldest_tracks(self, settings, db, state):
        for idx, size in enumerate((100, 100, 100), start=1):
            crop = f"reid/crops/rt.{idx}.jpg"
            _write(settings.data_dir / crop, size)
            _insert_track(db, f"rt.{idx}", float(idx), crop_path=crop)
        rules = storage_ops.save_rules(
            db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 0,
                "logs_keep_days": 0,
                "reid_max_mb": 250 / MB,
            },
        )
        preview = storage_ops.sweep(settings, state, rules=rules, dry_run=True)
        assert preview["deleted"]["reid_tracks"] == 1
        assert preview["deleted"]["reid_crops"] == 1
        assert preview["freed_bytes"] == 100
        assert db.query_one("SELECT COUNT(*) AS n FROM reid_tracks")["n"] == 3

        result = storage_ops.sweep(settings, state, rules=rules)
        assert result["deleted"]["reid_tracks"] == 1
        assert result["deleted"]["reid_crops"] == 1
        assert result["freed_bytes"] == 100
        ids = {row["id"] for row in db.query("SELECT id FROM reid_tracks")}
        assert ids == {"rt.2", "rt.3"}
        assert not (settings.data_dir / "reid/crops/rt.1.jpg").exists()

    def test_metrics_max_mb_deletes_oldest_rows(self, settings, db, state):
        for ts in range(1, 6):
            _insert_metric(db, float(ts))
        rules = storage_ops.save_rules(
            db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 0,
                "logs_keep_days": 0,
                "metrics_max_mb": 200 / MB,  # 3 rows * 64 = 192 <= 200
            },
        )
        preview = storage_ops.sweep(settings, state, rules=rules, dry_run=True)
        assert preview["deleted"]["metrics_rows"] == 2
        assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 5

        result = storage_ops.sweep(settings, state, rules=rules)
        assert result["deleted"]["metrics_rows"] == 2
        remaining = [row["ts"] for row in db.query("SELECT ts FROM metrics ORDER BY ts")]
        assert remaining == [3.0, 4.0, 5.0]

    def test_metrics_age_then_cap(self, settings, db, state):
        now = 1_800_000_000.0
        for ts in (now - 3 * 86400, now - 2 * 86400, now - 10, now - 9, now - 8):
            _insert_metric(db, ts)
        rules = storage_ops.save_rules(
            db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 1,
                "logs_keep_days": 0,
                "metrics_max_mb": 200 / MB,  # after age: 3 rows left <= 3
            },
        )
        # Age removes 2 old rows; 3 remain, no cap deletions needed.
        result = storage_ops.sweep(settings, state, rules=rules, now=now)
        assert result["deleted"]["metrics_rows"] == 2
        assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 3

    def test_logs_max_mb_deletes_oldest_skips_server_log(self, settings, state):
        old = _write(settings.logs_dir / "old.log", 100)
        mid = _write(settings.logs_dir / "mid.log", 100)
        new = _write(settings.logs_dir / "new.log", 100)
        server = _write(settings.logs_dir / "server.log", 500)
        os.utime(old, (100, 100))
        os.utime(mid, (200, 200))
        os.utime(new, (300, 300))
        os.utime(server, (50, 50))
        rules = storage_ops.save_rules(
            state.db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 0,
                "logs_keep_days": 0,
                "logs_max_mb": 250 / MB,
            },
        )
        result = storage_ops.sweep(settings, state, rules=rules)
        assert result["deleted"]["log_files"] == 1
        assert result["freed_bytes"] == 100
        assert not old.exists()
        assert mid.exists() and new.exists() and server.exists()

    def test_global_max_mb_purges_events_then_reid_then_logs(self, settings, db, state):
        ev1 = state.event_store.create(_event("ev1", 10.0))
        ev2 = state.event_store.create(_event("ev2", 20.0))
        _write(settings.evidence_dir / f"{ev1.id}.jpg", 100)
        _write(settings.evidence_dir / f"{ev2.id}.jpg", 100)
        crop = "reid/crops/rt.1.jpg"
        _write(settings.data_dir / crop, 50)
        _insert_track(db, "rt.1", 1.0, crop_path=crop)
        log = _write(settings.logs_dir / "old.log", 50)
        os.utime(log, (10, 10))
        # Data files bytes: 200 events + 50 reid + 50 logs = 300.
        rules = storage_ops.save_rules(
            db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 0,
                "logs_keep_days": 0,
                "global_max_mb": 80 / MB,
            },
        )
        preview = storage_ops.sweep(settings, state, rules=rules, dry_run=True)
        assert preview["deleted"]["events"] == 2
        assert preview["deleted"]["reid_tracks"] == 1
        assert preview["deleted"]["log_files"] == 0
        assert preview["freed_bytes"] == 250
        assert state.event_store.get(ev1.id) is not None
        assert db.query_one("SELECT COUNT(*) AS n FROM reid_tracks")["n"] == 1
        assert log.exists()

        result = storage_ops.sweep(settings, state, rules=rules)
        assert result["deleted"]["events"] == 2
        assert result["deleted"]["reid_tracks"] == 1
        assert result["deleted"]["log_files"] == 0
        assert result["freed_bytes"] == 250
        assert db.query_one("SELECT COUNT(*) AS n FROM events")["n"] == 0
        assert db.query_one("SELECT COUNT(*) AS n FROM reid_tracks")["n"] == 0
        assert log.exists()

    def test_global_max_mb_reaches_logs_when_needed(self, settings, db, state):
        log1 = _write(settings.logs_dir / "a.log", 100)
        log2 = _write(settings.logs_dir / "b.log", 100)
        os.utime(log1, (10, 10))
        os.utime(log2, (20, 20))
        rules = storage_ops.save_rules(
            db,
            {
                "event_keep_days": 0,
                "reid_keep_days": 0,
                "metrics_keep_days": 0,
                "logs_keep_days": 0,
                "global_max_mb": 120 / MB,
            },
        )
        result = storage_ops.sweep(settings, state, rules=rules)
        assert result["deleted"]["log_files"] == 1
        assert not log1.exists() and log2.exists()

    def test_sweep_disabled_noop(self, settings, db, state):
        _insert_metric(db, 1.0)
        rules = storage_ops.save_rules(
            db,
            {"enabled": False, "event_keep_days": 1, "metrics_keep_days": 1},
        )
        result = storage_ops.sweep(settings, state, rules=rules, now=10**12)
        assert result["deleted"]["metrics_rows"] == 0
        assert db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 1
