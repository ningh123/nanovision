"""API tests for /storage/* (usage, rules, cleanup, sweep)."""

from __future__ import annotations

import os
from pathlib import Path

from nanovision.clock import now_unix
from nanovision.models import Event

API = "/api/v1/storage"

RULE_KEYS = {
    "enabled",
    "event_keep_days",
    "event_max_mb",
    "reid_keep_days",
    "reid_max_mb",
    "metrics_keep_days",
    "metrics_max_mb",
    "logs_keep_days",
    "logs_max_mb",
    "global_max_mb",
    "sweep_interval_seconds",
    "updated_at",
}
DELETED_KEYS = {
    "events",
    "evidence_files",
    "clips",
    "reid_tracks",
    "reid_searches",
    "reid_crops",
    "metrics_rows",
    "log_files",
    "orphan_files",
}
BYTES_KEYS = {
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
COUNT_KEYS = {
    "events",
    "events_open",
    "event_clips",
    "reid_tracks",
    "reid_searches",
    "metrics_rows",
    "log_files",
}


def _create_camera(client, name: str = "Storage Cam") -> str:
    response = client.post(
        "/api/v1/cameras",
        json={"name": name, "source_kind": "synthetic", "source_url": "street"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _event(
    event_id: str,
    *,
    camera_id: str = "cam-1",
    started_at: float | None = None,
    state: str = "open",
) -> Event:
    return Event(
        id=event_id,
        type="intrusion",
        title="storage test",
        camera_id=camera_id,
        rule_id="rule-1",
        state=state,
        started_at=started_at if started_at is not None else now_unix(),
    )


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _insert_reid_track(
    state,
    track_id: str,
    *,
    camera_id: str = "cam-1",
    ts: float = 100.0,
    last_ts: float | None = None,
    crop_path: str | None = None,
) -> None:
    state.db.execute(
        "INSERT INTO reid_tracks (id, camera_id, track_key, ts, last_ts, bbox_json, "
        "crop_path, embedding, embedding_kind, quality) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            track_id,
            camera_id,
            1,
            ts,
            last_ts if last_ts is not None else ts,
            "[0.1,0.2,0.3,0.4]",
            crop_path,
            b"\x00\x00\x80?",
            "colorhist_v1",
            0.9,
        ),
    )


def _insert_search(state, search_id: str, *, ts: float = 100.0, crop_path: str | None = None):
    state.db.execute(
        "INSERT INTO reid_searches (id, ts, crop_path, embedding, embedding_kind, note, "
        "result_count) VALUES (?,?,?,?,?,?,?)",
        (search_id, ts, crop_path, b"\x00\x00\x80?", "colorhist_v1", None, 0),
    )


def _insert_metric(state, camera_id: str, key: str, value: float, ts: float) -> None:
    state.db.execute(
        "INSERT INTO metrics (camera_id, rule_id, key, value, ts) VALUES (?,?,?,?,?)",
        (camera_id, "r1", key, value, ts),
    )


def _insert_rollup(state, camera_id: str, key: str, bucket: int, n: int = 1) -> None:
    state.db.execute(
        "INSERT INTO metrics_1m (camera_id, key, bucket, vmin, vmax, vavg, vlast, n) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (camera_id, key, bucket, 1.0, 1.0, 1.0, 1.0, n),
    )


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


class TestRules:
    def test_get_rules_defaults(self, client):
        response = client.get(f"{API}/rules")
        assert response.status_code == 200
        data = response.json()
        assert set(data) == RULE_KEYS
        assert data == {
            "enabled": True,
            "event_keep_days": 30,
            "event_max_mb": 0,
            "reid_keep_days": 7,
            "reid_max_mb": 0,
            "metrics_keep_days": 7,
            "metrics_max_mb": 0,
            "logs_keep_days": 14,
            "logs_max_mb": 0,
            "global_max_mb": 0,
            "sweep_interval_seconds": 3600,
            "updated_at": None,
        }

    def test_put_rules_partial_merge_and_persist(self, client, state):
        first = client.put(
            f"{API}/rules",
            json={"event_keep_days": 10, "reid_max_mb": 512.5},
        )
        assert first.status_code == 200, first.text
        data = first.json()
        assert data["event_keep_days"] == 10
        assert data["reid_max_mb"] == 512.5
        assert data["metrics_keep_days"] == 7  # untouched default
        assert isinstance(data["updated_at"], str) and data["updated_at"].endswith("Z")
        assert set(data) == RULE_KEYS

        second = client.put(f"{API}/rules", json={"enabled": False})
        assert second.status_code == 200
        merged = second.json()
        assert merged["enabled"] is False
        assert merged["event_keep_days"] == 10  # persisted from first PUT
        assert merged["reid_max_mb"] == 512.5

        # Stored under the settings key storage_rules_v1.
        row = state.db.query_one("SELECT value_json FROM settings WHERE key = ?", ("storage_rules_v1",))
        assert row is not None
        assert state.db.loads(row["value_json"])["event_keep_days"] == 10
        assert client.get(f"{API}/rules").json() == merged

    def test_put_rules_wakes_retention_worker(self, client, state):
        class FakeWake:
            def __init__(self):
                self.woken = 0

            def set(self):
                self.woken += 1

        fake = FakeWake()
        state.storage_wake_event = fake
        response = client.put(f"{API}/rules", json={"logs_keep_days": 3})
        assert response.status_code == 200
        assert fake.woken == 1

    def test_put_rules_rejects_unknown_key(self, client):
        response = client.put(f"{API}/rules", json={"bogus": 1})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "validation_failed"

    def test_put_rules_validates_types_and_ranges(self, client):
        bad_payloads = [
            {"enabled": "yes"},
            {"enabled": 1},
            {"event_keep_days": "30"},
            {"event_keep_days": 30.0},
            {"event_keep_days": -1},
            {"event_keep_days": 3651},
            {"event_keep_days": True},
            {"event_max_mb": "10"},
            {"event_max_mb": -0.1},
            {"event_max_mb": 1048577},
            {"event_max_mb": True},
            {"sweep_interval_seconds": 59},
            {"sweep_interval_seconds": 86401},
            {"sweep_interval_seconds": 60.0},
            {"sweep_interval_seconds": "3600"},
            {"updated_at": "2026-01-01T00:00:00.000Z"},
        ]
        for payload in bad_payloads:
            response = client.put(f"{API}/rules", json=payload)
            assert response.status_code == 400, payload
            assert response.json()["error"]["code"] == "validation_failed"

    def test_put_rules_accepts_boundaries(self, client):
        payload = {
            "event_keep_days": 0,
            "reid_keep_days": 3650,
            "metrics_max_mb": 1048576,
            "global_max_mb": 0.0,
            "sweep_interval_seconds": 60,
        }
        response = client.put(f"{API}/rules", json=payload)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["event_keep_days"] == 0
        assert data["reid_keep_days"] == 3650
        assert data["metrics_max_mb"] == 1048576
        assert data["global_max_mb"] == 0.0
        assert data["sweep_interval_seconds"] == 60


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


class TestUsage:
    def test_usage_global_shape_and_math(self, client, state, settings):
        now = now_unix()
        event_ids = []
        for idx, (state_name, cam) in enumerate(
            [("open", "cam-a"), ("closed", "cam-a"), ("open", "cam-b")]
        ):
            ev = state.event_store.create(
                _event(f"ev_{idx}", camera_id=cam, started_at=now - 100 + idx, state=state_name)
            )
            event_ids.append(ev.id)
            _write(settings.evidence_dir / f"{ev.id}.jpg", b"e" * (10 + idx))
            _write(settings.clips_dir / f"{ev.id}.mp4", b"c" * (20 + idx))

        _write(settings.snapshots_dir / "frame.jpg", b"s" * 33)
        _write(settings.models_dir / "m.pt", b"m" * 44)
        _write(settings.logs_dir / "old.log", b"l" * 55)
        _write(settings.data_dir / "reid" / "crops" / "rt.a.jpg", b"r" * 66)
        _insert_reid_track(state, "rt.a", camera_id="cam-a", ts=now - 500, crop_path="reid/crops/rt.a.jpg")
        _insert_reid_track(state, "rt.b", camera_id="cam-b", ts=now - 400, crop_path=None)
        _insert_search(state, "rs.a", ts=now - 300, crop_path=None)
        _insert_metric(state, "cam-a", "k", 1.0, now - 200)
        _insert_rollup(state, "cam-a", "k", int(now) - 60)

        response = client.get(f"{API}/usage")
        assert response.status_code == 200
        data = response.json()
        assert data["camera_id"] is None
        assert "camera" not in data
        assert set(data) == {"camera_id", "bytes", "counts", "oldest", "rules"}
        assert set(data["bytes"]) == BYTES_KEYS
        assert set(data["counts"]) == COUNT_KEYS
        assert set(data["oldest"]) == {"event_started_at", "reid_first_ts", "metrics_ts"}
        assert set(data["rules"]) == RULE_KEYS

        b = data["bytes"]
        assert b["evidence_bytes"] == 10 + 11 + 12
        assert b["clips_bytes"] == 20 + 21 + 22
        assert b["reid_bytes"] == 66
        assert b["snapshots_bytes"] == 33
        assert b["models_bytes"] == 44
        assert b["logs_bytes"] >= 55
        assert b["data_files_bytes"] == (
            b["evidence_bytes"] + b["clips_bytes"] + b["reid_bytes"] + b["logs_bytes"]
        )
        assert b["db_bytes"] > 0
        assert b["free_bytes"] > 0

        counts = data["counts"]
        assert counts["events"] == 3
        assert counts["events_open"] == 2
        assert counts["event_clips"] == 3
        assert counts["reid_tracks"] == 2
        assert counts["reid_searches"] == 1
        assert counts["metrics_rows"] == 2
        assert counts["log_files"] >= 2  # server.log + old.log

        assert isinstance(data["oldest"]["event_started_at"], str)
        assert data["oldest"]["event_started_at"].endswith("Z")
        assert isinstance(data["oldest"]["reid_first_ts"], str)
        assert isinstance(data["oldest"]["metrics_ts"], str)

    def test_usage_camera_scope(self, client, state, settings):
        cam_a = _create_camera(client, "Cam A")
        cam_b = _create_camera(client, "Cam B")
        ev1 = state.event_store.create(_event("ev_a1", camera_id=cam_a, started_at=10.0, state="open"))
        ev2 = state.event_store.create(_event("ev_a2", camera_id=cam_a, started_at=20.0, state="closed"))
        ev3 = state.event_store.create(_event("ev_b1", camera_id=cam_b, started_at=30.0, state="open"))
        _write(settings.evidence_dir / f"{ev1.id}.jpg", b"a" * 5)
        _write(settings.evidence_dir / f"{ev3.id}.jpg", b"b" * 50)
        _write(settings.clips_dir / f"{ev2.id}.avi", b"a" * 7)
        _write(settings.clips_dir / f"{ev3.id}.mp4", b"b" * 70)
        _insert_reid_track(state, "rt.a", camera_id=cam_a, ts=10.0, crop_path="reid/crops/rt.a.jpg")
        _insert_reid_track(state, "rt.b", camera_id=cam_b, ts=10.0, crop_path="reid/crops/rt.b.jpg")
        _write(settings.data_dir / "reid" / "crops" / "rt.a.jpg", b"r" * 11)
        _write(settings.data_dir / "reid" / "crops" / "rt.b.jpg", b"r" * 99)
        _insert_metric(state, cam_a, "k", 1.0, 15.0)
        _insert_metric(state, cam_b, "k", 1.0, 15.0)

        response = client.get(f"{API}/usage", params={"camera_id": cam_a})
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["camera_id"] == cam_a
        # Top-level stays global.
        assert data["counts"]["events"] == 3
        assert data["counts"]["metrics_rows"] == 2
        assert set(data["camera"]) == {"camera_id", "counts", "bytes"}
        camera = data["camera"]
        assert camera["camera_id"] == cam_a
        assert camera["counts"] == {
            "events": 2,
            "events_open": 1,
            "event_clips": 1,
            "reid_tracks": 1,
            "metrics_rows": 1,
        }
        assert camera["bytes"] == {
            "evidence_bytes": 5,
            "clips_bytes": 7,
            "reid_bytes": 11,
            "total_bytes": 23,
        }

    def test_usage_unknown_camera_404(self, client):
        response = client.get(f"{API}/usage", params={"camera_id": "ghost"})
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"


# ---------------------------------------------------------------------------
# Cleanup validation
# ---------------------------------------------------------------------------


class TestCleanupValidation:
    def test_requires_valid_targets(self, client):
        for payload in (
            {},
            {"targets": []},
            {"targets": ["bogus"]},
            {"targets": "events"},
            {"targets": [1]},
            {"targets": ["events"]},  # no before / all
            {"targets": ["reid"]},
            {"targets": ["metrics"]},
        ):
            response = client.post(f"{API}/cleanup", json=payload)
            assert response.status_code == 400, payload
            assert response.json()["error"]["code"] == "validation_failed"

    def test_rejects_bad_before_and_flags(self, client):
        for payload in (
            {"targets": ["events"], "before": "not-a-time"},
            {"targets": ["events"], "before": 123, "all": "true"},
            {"targets": ["events"], "all": True, "dry_run": "no"},
            {"targets": ["orphans"], "camera_id": ""},
        ):
            response = client.post(f"{API}/cleanup", json=payload)
            assert response.status_code == 400, payload
            assert response.json()["error"]["code"] == "validation_failed"

    def test_unknown_camera_404(self, client):
        response = client.post(
            f"{API}/cleanup",
            json={"targets": ["events"], "all": True, "camera_id": "ghost"},
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"

    def test_logs_orphans_and_vacuum_need_no_cutoff(self, client):
        response = client.post(f"{API}/cleanup", json={"targets": ["logs", "orphans", "vacuum"]})
        assert response.status_code == 200, response.text
        data = response.json()
        assert set(data) == {"dry_run", "targets", "deleted", "freed_bytes", "vacuumed"}
        assert set(data["deleted"]) == DELETED_KEYS
        assert data["vacuumed"] is True


# ---------------------------------------------------------------------------
# Cleanup events / reid / metrics / logs / orphans / vacuum
# ---------------------------------------------------------------------------


class TestCleanupEvents:
    def test_events_dry_run_then_execute_and_camera_scope(self, client, state, settings):
        cam_a = _create_camera(client, "Clean A")
        cam_b = _create_camera(client, "Clean B")
        cutoff = now_unix() - 500.0
        old_a = state.event_store.create(_event("old_a", camera_id=cam_a, started_at=cutoff - 10))
        new_a = state.event_store.create(_event("new_a", camera_id=cam_a, started_at=cutoff + 10))
        old_b = state.event_store.create(_event("old_b", camera_id=cam_b, started_at=cutoff - 10))
        for ev in (old_a, new_a, old_b):
            _write(settings.evidence_dir / f"{ev.id}.jpg", b"e" * 10)
            _write(settings.clips_dir / f"{ev.id}.mp4", b"c" * 20)

        payload = {"targets": ["events"], "before": cutoff, "camera_id": cam_a, "dry_run": True}
        preview = client.post(f"{API}/cleanup", json=payload)
        assert preview.status_code == 200, preview.text
        body = preview.json()
        assert body["dry_run"] is True
        assert body["targets"] == ["events"]
        assert body["deleted"]["events"] == 1
        assert body["deleted"]["evidence_files"] == 1
        assert body["deleted"]["clips"] == 1
        assert body["freed_bytes"] == 30
        # Nothing was removed in dry-run mode.
        assert state.event_store.get(old_a.id) is not None
        assert (settings.evidence_dir / f"{old_a.id}.jpg").exists()

        result = client.post(f"{API}/cleanup", json={**payload, "dry_run": False}).json()
        assert result["deleted"]["events"] == 1
        assert result["freed_bytes"] == 30
        assert state.event_store.get(old_a.id) is None
        assert not (settings.evidence_dir / f"{old_a.id}.jpg").exists()
        assert not (settings.clips_dir / f"{old_a.id}.mp4").exists()
        # Other camera + fresh event survive.
        assert state.event_store.get(old_b.id) is not None
        assert state.event_store.get(new_a.id) is not None

    def test_events_all_ignores_before(self, client, state, settings):
        ev = state.event_store.create(_event("ev_keep", camera_id="cam-x", started_at=now_unix()))
        _write(settings.evidence_dir / f"{ev.id}.jpg", b"x")
        preview = client.post(
            f"{API}/cleanup",
            json={"targets": ["events"], "all": True, "before": "ignored", "dry_run": True},
        )
        assert preview.status_code == 200
        assert preview.json()["deleted"]["events"] == 1
        result = client.post(f"{API}/cleanup", json={"targets": ["events"], "all": True}).json()
        assert result["deleted"]["events"] == 1
        assert state.event_store.get(ev.id) is None


class TestCleanupReid:
    def test_reid_before_deletes_old_tracks_only(self, client, state, settings):
        cutoff = 1000.0
        _insert_reid_track(
            state, "rt.old", camera_id="cam-a", ts=100.0, last_ts=200.0, crop_path="reid/crops/rt.old.jpg"
        )
        _insert_reid_track(
            state, "rt.new", camera_id="cam-a", ts=2000.0, last_ts=2500.0, crop_path="reid/crops/rt.new.jpg"
        )
        _insert_search(state, "rs.old", ts=100.0, crop_path="reid/crops/rs.old.jpg")
        _write(settings.data_dir / "reid" / "crops" / "rt.old.jpg", b"o" * 12)
        _write(settings.data_dir / "reid" / "crops" / "rt.new.jpg", b"n" * 13)
        _write(settings.data_dir / "reid" / "crops" / "rs.old.jpg", b"s" * 14)

        preview = client.post(
            f"{API}/cleanup",
            json={"targets": ["reid"], "before": cutoff, "dry_run": True},
        ).json()
        assert preview["deleted"]["reid_tracks"] == 1
        assert preview["deleted"]["reid_searches"] == 0  # age cleanup never touches searches
        assert preview["deleted"]["reid_crops"] == 1
        assert preview["freed_bytes"] == 12
        assert (settings.data_dir / "reid" / "crops" / "rt.old.jpg").exists()

        result = client.post(
            f"{API}/cleanup", json={"targets": ["reid"], "before": cutoff}
        ).json()
        assert result["deleted"]["reid_tracks"] == 1
        assert result["deleted"]["reid_searches"] == 0
        assert result["deleted"]["reid_crops"] == 1
        assert result["freed_bytes"] == 12
        row = state.db.query_one("SELECT id FROM reid_tracks WHERE id = 'rt.old'")
        assert row is None
        assert state.db.query_one("SELECT id FROM reid_tracks WHERE id = 'rt.new'") is not None
        assert not (settings.data_dir / "reid" / "crops" / "rt.old.jpg").exists()
        assert (settings.data_dir / "reid" / "crops" / "rt.new.jpg").exists()
        assert state.db.query_one("SELECT id FROM reid_searches WHERE id = 'rs.old'") is not None

    def test_reid_all_with_camera_keeps_searches(self, client, state, settings):
        cam_a = _create_camera(client, "Reid Cam A")
        _insert_reid_track(state, "rt.a", camera_id=cam_a, ts=1.0, crop_path="reid/crops/rt.a.jpg")
        _insert_reid_track(state, "rt.b", camera_id="cam-b", ts=1.0, crop_path=None)
        _insert_search(state, "rs.a", ts=1.0, crop_path="reid/crops/rs.a.jpg")
        _write(settings.data_dir / "reid" / "crops" / "rt.a.jpg", b"a" * 4)
        _write(settings.data_dir / "reid" / "crops" / "rs.a.jpg", b"s" * 6)

        result = client.post(
            f"{API}/cleanup",
            json={"targets": ["reid"], "all": True, "camera_id": cam_a},
        ).json()
        assert result["deleted"]["reid_tracks"] == 1
        assert result["deleted"]["reid_searches"] == 0
        assert result["deleted"]["reid_crops"] == 1
        assert state.db.query_one("SELECT id FROM reid_tracks WHERE id = 'rt.b'") is not None
        assert state.db.query_one("SELECT id FROM reid_searches WHERE id = 'rs.a'") is not None
        assert (settings.data_dir / "reid" / "crops" / "rs.a.jpg").exists()

    def test_reid_all_global_deletes_tracks_searches_and_crops(self, client, state, settings):
        _insert_reid_track(state, "rt.a", camera_id="cam-a", ts=1.0, crop_path="reid/crops/rt.a.jpg")
        _insert_reid_track(state, "rt.b", camera_id="cam-b", ts=2.0, crop_path=None)
        _insert_search(state, "rs.a", ts=3.0, crop_path="reid/crops/rs.a.jpg")
        _write(settings.data_dir / "reid" / "crops" / "rt.a.jpg", b"a" * 4)
        _write(settings.data_dir / "reid" / "crops" / "rs.a.jpg", b"s" * 6)

        result = client.post(f"{API}/cleanup", json={"targets": ["reid"], "all": True}).json()
        assert result["deleted"]["reid_tracks"] == 2
        assert result["deleted"]["reid_searches"] == 1
        assert result["deleted"]["reid_crops"] == 2
        assert result["freed_bytes"] == 10
        assert state.db.query_one("SELECT COUNT(*) AS n FROM reid_tracks")["n"] == 0
        assert state.db.query_one("SELECT COUNT(*) AS n FROM reid_searches")["n"] == 0
        assert not (settings.data_dir / "reid" / "crops" / "rt.a.jpg").exists()
        assert not (settings.data_dir / "reid" / "crops" / "rs.a.jpg").exists()


class TestCleanupMetrics:
    def test_metrics_before_and_camera_scope(self, client, state):
        cam_a = _create_camera(client, "Metrics Cam A")
        cutoff = 1000.0
        _insert_metric(state, cam_a, "old", 1.0, 100.0)
        _insert_metric(state, cam_a, "new", 1.0, 2000.0)
        _insert_metric(state, "cam-b", "old", 1.0, 100.0)
        _insert_rollup(state, cam_a, "old", 60)
        _insert_rollup(state, cam_a, "new", 1980)
        _insert_rollup(state, "cam-b", "old", 60)

        preview = client.post(
            f"{API}/cleanup",
            json={"targets": ["metrics"], "before": cutoff, "camera_id": cam_a, "dry_run": True},
        ).json()
        assert preview["deleted"]["metrics_rows"] == 2  # raw old + rollup old for cam_a
        assert state.db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 3

        result = client.post(
            f"{API}/cleanup",
            json={"targets": ["metrics"], "before": cutoff, "camera_id": cam_a},
        ).json()
        assert result["deleted"]["metrics_rows"] == 2
        remaining_raw = {r["camera_id"] for r in state.db.query("SELECT camera_id FROM metrics")}
        assert remaining_raw == {cam_a, "cam-b"}
        assert state.db.query_one(
            "SELECT COUNT(*) AS n FROM metrics WHERE camera_id = ? AND ts < 1000", (cam_a,)
        )["n"] == 0
        # cam-b old rows untouched by camera scope.
        assert state.db.query_one(
            "SELECT COUNT(*) AS n FROM metrics WHERE camera_id = 'cam-b' AND ts < 1000"
        )["n"] == 1

    def test_metrics_all_deletes_raw_and_rollups(self, client, state):
        _insert_metric(state, "cam-a", "k", 1.0, 1.0)
        _insert_rollup(state, "cam-a", "k", 0)
        result = client.post(f"{API}/cleanup", json={"targets": ["metrics"], "all": True}).json()
        assert result["deleted"]["metrics_rows"] == 2
        assert state.db.query_one("SELECT COUNT(*) AS n FROM metrics")["n"] == 0
        assert state.db.query_one("SELECT COUNT(*) AS n FROM metrics_1m")["n"] == 0


class TestCleanupLogsOrphansVacuum:
    def test_logs_delete_old_skips_active_server_log(self, client, settings):
        old = _write(settings.logs_dir / "old.log", b"o" * 10)
        new = _write(settings.logs_dir / "new.log", b"n" * 20)
        active = _write(settings.logs_dir / "server.log", b"a" * 30)
        cutoff = 1_500_000_000.0
        os.utime(old, (cutoff - 100, cutoff - 100))
        os.utime(active, (cutoff - 100, cutoff - 100))
        os.utime(new, (cutoff + 100, cutoff + 100))

        preview = client.post(
            f"{API}/cleanup",
            json={"targets": ["logs"], "before": cutoff, "dry_run": True},
        ).json()
        assert preview["deleted"]["log_files"] == 1
        assert preview["freed_bytes"] == 10
        assert old.exists()

        result = client.post(
            f"{API}/cleanup", json={"targets": ["logs"], "before": cutoff}
        ).json()
        assert result["deleted"]["log_files"] == 1
        assert result["freed_bytes"] == 10
        assert not old.exists()
        assert new.exists()
        assert active.exists()  # active server.log is never deleted

        result = client.post(f"{API}/cleanup", json={"targets": ["logs"], "all": True}).json()
        assert result["deleted"]["log_files"] == 1
        assert not new.exists()
        assert active.exists()

    def test_orphans_dry_run_then_execute(self, client, state, settings):
        # Referenced files.
        ev = state.event_store.create(_event("ev_ref", camera_id="cam-a", started_at=10.0))
        ref_evidence = _write(settings.evidence_dir / f"{ev.id}.jpg", b"e" * 5)
        ref_clip = _write(settings.clips_dir / f"{ev.id}.mp4", b"c" * 6)
        ref_reid = _write(settings.data_dir / "reid" / "crops" / "rt.ref.jpg", b"r" * 7)
        _insert_reid_track(state, "rt.ref", camera_id="cam-a", ts=1.0, crop_path="reid/crops/rt.ref.jpg")
        # Orphans.
        orphan_ev = _write(settings.evidence_dir / "orphan.jpg", b"x" * 11)
        orphan_clip = _write(settings.clips_dir / "orphan.avi", b"y" * 12)
        orphan_crop = _write(settings.data_dir / "reid" / "crops" / "rt.orphan.jpg", b"z" * 13)

        preview = client.post(
            f"{API}/cleanup", json={"targets": ["orphans"], "dry_run": True}
        ).json()
        assert preview["deleted"]["orphan_files"] == 3
        assert preview["freed_bytes"] == 11 + 12 + 13
        assert orphan_ev.exists()

        result = client.post(f"{API}/cleanup", json={"targets": ["orphans"]}).json()
        assert result["deleted"]["orphan_files"] == 3
        assert result["freed_bytes"] == 11 + 12 + 13
        for path in (orphan_ev, orphan_clip, orphan_crop):
            assert not path.exists()
        for path in (ref_evidence, ref_clip, ref_reid):
            assert path.exists()

    def test_vacuum_dry_run_skips(self, client):
        dry = client.post(f"{API}/cleanup", json={"targets": ["vacuum"], "dry_run": True}).json()
        assert dry["vacuumed"] is False
        real = client.post(f"{API}/cleanup", json={"targets": ["vacuum"]}).json()
        assert real["vacuumed"] is True


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------


class TestSweep:
    def test_sweep_dry_run_and_execute_shape(self, client, state, settings):
        storage_ops = __import__("nanovision.server.storage_ops", fromlist=["x"])
        storage_ops.save_rules(
            state.db,
            {
                "event_keep_days": 1,
                "reid_keep_days": 1,
                "metrics_keep_days": 1,
                "logs_keep_days": 1,
            },
        )
        old = state.event_store.create(_event("ev_old", started_at=now_unix() - 3 * 86400.0))
        fresh = state.event_store.create(_event("ev_fresh", started_at=now_unix()))
        _write(settings.evidence_dir / f"{old.id}.jpg", b"x" * 9)
        _write(settings.clips_dir / f"{old.id}.mp4", b"y" * 8)
        _insert_metric(state, "cam-a", "old", 1.0, now_unix() - 3 * 86400.0)
        _insert_metric(state, "cam-a", "fresh", 1.0, now_unix())

        preview = client.post(f"{API}/sweep", json={"dry_run": True})
        assert preview.status_code == 200, preview.text
        body = preview.json()
        assert set(body) == {"dry_run", "targets", "deleted", "freed_bytes", "vacuumed"}
        assert set(body["deleted"]) == DELETED_KEYS
        assert body["dry_run"] is True
        assert body["vacuumed"] is False
        assert body["targets"] == ["events", "reid", "metrics", "logs"]
        assert body["deleted"]["events"] == 1
        assert body["deleted"]["evidence_files"] == 1
        assert body["deleted"]["clips"] == 1
        assert body["deleted"]["metrics_rows"] == 1
        assert body["freed_bytes"] == 17
        assert state.event_store.get(old.id) is not None

        result = client.post(f"{API}/sweep", json={}).json()
        assert result["dry_run"] is False
        assert result["deleted"]["events"] == 1
        assert result["deleted"]["metrics_rows"] == 1
        assert result["freed_bytes"] == 17
        assert state.event_store.get(old.id) is None
        assert state.event_store.get(fresh.id) is not None
        assert not (settings.evidence_dir / f"{old.id}.jpg").exists()

    def test_sweep_rejects_bad_dry_run(self, client):
        response = client.post(f"{API}/sweep", json={"dry_run": "yes"})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "validation_failed"
