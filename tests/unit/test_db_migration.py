"""Migration v2 tests: fresh DB, v1 upgrade, idempotency."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nanovision.db import MIGRATIONS, Database
from nanovision.events.store import EventStore
from nanovision.models import Event
from nanovision.rules.store import RuleStore

V2_TABLES = {"metrics", "metrics_1m", "reid_tracks", "reid_searches"}
RULE_V2_COLUMNS = {"resolve_mode", "escalation_json", "pack_id", "template_id"}


def _table_names(db: Database) -> set[str]:
    rows = db.query("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row["name"] for row in rows}


def _index_names(db: Database) -> set[str]:
    rows = db.query("SELECT name FROM sqlite_master WHERE type = 'index'")
    return {row["name"] for row in rows}


def _columns(db: Database, table: str) -> set[str]:
    rows = db.query(f"PRAGMA table_info({table})")
    return {row["name"] for row in rows}


def test_fresh_db_applies_v2(tmp_path):
    db = Database(tmp_path / "nv.db")
    try:
        assert V2_TABLES <= _table_names(db)
        assert {"metrics_query_idx", "reid_tracks_ts_idx"} <= _index_names(db)
        versions = {row["version"] for row in db.query("SELECT version FROM schema_migrations")}
        # v3 (recording_segments) extends the ledger; this test
        # still pins the v2 DDL exactly.
        assert {1, 2} <= versions

        # Exact metrics DDL.
        assert _columns(db, "metrics") == {"id", "camera_id", "rule_id", "key", "value", "ts"}
        assert _columns(db, "metrics_1m") == {
            "camera_id",
            "key",
            "bucket",
            "vmin",
            "vmax",
            "vavg",
            "vlast",
            "n",
        }
        pk_cols = {row["name"] for row in db.query("PRAGMA table_info(metrics_1m)") if row["pk"]}
        assert pk_cols == {"camera_id", "key", "bucket"}

        # Exact reid DDL.
        assert _columns(db, "reid_tracks") == {
            "id",
            "camera_id",
            "track_key",
            "ts",
            "last_ts",
            "bbox_json",
            "crop_path",
            "embedding",
            "embedding_kind",
            "quality",
        }
        assert _columns(db, "reid_searches") == {
            "id",
            "ts",
            "crop_path",
            "embedding",
            "embedding_kind",
            "note",
            "result_count",
        }

        # Rule columns: resolve_mode/escalation_json + pack_id/template_id.
        assert RULE_V2_COLUMNS <= _columns(db, "rules")
        defaults = {row["name"]: row["dflt_value"] for row in db.query("PRAGMA table_info(rules)")}
        assert defaults["resolve_mode"] == "'manual'"
        assert defaults["escalation_json"] == "'[]'"
    finally:
        db.close()


def test_fresh_db_v2_tables_usable(tmp_path):
    db = Database(tmp_path / "nv.db")
    try:
        db.execute(
            "INSERT INTO metrics (camera_id, rule_id, key, value, ts) VALUES (?, ?, ?, ?, ?)",
            ("cam-1", "rule-1", "zone.count", 3.0, 1_700_000_000.0),
        )
        row = db.query_one("SELECT camera_id, key, value FROM metrics")
        assert row["camera_id"] == "cam-1" and row["key"] == "zone.count" and row["value"] == 3.0

        db.execute(
            "INSERT INTO metrics_1m (camera_id, key, bucket, vmin, vmax, vavg, vlast, n) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("cam-1", "zone.count", 1_700_000_000, 1.0, 3.0, 2.0, 3.0, 3),
        )
        assert db.query_one("SELECT n FROM metrics_1m")["n"] == 3

        db.execute(
            "INSERT INTO reid_tracks (id, camera_id, track_key, ts, last_ts, bbox_json, "
            "embedding, embedding_kind, quality) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "rt.abc",
                "cam-1",
                7,
                1_700_000_000.0,
                1_700_000_060.0,
                "[0.1,0.2,0.3,0.4]",
                b"\x00\x00\x80?",
                "colorhist_v1",
                0.9,
            ),
        )
        assert (
            db.query_one("SELECT embedding_kind FROM reid_tracks")["embedding_kind"]
            == "colorhist_v1"
        )

        db.execute(
            "INSERT INTO reid_searches (id, ts, embedding, embedding_kind) VALUES (?, ?, ?, ?)",
            ("rs.abc", 1_700_000_000.0, b"\x00\x00\x80?", "colorhist_v1"),
        )
        assert db.query_one("SELECT id FROM reid_searches")["id"] == "rs.abc"
    finally:
        db.close()


def _build_v1_db(path: Path) -> None:
    """Create a pre-v2 database carrying existing rules/events rows."""
    conn = sqlite3.connect(path)
    conn.executescript(MIGRATIONS[0][1])
    now = 1_700_000_000.0
    conn.execute(
        "INSERT INTO rules (id, camera_id, name, type, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("rule_old", "cam_old", "Old rule", "intrusion", now, now),
    )
    conn.execute(
        "INSERT INTO events (id, type, title, started_at) VALUES (?, ?, ?, ?)",
        ("ev_old", "intrusion", "Old event", now),
    )
    conn.execute(
        "INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2026-01-01T00:00:00.000Z')"
    )
    conn.commit()
    conn.close()


def test_v1_db_upgrades_and_old_rows_keep_working(tmp_path):
    db_path = tmp_path / "upgrade.db"
    _build_v1_db(db_path)

    db = Database(db_path)  # applies v2 on open
    try:
        assert V2_TABLES <= _table_names(db)
        assert RULE_V2_COLUMNS <= _columns(db, "rules")

        # Old rule rows load with the new fields defaulted.
        store = RuleStore(db)
        rule = store.get("rule_old")
        assert rule is not None
        assert rule.resolve_mode == "manual"
        assert rule.escalation == []
        assert rule.pack_id is None
        assert rule.template_id is None

        # Old events keep working through the event store.
        events, _cursor = EventStore(db).query()
        assert [e.id for e in events] == ["ev_old"]
    finally:
        db.close()


def test_v2_columns_round_trip_through_rule_store(tmp_path):
    db = Database(tmp_path / "nv.db")
    try:
        store = RuleStore(db)
        created = store.create(
            {
                "name": "Auto offline watch",
                "type": "camera_offline",
                "camera_id": "cam-1",
                "resolve_mode": "auto",
                "escalation": [
                    {"after_seconds": 10, "severity": "high"},
                    {"after_seconds": 30, "severity": "critical"},
                ],
                "pack_id": "pack.health",
                "template_id": "tpl.offline.v1",
            }
        )
        fetched = store.get(created.id)
        assert fetched is not None
        assert fetched.resolve_mode == "auto"
        assert [(e.after_seconds, e.severity) for e in fetched.escalation] == [
            (10, "high"),
            (30, "critical"),
        ]
        assert fetched.pack_id == "pack.health"
        assert fetched.template_id == "tpl.offline.v1"

        # PATCH-style update round-trips the new fields too.
        updated = store.update(created.id, {"resolve_mode": "manual", "escalation": []})
        assert updated.resolve_mode == "manual"
        assert updated.escalation == []
        assert store.get(created.id).pack_id == "pack.health"

        # A rule created without the new fields gets the v2 defaults.
        plain = store.create({"name": "Plain", "type": "camera_offline", "camera_id": "cam-1"})
        fetched = store.get(plain.id)
        assert fetched is not None
        assert fetched.resolve_mode == "manual"
        assert fetched.escalation == []
        assert fetched.pack_id is None and fetched.template_id is None
    finally:
        db.close()


def test_reopening_a_v2_db_is_a_no_op(tmp_path):
    path = tmp_path / "reopen.db"
    db = Database(path)
    db.close()
    db = Database(path)
    try:
        rows = db.query("SELECT version FROM schema_migrations ORDER BY version")
        assert [row["version"] for row in rows] == [1, 2, 3]
    finally:
        db.close()
    # And once more for good measure (ledger-driven skip).
    db = Database(path)
    try:
        assert db.query_one("SELECT COUNT(*) AS n FROM schema_migrations")["n"] == 3
    finally:
        db.close()


def test_migration_v2_survives_events_store_roundtrip(tmp_path):
    """Events written pre-v2 keep round-tripping after the upgrade."""
    db_path = tmp_path / "events.db"
    _build_v1_db(db_path)
    db = Database(db_path)
    try:
        store = EventStore(db)
        event = store.create(
            Event(type="intrusion", title="new after upgrade", camera_id="cam_old", started_at=1.0)
        )
        fetched = store.get(event.id)
        assert fetched is not None
        assert fetched.model_dump() == event.model_dump()
    finally:
        db.close()
