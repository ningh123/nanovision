"""Migration v3 tests: dormant recording_segments table on fresh + v2 DBs.

Continuous recording was removed from the product; migration v3 and its table
stay in place (schema history is untouched) even though nothing writes rows.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from nanovision.db import MIGRATIONS, Database
from nanovision.events.store import EventStore
from nanovision.models import Event

V3_TABLE = "recording_segments"
V3_COLUMNS = {"id", "camera_id", "path", "start_ts", "end_ts", "bytes", "frames", "created_at"}
V3_INDEXES = {"recording_segments_camera_idx", "recording_segments_start_idx"}


def _table_names(db: Database) -> set[str]:
    rows = db.query("SELECT name FROM sqlite_master WHERE type = 'table'")
    return {row["name"] for row in rows}


def _index_names(db: Database) -> set[str]:
    rows = db.query("SELECT name FROM sqlite_master WHERE type = 'index'")
    return {row["name"] for row in rows}


def _columns(db: Database, table: str) -> set[str]:
    rows = db.query(f"PRAGMA table_info({table})")
    return {row["name"] for row in rows}


def test_fresh_db_applies_v3(tmp_path):
    db = Database(tmp_path / "nv.db")
    try:
        assert V3_TABLE in _table_names(db)
        assert V3_INDEXES <= _index_names(db)
        versions = {row["version"] for row in db.query("SELECT version FROM schema_migrations")}
        assert versions == {1, 2, 3}
        assert _columns(db, V3_TABLE) == V3_COLUMNS
        # Camera+start_ts index really covers the playback query shape.
        idx_rows = db.query("PRAGMA index_info(recording_segments_camera_idx)")
        assert [row["name"] for row in idx_rows] == ["camera_id", "start_ts"]
    finally:
        db.close()


def _build_v2_db(path: Path) -> None:
    """Create a pre-v3 database carrying cameras + events rows."""
    conn = sqlite3.connect(path)
    for _version, sql in MIGRATIONS[:2]:
        conn.executescript(sql)
    now = 1_700_000_000.0
    conn.execute(
        "INSERT INTO cameras (id, name, source_kind, source_url, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("cam_old", "Old Cam", "synthetic", "street", now, now),
    )
    conn.execute(
        "INSERT INTO events (id, type, title, camera_id, started_at) VALUES (?, ?, ?, ?, ?)",
        ("ev_old", "intrusion", "Old event", "cam_old", now),
    )
    conn.executescript(
        "INSERT INTO schema_migrations (version, applied_at) VALUES"
        " (1, '2026-01-01T00:00:00.000Z'),"
        " (2, '2026-01-01T00:00:01.000Z');"
    )
    conn.commit()
    conn.close()


def test_v2_db_upgrades_and_old_rows_keep_working(tmp_path):
    db_path = tmp_path / "upgrade.db"
    _build_v2_db(db_path)

    db = Database(db_path)  # applies v3 on open
    try:
        assert V3_TABLE in _table_names(db)
        assert V3_INDEXES <= _index_names(db)
        versions = [
            row["version"]
            for row in db.query("SELECT version FROM schema_migrations ORDER BY version")
        ]
        assert versions == [1, 2, 3]

        # Pre-existing rows untouched by the new table.
        assert db.query_one("SELECT name FROM cameras WHERE id = 'cam_old'") is not None
        events, _cursor = EventStore(db).query()
        assert [e.id for e in events] == ["ev_old"]

        # The dormant table stays structurally usable (raw SQL only; the
        # recording subsystem itself was removed).
        db.execute(
            "INSERT INTO recording_segments "
            "(id, camera_id, path, start_ts, end_ts, bytes, frames, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("seg.old", "cam_old", "recordings/cam_old/a.mp4", 1.0, 2.0, 123, 20, "2026-01-01T00:00:00.000Z"),
        )
        row = db.query_one("SELECT bytes FROM recording_segments WHERE id = 'seg.old'")
        assert row["bytes"] == 123
    finally:
        db.close()


def test_reopening_a_v3_db_is_a_no_op(tmp_path):
    path = tmp_path / "reopen.db"
    db = Database(path)
    db.close()
    db = Database(path)
    try:
        rows = db.query("SELECT version FROM schema_migrations ORDER BY version")
        assert [row["version"] for row in rows] == [1, 2, 3]
        assert db.query_one("SELECT COUNT(*) AS n FROM recording_segments")["n"] == 0
    finally:
        db.close()
    db = Database(path)
    try:
        assert db.query_one("SELECT COUNT(*) AS n FROM schema_migrations")["n"] == 3
    finally:
        db.close()


def test_migration_v3_coexists_with_event_store_roundtrip(tmp_path):
    """Events written before/after the v3 upgrade keep round-tripping."""
    db_path = tmp_path / "events.db"
    _build_v2_db(db_path)
    db = Database(db_path)
    try:
        store = EventStore(db)
        event = store.create(
            Event(type="intrusion", title="new after v3", camera_id="cam_old", started_at=1.0)
        )
        fetched = store.get(event.id)
        assert fetched is not None
        assert fetched.model_dump() == event.model_dump()
        assert db.query_one("SELECT COUNT(*) AS n FROM recording_segments")["n"] == 0
    finally:
        db.close()
