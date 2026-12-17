"""SQLite persistence layer.

One connection per usage context guarded by a lock (SQLite in WAL mode handles
multi-reader/single-writer). All timestamps are stored as REAL unix seconds;
JSON payloads are TEXT columns validated at the model boundary.

Migrations are plain SQL applied in order and recorded in ``schema_migrations``.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .clock import iso

log = logging.getLogger(__name__)

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
          version    INTEGER PRIMARY KEY,
          applied_at TEXT NOT NULL
        );

        CREATE TABLE cameras (
          id            TEXT PRIMARY KEY,
          name          TEXT NOT NULL,
          source_kind   TEXT NOT NULL,
          source_url    TEXT NOT NULL,
          enabled       INTEGER NOT NULL DEFAULT 1,
          location      TEXT NOT NULL DEFAULT '',
          tags_json     TEXT NOT NULL DEFAULT '[]',
          onvif_json    TEXT,
          analysis_json TEXT NOT NULL DEFAULT '{}',
          stream_json   TEXT NOT NULL DEFAULT '{}',
          status_json   TEXT NOT NULL DEFAULT '{}',
          revision      INTEGER NOT NULL DEFAULT 1,
          created_at    REAL NOT NULL,
          updated_at    REAL NOT NULL
        );

        CREATE TABLE rules (
          id                    TEXT PRIMARY KEY,
          camera_id             TEXT NOT NULL,
          name                  TEXT NOT NULL,
          type                  TEXT NOT NULL,
          enabled               INTEGER NOT NULL DEFAULT 1,
          armed                 INTEGER NOT NULL DEFAULT 1,
          severity              TEXT NOT NULL DEFAULT 'medium',
          objects_json          TEXT NOT NULL DEFAULT '[]',
          objects_match         TEXT NOT NULL DEFAULT 'any',
          confidence            REAL NOT NULL DEFAULT 0.5,
          min_duration_seconds  REAL NOT NULL DEFAULT 0,
          cooldown_seconds      REAL NOT NULL DEFAULT 30,
          cooldown_scope        TEXT NOT NULL DEFAULT 'rule',
          merge_window_seconds  REAL NOT NULL DEFAULT 0,
          zones_json            TEXT NOT NULL DEFAULT '[]',
          schedule_json         TEXT,
          params_json           TEXT NOT NULL DEFAULT '{}',
          actions_json          TEXT NOT NULL DEFAULT '[{"type":"banner"}]',
          notes                 TEXT NOT NULL DEFAULT '',
          revision              INTEGER NOT NULL DEFAULT 1,
          created_at            REAL NOT NULL,
          updated_at            REAL NOT NULL
        );
        CREATE INDEX rules_camera_idx ON rules(camera_id, enabled);

        CREATE TABLE events (
          id              TEXT PRIMARY KEY,
          kind            TEXT NOT NULL DEFAULT 'rule',
          type            TEXT NOT NULL,
          severity        TEXT NOT NULL DEFAULT 'medium',
          state           TEXT NOT NULL DEFAULT 'open',
          title           TEXT NOT NULL,
          description     TEXT NOT NULL DEFAULT '',
          camera_id       TEXT,
          camera_name     TEXT,
          rule_id         TEXT,
          rule_name       TEXT,
          zone_names_json TEXT NOT NULL DEFAULT '[]',
          confidence      REAL NOT NULL DEFAULT 0,
          track_ids_json  TEXT NOT NULL DEFAULT '[]',
          payload_json    TEXT NOT NULL DEFAULT '{}',
          snapshot_path   TEXT,
          dry_run         INTEGER NOT NULL DEFAULT 0,
          started_at      REAL NOT NULL,
          ended_at        REAL,
          ack_at          REAL,
          ack_by          TEXT,
          closed_at       REAL
        );
        CREATE INDEX events_started_idx ON events(started_at DESC);
        CREATE INDEX events_camera_idx ON events(camera_id, started_at DESC);
        CREATE INDEX events_state_idx ON events(state, severity, started_at DESC);

        CREATE TABLE settings (
          key        TEXT PRIMARY KEY,
          value_json TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );
        """,
    ),
    (
        2,
        """
        -- Metrics subsystem: raw samples + 1-minute rollups.
        CREATE TABLE metrics (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          camera_id TEXT NOT NULL,
          rule_id TEXT,
          key TEXT NOT NULL,
          value REAL NOT NULL,
          ts REAL NOT NULL
        );
        CREATE INDEX metrics_query_idx ON metrics(camera_id, key, ts);

        CREATE TABLE metrics_1m (
          camera_id TEXT NOT NULL,
          key TEXT NOT NULL,
          bucket INTEGER NOT NULL,          -- floor(ts / 60) * 60
          vmin REAL NOT NULL, vmax REAL NOT NULL,
          vavg REAL NOT NULL, vlast REAL NOT NULL,
          n INTEGER NOT NULL,
          PRIMARY KEY (camera_id, key, bucket)
        );

        -- ReID subsystem: track embeddings + saved searches.
        CREATE TABLE reid_tracks (
          id TEXT PRIMARY KEY,              -- "rt.<uuid>"
          camera_id TEXT NOT NULL,
          track_key INTEGER NOT NULL,
          ts REAL NOT NULL,                 -- first embedded sighting
          last_ts REAL NOT NULL,
          bbox_json TEXT NOT NULL,          -- normalized xyxy of first sighting
          crop_path TEXT,                   -- relative to data dir
          embedding BLOB NOT NULL,          -- float32 LE, L2-normalized
          embedding_kind TEXT NOT NULL,     -- "osnet_x0_25" | "colorhist_v1"
          quality REAL                      -- 0..1 heuristic (size/blur/conf)
        );
        CREATE INDEX reid_tracks_ts_idx ON reid_tracks(camera_id, ts);

        CREATE TABLE reid_searches (
          id TEXT PRIMARY KEY,              -- "rs.<uuid>"
          ts REAL NOT NULL,
          crop_path TEXT,
          embedding BLOB NOT NULL,
          embedding_kind TEXT NOT NULL,
          note TEXT,
          result_count INTEGER
        );

        -- Rule schema v2: auto-resolve mode,
        -- escalation ladder, capability-pack provenance. ALTER keeps existing
        -- rows valid (old rules become resolve_mode='manual', escalation=[]).
        ALTER TABLE rules ADD COLUMN resolve_mode TEXT NOT NULL DEFAULT 'manual';
        ALTER TABLE rules ADD COLUMN escalation_json TEXT NOT NULL DEFAULT '[]';
        ALTER TABLE rules ADD COLUMN pack_id TEXT;
        ALTER TABLE rules ADD COLUMN template_id TEXT;
        """,
    ),
    (
        3,
        """
        -- Continuous recording segments (dormant). One row per finalized
        -- H.264 segment file under data/recordings/<camera_id>/...; rows are
        -- inserted only after the temp file is atomically renamed into place.
        CREATE TABLE recording_segments (
          id        TEXT PRIMARY KEY,         -- "seg.<uuid>"
          camera_id TEXT NOT NULL,
          path      TEXT NOT NULL,            -- relative to the data dir
          start_ts  REAL NOT NULL,            -- unix seconds of first frame
          end_ts    REAL NOT NULL,            -- unix seconds of last frame
          bytes     INTEGER NOT NULL,
          frames    INTEGER NOT NULL,
          created_at TEXT NOT NULL
        );
        CREATE INDEX recording_segments_camera_idx ON recording_segments(camera_id, start_ts);
        CREATE INDEX recording_segments_start_idx ON recording_segments(start_ts);
        """,
    ),
]


class Database:
    """Thin SQLite wrapper: migrations + helpers. One instance per process."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._migrate()

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            applied = {
                row["version"]
                for row in self._conn.execute("SELECT version FROM schema_migrations")
            }
            for version, sql in MIGRATIONS:
                if version in applied:
                    continue
                self._conn.executescript(sql)
                self._conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, iso()),
                )
                log.info("applied migration v%d", version)

    # -- helpers ---------------------------------------------------------------

    def execute(self, sql: str, params: tuple | list = ()) -> None:
        with self._lock, self._conn:
            self._conn.execute(sql, params)

    def query(self, sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params))

    def query_one(self, sql: str, params: tuple | list = ()) -> sqlite3.Row | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    @staticmethod
    def dumps(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def loads(raw: str | None, default: Any = None) -> Any:
        if raw is None or raw == "":
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return default


def iter_rows(rows: list[sqlite3.Row]) -> Iterator[dict]:
    for row in rows:
        yield dict(row)
