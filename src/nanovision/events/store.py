"""SQLite-backed event store.

Persists ``models.Event`` objects in the ``events`` table, provides filtered
queries with opaque keyset-pagination cursors, and the aggregate stats used by
``GET /events/stats``.

Timestamps are stored as REAL unix seconds; ``zone_names`` / ``track_ids`` /
``payload`` live in JSON TEXT columns and are mapped through
``Database.dumps`` / ``Database.loads``.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
from typing import Any

from ..clock import iso, now_unix, parse_iso
from ..db import Database
from ..models import Event, datetime_from_unix

log = logging.getLogger(__name__)

_LIMIT_MIN = 1
_LIMIT_MAX = 200

#: Severities always present in stats buckets so the UI can render stable keys.
_SEVERITIES: tuple[str, ...] = ("info", "low", "medium", "high", "critical")

_INSERT_SQL = """
INSERT INTO events (
  id, kind, type, severity, state, title, description,
  camera_id, camera_name, rule_id, rule_name,
  zone_names_json, confidence, track_ids_json, payload_json,
  snapshot_path, dry_run, started_at, ended_at, ack_at, ack_by, closed_at
) VALUES (
  ?, ?, ?, ?, ?, ?, ?,
  ?, ?, ?, ?,
  ?, ?, ?, ?,
  ?, ?, ?, ?, ?, NULL, ?
)
"""

_UPDATE_SQL = """
UPDATE events SET
  kind = ?, type = ?, severity = ?, state = ?, title = ?, description = ?,
  camera_id = ?, camera_name = ?, rule_id = ?, rule_name = ?,
  zone_names_json = ?, confidence = ?, track_ids_json = ?, payload_json = ?,
  snapshot_path = ?, dry_run = ?, started_at = ?, ended_at = ?, ack_at = ?,
  closed_at = ?
WHERE id = ?
"""


# --------------------------------------------------------------------------
# Cursor helpers
# --------------------------------------------------------------------------


def _encode_cursor(started_at: float, event_id: str) -> str:
    """Encode a keyset position as opaque url-safe base64 (unpadded)."""
    raw = f"{started_at!r}|{event_id}".encode()
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str) -> tuple[float, str]:
    """Decode a cursor into ``(started_at, event_id)``.

    Raises ``ValueError`` on malformed input so the API layer can answer 400.
    """
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        started_raw, event_id = raw.split("|", 1)
        return float(started_raw), event_id
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise ValueError(f"invalid pagination cursor: {cursor!r}") from exc


def _as_unix(value: Any) -> float:
    """Accept unix seconds (int/float/numeric str) or an RFC 3339 string."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        return parse_iso(text).timestamp()


# --------------------------------------------------------------------------
# Row mapping
# --------------------------------------------------------------------------


def _row_to_event(row: Any) -> Event:
    """Build an ``Event`` from an ``events`` table row."""
    return Event(
        id=row["id"],
        kind=row["kind"],
        type=row["type"],
        severity=row["severity"],
        state=row["state"],
        title=row["title"],
        description=row["description"],
        camera_id=row["camera_id"] or "",
        camera_name=row["camera_name"] or "",
        rule_id=row["rule_id"] or "",
        rule_name=row["rule_name"] or "",
        zone_names=Database.loads(row["zone_names_json"], []),
        confidence=row["confidence"],
        track_ids=Database.loads(row["track_ids_json"], []),
        payload=Database.loads(row["payload_json"], {}),
        snapshot_path=row["snapshot_path"],
        dry_run=bool(row["dry_run"]),
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        ack_at=row["ack_at"],
        closed_at=row["closed_at"],
    )


def _event_row(event: Event) -> list[Any]:
    """Flatten an ``Event`` into positional values matching the INSERT column list."""
    return [
        event.id,
        event.kind,
        event.type,
        event.severity,
        event.state,
        event.title,
        event.description,
        event.camera_id,
        event.camera_name,
        event.rule_id,
        event.rule_name,
        Database.dumps(event.zone_names),
        event.confidence,
        Database.dumps(event.track_ids),
        Database.dumps(event.payload),
        event.snapshot_path,
        int(event.dry_run),
        event.started_at,
        event.ended_at,
        event.ack_at,
        event.closed_at,
    ]


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------


class EventStore:
    """CRUD + query + stats for events, backed by a shared ``Database``."""

    def __init__(self, db: Database) -> None:
        self._db = db

    # -- writes ---------------------------------------------------------------

    def create(self, event: Event) -> Event:
        """Insert a new event row and return the stored event."""
        self._db.execute(_INSERT_SQL, _event_row(event))
        log.debug("event %s created (%s/%s)", event.id, event.type, event.severity)
        return self.get(event.id) or event

    def update(self, event: Event) -> None:
        """Full-row update by id. Raises ``KeyError`` when the event is gone."""
        if self.get(event.id) is None:
            raise KeyError(f"event {event.id} does not exist")
        values = _event_row(event)
        self._db.execute(_UPDATE_SQL, values[1:] + [event.id])

    def update_fields(self, event_id: str, fields: dict) -> Event | None:
        """Targeted column update by id (no full-row rewrite).

        Background workers mutate one aspect of an event (escalation severity,
        merged track ids) from an earlier snapshot; a full-row ``update()``
        would resurrect stale lifecycle columns if a concurrent API ack/close/
        resolve ran in between. Only whitelisted columns may be
        written; returns the fresh event, or ``None`` when it is gone.
        """
        allowed = {
            "severity": "severity",
            "payload": "payload_json",
            "track_ids": "track_ids_json",
            "zone_names": "zone_names_json",
            "snapshot_path": "snapshot_path",
        }
        sets: list[str] = []
        params: list = []
        for key, value in fields.items():
            column = allowed.get(key)
            if column is None:
                raise ValueError(f"update_fields: column {key!r} not targeted")
            if isinstance(value, (dict, list)):
                params.append(json.dumps(value, separators=(",", ":")))
            else:
                params.append(value)
            sets.append(f"{column} = ?")
        if not sets:
            return self.get(event_id)
        params.append(event_id)
        self._db.execute(f"UPDATE events SET {', '.join(sets)} WHERE id = ?", params)
        return self.get(event_id)

    def end(self, event_id: str, ended_at: float) -> Event | None:
        """Stamp ``ended_at`` only when currently NULL; returns the updated event."""
        if self.get(event_id) is None:
            return None
        self._db.execute(
            "UPDATE events SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
            (float(ended_at), event_id),
        )
        return self.get(event_id)

    def ack(self, event_id: str) -> Event | None:
        """Move an open event to ``acked`` and stamp ``ack_at``.

        Idempotent: acknowledging an already-acked (or closed) event keeps the
        original timestamps and state. Returns None when the id is unknown.
        """
        event = self.get(event_id)
        if event is None:
            return None
        if event.state != "open":
            return event
        self._db.execute(
            "UPDATE events SET state = 'acked', ack_at = ? WHERE id = ?",
            (now_unix(), event_id),
        )
        log.debug("event %s acknowledged", event_id)
        return self.get(event_id)

    def close(self, event_id: str) -> Event | None:
        """Move an event to ``closed`` and stamp ``closed_at``.

        Idempotent. ``ended_at`` is backfilled when still NULL so closed events
        always carry an end timestamp. Returns None when the id is unknown.
        """
        event = self.get(event_id)
        if event is None:
            return None
        if event.state == "closed":
            return event
        now = now_unix()
        self._db.execute(
            "UPDATE events SET state = 'closed', closed_at = ?, "
            "ended_at = COALESCE(ended_at, ?) WHERE id = ?",
            (now, now, event_id),
        )
        log.debug("event %s closed", event_id)
        return self.get(event_id)

    def resolve(self, event_id: str, at: float | None = None) -> Event | None:
        """Move an open event to ``resolved`` (auto-resolve, terminal).

        Applies to ``open`` events only: ``acked``/``closed``/``resolved``
        events are returned unchanged (idempotent no-op). ``ended_at`` is
        backfilled when still NULL and ``closed_at`` is stamped with ``at``
        (default now). Returns None when the id is unknown. Publishing the
        ``event.updated`` message is the caller's job (same as ack/close).
        """
        event = self.get(event_id)
        if event is None:
            return None
        stamp = float(at) if at is not None else now_unix()
        self._db.execute(
            "UPDATE events SET state = 'resolved', closed_at = ?, "
            "ended_at = COALESCE(ended_at, ?) WHERE id = ? AND state = 'open'",
            (stamp, stamp, event_id),
        )
        log.debug("event %s resolved", event_id)
        return self.get(event_id)

    # -- batch ops -------------------------------------------------------------

    def _apply_many(self, ids: Any, op) -> dict[str, Any]:
        """Apply ``op`` per id, collecting independent results.

        One bad id never aborts the batch: unknown ids (or per-id errors) land
        in ``failed`` as ``{"id", "error"}``; every successfully processed id
        (state change *or* idempotent no-op) counts toward ``updated`` and its
        event is returned in ``events``.
        """
        updated = 0
        failed: list[dict[str, str]] = []
        events: list[Event] = []
        for event_id in list(ids):
            try:
                event = op(event_id)
            except Exception as exc:  # per-id isolation
                failed.append({"id": str(event_id), "error": str(exc)})
                continue
            if event is None:
                failed.append({"id": str(event_id), "error": "event not found"})
                continue
            updated += 1
            events.append(event)
        return {"updated": updated, "failed": failed, "events": events}

    def ack_many(self, ids: Any) -> dict[str, Any]:
        """Ack many events; see :meth:`_apply_many` for the result shape."""
        return self._apply_many(ids, self.ack)

    def close_many(self, ids: Any) -> dict[str, Any]:
        """Close many events; see :meth:`_apply_many` for the result shape."""
        return self._apply_many(ids, self.close)

    def resolve_many(self, ids: Any) -> dict[str, Any]:
        """Resolve many events; see :meth:`_apply_many` for the result shape."""
        return self._apply_many(ids, self.resolve)

    def purge(
        self,
        older_than_ts: float,
        camera_id: str | None = None,
        batch: int = 500,
    ) -> tuple[int, list[str]]:
        """Delete events older than ``older_than_ts`` in batches.

        Deletes rows with ``started_at < older_than_ts`` (optionally scoped to
        one ``camera_id``), ``batch`` rows per DELETE so a huge backlog cannot
        hold the write lock for long. Returns ``(deleted_count, deleted_ids)``
        so the caller can remove evidence files/clips for the purged events.
        """
        older_than_ts = float(older_than_ts)
        batch = max(1, int(batch))
        total = 0
        deleted_ids: list[str] = []
        while True:
            select = "SELECT id FROM events WHERE started_at < ?"
            params: list[Any] = [older_than_ts]
            if camera_id:
                select += " AND camera_id = ?"
                params.append(camera_id)
            select += " ORDER BY started_at ASC LIMIT ?"
            params.append(batch)
            rows = self._db.query(select, params)
            if not rows:
                break
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(ids))
            self._db.execute(f"DELETE FROM events WHERE id IN ({placeholders})", ids)
            total += len(ids)
            deleted_ids.extend(ids)
            if len(ids) < batch:
                break
        if total:
            log.info("purged %d event(s) older than %s", total, older_than_ts)
        return total, deleted_ids

    def delete_ids(self, event_ids: Any, batch: int = 500) -> int:
        """Delete events by id in batches; returns the number of rows deleted."""
        ids = [str(event_id) for event_id in dict.fromkeys(event_ids)]
        if not ids:
            return 0
        batch = max(1, int(batch))
        total = 0
        for start in range(0, len(ids), batch):
            chunk = ids[start : start + batch]
            placeholders = ",".join("?" * len(chunk))
            self._db.execute(f"DELETE FROM events WHERE id IN ({placeholders})", chunk)
            total += len(chunk)
        return total

    def delete_all(self, camera_id: str | None = None) -> tuple[int, list[str]]:
        """Delete every event (optionally for one camera); returns ``(count, ids)``."""
        if camera_id:
            rows = self._db.query(
                "SELECT id FROM events WHERE camera_id = ? ORDER BY started_at ASC", (camera_id,)
            )
        else:
            rows = self._db.query("SELECT id FROM events ORDER BY started_at ASC")
        ids = [row["id"] for row in rows]
        if not ids:
            return 0, []
        if camera_id:
            self._db.execute("DELETE FROM events WHERE camera_id = ?", (camera_id,))
        else:
            self._db.execute("DELETE FROM events")
        if ids:
            log.info("purged %d event(s) for camera %s", len(ids), camera_id or "*")
        return len(ids), ids

    def delete_for_camera(self, camera_id: str) -> list[str]:
        """Delete every event belonging to a camera; returns the deleted ids."""
        rows = self._db.query(
            "SELECT id FROM events WHERE camera_id = ? ORDER BY started_at ASC", (camera_id,)
        )
        ids = [row["id"] for row in rows]
        self._db.execute("DELETE FROM events WHERE camera_id = ?", (camera_id,))
        return ids

    def count(self, camera_id: str | None = None, state: str | None = None) -> int:
        """Number of events, optionally filtered by camera and/or state."""
        where: list[str] = []
        params: list[Any] = []
        if camera_id:
            where.append("camera_id = ?")
            params.append(str(camera_id))
        if state:
            where.append("state = ?")
            params.append(str(state))
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        row = self._db.query_one(f"SELECT COUNT(*) AS n FROM events{clause}", params)
        return int(row["n"]) if row is not None else 0

    def ids_for_camera(self, camera_id: str) -> list[str]:
        """All event ids belonging to one camera (oldest first)."""
        rows = self._db.query(
            "SELECT id FROM events WHERE camera_id = ? ORDER BY started_at ASC", (camera_id,)
        )
        return [row["id"] for row in rows]

    def oldest_started_at(self, camera_id: str | None = None) -> float | None:
        """Earliest ``started_at`` across events (optionally one camera), or None."""
        if camera_id:
            row = self._db.query_one(
                "SELECT MIN(started_at) AS ts FROM events WHERE camera_id = ?", (camera_id,)
            )
        else:
            row = self._db.query_one("SELECT MIN(started_at) AS ts FROM events")
        if row is None or row["ts"] is None:
            return None
        return float(row["ts"])

    # -- reads ----------------------------------------------------------------

    def get(self, event_id: str) -> Event | None:
        """Return one event by id, or None."""
        row = self._db.query_one("SELECT * FROM events WHERE id = ?", (event_id,))
        return _row_to_event(row) if row is not None else None

    def query(
        self,
        camera_id: str | None = None,
        rule_id: str | None = None,
        severity: str | None = None,
        state: str | None = None,
        kind: str | None = None,
        since: float | str | None = None,
        until: float | str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[Event], str | None]:
        """Filtered, newest-first query with keyset pagination.

        Ordering is ``started_at DESC, id DESC``; ``cursor`` is the opaque
        token returned as ``next_cursor``. ``severity`` and ``state`` accept a
        single value or a comma-separated list (``"high,critical"``,
        ``"open,resolved"``). ``since``/``until`` accept unix seconds or
        RFC 3339 strings (inclusive). ``limit`` is clamped to 1..200. Raises
        ``ValueError`` on a malformed cursor.
        """
        limit = max(_LIMIT_MIN, min(int(limit), _LIMIT_MAX))
        where: list[str] = []
        params: list[Any] = []

        if camera_id:
            where.append("camera_id = ?")
            params.append(camera_id)
        if rule_id:
            where.append("rule_id = ?")
            params.append(rule_id)
        if severity:
            severities = [s.strip() for s in str(severity).split(",") if s.strip()]
            if severities:
                placeholders = ",".join("?" * len(severities))
                where.append(f"severity IN ({placeholders})")
                params.extend(severities)
        if state:
            states = [s.strip() for s in str(state).split(",") if s.strip()]
            if states:
                placeholders = ",".join("?" * len(states))
                where.append(f"state IN ({placeholders})")
                params.extend(states)
        if kind:
            where.append("kind = ?")
            params.append(kind)
        if since is not None:
            where.append("started_at >= ?")
            params.append(_as_unix(since))
        if until is not None:
            where.append("started_at <= ?")
            params.append(_as_unix(until))
        if cursor:
            cursor_started, cursor_id = _decode_cursor(cursor)
            where.append("(started_at < ? OR (started_at = ? AND id < ?))")
            params.extend([cursor_started, cursor_started, cursor_id])

        clause = (" WHERE " + " AND ".join(where)) if where else ""
        sql = "SELECT * FROM events" + clause + " ORDER BY started_at DESC, id DESC LIMIT ?"
        rows = self._db.query(sql, [*params, limit + 1])

        has_more = len(rows) > limit
        events = [_row_to_event(row) for row in rows[:limit]]
        next_cursor = None
        if has_more and events:
            last = events[-1]
            next_cursor = _encode_cursor(last.started_at, last.id)
        return events, next_cursor

    def count_open(self) -> int:
        """Number of events currently in the ``open`` state."""
        row = self._db.query_one("SELECT COUNT(*) AS n FROM events WHERE state = 'open'")
        return int(row["n"]) if row is not None else 0

    def stats(self, hours: int = 24) -> dict[str, Any]:
        """Aggregates for ``GET /events/stats``.

        Returns ``{"hours", "buckets", "total", "by_camera"}`` where buckets
        tile the trailing ``hours`` window oldest-first. The bucket count is
        ``min(hours, 24)`` and ``bucket_seconds = max(hours*3600 // 24, 3600)``,
        so 24h yields hourly buckets and 7d yields 24 buckets of 7h. The
        ``by_camera`` list is the top 10 cameras by event count.
        """
        hours = max(1, int(hours))
        bucket_seconds = max(hours * 3600 // 24, 3600)
        bucket_count = min(hours, 24)
        now = now_unix()
        window_start = now - bucket_count * bucket_seconds

        buckets: list[dict[str, Any]] = []
        for index in range(bucket_count):
            end = now - (bucket_count - 1 - index) * bucket_seconds
            start = end - bucket_seconds
            buckets.append(
                {
                    "from": iso(datetime_from_unix(start)),
                    "to": iso(datetime_from_unix(end)),
                    "total": 0,
                    "by_severity": {severity: 0 for severity in _SEVERITIES},
                }
            )

        rows = self._db.query(
            "SELECT camera_id, camera_name, severity, started_at FROM events "
            "WHERE started_at >= ? ORDER BY started_at ASC",
            (window_start,),
        )

        by_camera: dict[tuple[str, str], int] = {}
        for row in rows:
            index = int((row["started_at"] - window_start) // bucket_seconds)
            index = min(max(index, 0), bucket_count - 1)
            bucket = buckets[index]
            bucket["total"] += 1
            severity = row["severity"]
            if severity in bucket["by_severity"]:
                bucket["by_severity"][severity] += 1
            key = (row["camera_id"] or "", row["camera_name"] or "")
            by_camera[key] = by_camera.get(key, 0) + 1

        camera_items = sorted(by_camera.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        return {
            "hours": hours,
            "buckets": buckets,
            "total": len(rows),
            "by_camera": [
                {"camera_id": camera_id, "camera_name": camera_name, "count": count}
                for (camera_id, camera_name), count in camera_items
            ],
        }
