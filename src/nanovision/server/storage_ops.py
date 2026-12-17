"""Storage usage, runtime cleanup rules, cleanup and sweep operations.

Shared backend logic behind ``/storage/*`` (``server/api_storage.py``), the
runtime retention worker in ``server/app.py`` and the camera-delete cascade in
``server/api_cameras.py``.

Everything here is synchronous and blocking (SQLite + filesystem walks); async
handlers must run these functions in a worker thread (``anyio.to_thread``).
Per-target failures during cleanup/sweep are contained and logged so one bad
file or row never aborts the whole operation.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import time
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nanovision.clock import iso, parse_iso
from nanovision.db import Database

log = logging.getLogger(__name__)

#: Settings table key holding the runtime storage rules document.
STORAGE_RULES_KEY = "storage_rules_v1"

#: Targets accepted by ``POST /storage/cleanup``.
VALID_CLEANUP_TARGETS: tuple[str, ...] = (
    "events",
    "reid",
    "metrics",
    "logs",
    "orphans",
    "vacuum",
)

#: Canonical storage-rules field order (matches the API contract).
RULE_FIELDS: tuple[str, ...] = (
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
)

_DAY_FIELDS = frozenset(
    {
        "event_keep_days",
        "reid_keep_days",
        "metrics_keep_days",
        "logs_keep_days",
    }
)
_MB_FIELDS = frozenset(
    {
        "event_max_mb",
        "reid_max_mb",
        "metrics_max_mb",
        "logs_max_mb",
        "global_max_mb",
    }
)
_DAY_MAX = 3650
_MB_MAX = 1048576.0
_SWEEP_INTERVAL_MIN = 60
_SWEEP_INTERVAL_MAX = 86400
#: Rough per-row byte estimate used by the metrics size cap.
METRICS_ROW_BYTES_ESTIMATE = 64

#: Active log file that cleanup/sweep must never delete.
ACTIVE_LOG_NAME = "server.log"

#: Default runtime rules.
DEFAULT_RULES: dict[str, Any] = {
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
}

DELETED_KEYS: tuple[str, ...] = (
    "events",
    "evidence_files",
    "clips",
    "reid_tracks",
    "reid_searches",
    "reid_crops",
    "metrics_rows",
    "log_files",
    "orphan_files",
)

_SWEEP_TARGETS: tuple[str, ...] = ("events", "reid", "metrics", "logs")


class StorageValidationError(ValueError):
    """Raised for invalid storage-rules / cleanup / sweep request shapes."""


# ---------------------------------------------------------------------------
# Settings table helpers (small local copy so app.py can import this module)
# ---------------------------------------------------------------------------


def _settings_get(db: Database, key: str) -> Any:
    row = db.query_one("SELECT value_json FROM settings WHERE key = ?", (key,))
    if row is None:
        return None
    return db.loads(row["value_json"])


def _settings_set(db: Database, key: str, value: Any) -> None:
    db.execute(
        "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, "
        "updated_at = excluded.updated_at",
        (key, db.dumps(value), iso()),
    )


def _settings_delete(db: Database, key: str) -> None:
    db.execute("DELETE FROM settings WHERE key = ?", (key,))


# ---------------------------------------------------------------------------
# Storage rules
# ---------------------------------------------------------------------------


def _ordered_rules(values: dict[str, Any]) -> dict[str, Any]:
    """Return rules in canonical key order with ``updated_at`` last."""
    out = {field: values[field] for field in RULE_FIELDS if field in values}
    out["updated_at"] = values.get("updated_at")
    return out


def _validate_rule_value(field: str, value: Any) -> None:
    """Validate one storage-rules field; raises StorageValidationError."""
    if field == "enabled":
        if not isinstance(value, bool):
            raise StorageValidationError("enabled must be a boolean")
        return
    if field in _DAY_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise StorageValidationError(f"{field} must be an integer between 0 and {_DAY_MAX}")
        if not 0 <= value <= _DAY_MAX:
            raise StorageValidationError(f"{field} must be between 0 and {_DAY_MAX}")
        return
    if field in _MB_FIELDS:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise StorageValidationError(
                f"{field} must be a number between 0 and {int(_MB_MAX)}"
            )
        number = float(value)
        if not math.isfinite(number) or not 0 <= number <= _MB_MAX:
            raise StorageValidationError(
                f"{field} must be between 0 and {int(_MB_MAX)}"
            )
        return
    if field == "sweep_interval_seconds":
        if isinstance(value, bool) or not isinstance(value, int):
            raise StorageValidationError(
                f"sweep_interval_seconds must be an integer between "
                f"{_SWEEP_INTERVAL_MIN} and {_SWEEP_INTERVAL_MAX}"
            )
        if not _SWEEP_INTERVAL_MIN <= value <= _SWEEP_INTERVAL_MAX:
            raise StorageValidationError(
                f"sweep_interval_seconds must be between "
                f"{_SWEEP_INTERVAL_MIN} and {_SWEEP_INTERVAL_MAX}"
            )
        return
    raise StorageValidationError(f"unknown storage rule field: {field!r}")


def load_rules(db: Database) -> dict[str, Any]:
    """Load stored storage rules, applying defaults for missing/invalid keys."""
    values: dict[str, Any] = dict(DEFAULT_RULES)
    values["updated_at"] = None
    raw = _settings_get(db, STORAGE_RULES_KEY)
    if isinstance(raw, dict):
        for field in RULE_FIELDS:
            if field not in raw:
                continue
            try:
                _validate_rule_value(field, raw[field])
            except StorageValidationError:
                log.warning(
                    "storage rules: ignoring invalid stored field %s=%r; using default",
                    field,
                    raw[field],
                )
                continue
            values[field] = raw[field]
        if isinstance(raw.get("updated_at"), str):
            values["updated_at"] = raw["updated_at"]
    return _ordered_rules(values)


def save_rules(db: Database, patch: dict[str, Any]) -> dict[str, Any]:
    """Validate + merge a partial storage-rules patch and persist it.

    Accepts partial keys; unknown keys and invalid types/ranges raise
    :class:`StorageValidationError`. The server-managed ``updated_at`` is set
    to the current RFC 3339 time.
    """
    if not isinstance(patch, dict):
        raise StorageValidationError("storage rules payload must be an object")
    unknown = [key for key in patch if key not in RULE_FIELDS]
    if unknown:
        raise StorageValidationError("unknown storage rule field(s): " + ", ".join(sorted(unknown)))
    current = load_rules(db)
    for field, value in patch.items():
        _validate_rule_value(field, value)
        current[field] = value
    current["updated_at"] = iso()
    ordered = _ordered_rules(current)
    _settings_set(db, STORAGE_RULES_KEY, ordered)
    return ordered


def wake_retention_worker(state: Any) -> None:
    """Wake the runtime retention worker after a rules change (best effort)."""
    event = getattr(state, "storage_wake_event", None)
    if event is not None:
        setter = getattr(event, "set", None)
        if callable(setter):
            try:
                setter()
                return
            except Exception:
                log.exception("storage: waking retention worker failed")
    callback = getattr(state, "storage_wake", None)
    if callable(callback):
        try:
            callback()
        except Exception:
            log.exception("storage: wake callback failed")


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def _iter_regular_files(root: Path, *, recursive: bool = True) -> Iterator[Path]:
    """Yield regular files under ``root`` (symlinks never followed)."""
    stack = [Path(root)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            yield Path(entry.path)
                    except OSError:
                        continue
        except OSError:
            continue


def _safe_stat(path: Path) -> tuple[int, float] | None:
    """Return ``(size, mtime)`` for an existing regular file, else None."""
    try:
        if not path.is_file():
            return None
        stat = path.stat()
        return int(stat.st_size), float(stat.st_mtime)
    except OSError:
        return None


def _dir_size(path: Path, skip: Path | None = None) -> int:
    """Sum file sizes under ``path``; missing/unreadable dirs yield 0."""
    skip_real = os.path.realpath(skip) if skip is not None else None
    total = 0
    stack = [str(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if skip_real and os.path.realpath(entry.path) == skip_real:
                                continue
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return int(total)


def _scan_files(root: Path) -> list[tuple[Path, int, float]]:
    """List ``(path, size, mtime)`` for regular files under ``root``."""
    out: list[tuple[Path, int, float]] = []
    for path in _iter_regular_files(root):
        info = _safe_stat(path)
        if info is None:
            continue
        out.append((path, info[0], info[1]))
    return out


def _db_size(db_path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        try:
            total += Path(str(db_path) + suffix).stat().st_size
        except OSError:
            continue
    return total


def _free_bytes(path: Path) -> int:
    probe = Path(path)
    while True:
        try:
            return int(shutil.disk_usage(probe).free)
        except OSError:
            parent = probe.parent
            if parent == probe:
                return 0
            probe = parent


def _mb_to_bytes(value: Any) -> float:
    """Convert a rules MB value to bytes (0 stays 0)."""
    return float(value) * 1024.0 * 1024.0


def _safe_ts(value: Any) -> str | None:
    """Format a unix timestamp as RFC 3339; None/0-ish missing -> None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return iso(datetime.fromtimestamp(number, tz=UTC))


def _parse_unix_or_iso(value: Any) -> float:
    """Parse unix seconds or an RFC 3339 string into a float timestamp."""
    if isinstance(value, bool):
        raise StorageValidationError("before must be unix seconds or an RFC 3339 timestamp")
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            raise StorageValidationError("before must be a finite timestamp")
        return number
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise StorageValidationError("before must be unix seconds or an RFC 3339 timestamp")
        try:
            number = float(text)
            if not math.isfinite(number):
                raise ValueError
            return number
        except ValueError:
            pass
        try:
            return parse_iso(text).timestamp()
        except Exception as exc:
            raise StorageValidationError(
                f"invalid before timestamp: {value!r}"
            ) from exc
    raise StorageValidationError("before must be unix seconds or an RFC 3339 timestamp")


def _resolve_crop_path(settings: Any, crop_path: Any) -> Path | None:
    """Resolve a stored data-dir-relative crop path, refusing path escapes."""
    if not isinstance(crop_path, str) or not crop_path.strip():
        return None
    base = Path(settings.data_dir).resolve()
    raw = Path(crop_path)
    full = raw.resolve() if raw.is_absolute() else (base / raw).resolve()
    try:
        full.relative_to(base)
    except ValueError:
        return None
    return full


# ---------------------------------------------------------------------------
# Event-file helpers
# ---------------------------------------------------------------------------


def _scan_event_files(settings: Any) -> dict[str, tuple[list[tuple[Path, int]], list[tuple[Path, int]]]]:
    """Map event id -> (evidence entries, clip entries) by exact filename key.

    Evidence files live at ``evidence_dir/{event_id}.jpg`` and clips at
    ``clips_dir/{event_id}.{mp4,avi}``. Only direct children of those two
    folders participate; unrelated/orphan files are handled by the ``orphans``
    target instead.
    """
    mapping: dict[str, tuple[list[tuple[Path, int]], list[tuple[Path, int]]]] = {}

    def bucket(event_id: str) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
        found = mapping.get(event_id)
        if found is None:
            found = ([], [])
            mapping[event_id] = found
        return found

    for path in _iter_regular_files(settings.evidence_dir, recursive=False):
        name = path.name
        if not name.endswith(".jpg"):
            continue
        event_id = name[:-4]
        if not event_id:
            continue
        info = _safe_stat(path)
        if info is None:
            continue
        bucket(event_id)[0].append((path, info[0]))

    for path in _iter_regular_files(settings.clips_dir, recursive=False):
        suffix = path.suffix.lower()
        if suffix not in (".mp4", ".avi"):
            continue
        event_id = path.stem
        if not event_id:
            continue
        info = _safe_stat(path)
        if info is None:
            continue
        bucket(event_id)[1].append((path, info[0]))
    return mapping


def _entries_totals(
    mapping: dict[str, tuple[list[tuple[Path, int]], list[tuple[Path, int]]]],
    event_ids: Iterable[str],
) -> tuple[int, int, int]:
    """Count existing evidence files, clip files and their bytes for event ids."""
    evidence = clips = freed = 0
    for event_id in event_ids:
        found = mapping.get(str(event_id))
        if found is None:
            continue
        for _path, size in found[0]:
            evidence += 1
            freed += size
        for _path, size in found[1]:
            clips += 1
            freed += size
    return evidence, clips, freed


def _delete_event_entries(
    mapping: dict[str, tuple[list[tuple[Path, int]], list[tuple[Path, int]]]],
    event_ids: Iterable[str],
) -> tuple[int, int, int]:
    """Unlink evidence/clip files for event ids; returns (evidence, clips, bytes)."""
    evidence = clips = freed = 0
    for event_id in event_ids:
        found = mapping.get(str(event_id))
        if found is None:
            continue
        for path, size in found[0]:
            try:
                if path.is_file():
                    path.unlink()
                    evidence += 1
                    freed += size
            except FileNotFoundError:
                continue
            except OSError:
                log.exception("storage: could not delete evidence %s", path)
        for path, size in found[1]:
            try:
                if path.is_file():
                    path.unlink()
                    clips += 1
                    freed += size
            except FileNotFoundError:
                continue
            except OSError:
                log.exception("storage: could not delete clip %s", path)
    return evidence, clips, freed


# ---------------------------------------------------------------------------
# Database fallbacks (used when a store object is unavailable)
# ---------------------------------------------------------------------------


def _scalar_count(db: Database, sql: str, params: tuple | list = ()) -> int:
    row = db.query_one(sql, params)
    if row is None:
        return 0
    value = row[0]
    return int(value) if value is not None else 0


def _delete_ids_sql(db: Database, table: str, ids: list[str], batch: int = 500) -> int:
    total = 0
    for start in range(0, len(ids), batch):
        chunk = ids[start : start + batch]
        placeholders = ",".join("?" * len(chunk))
        db.execute(f"DELETE FROM {table} WHERE id IN ({placeholders})", chunk)
        total += len(chunk)
    return total


def _event_ids_for_delete(
    db: Database, *, before_ts: float | None, camera_id: str | None, all_scope: bool
) -> list[str]:
    where: list[str] = []
    params: list[Any] = []
    if not all_scope and before_ts is not None:
        where.append("started_at < ?")
        params.append(float(before_ts))
    if camera_id:
        where.append("camera_id = ?")
        params.append(str(camera_id))
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    rows = db.query(f"SELECT id FROM events{clause} ORDER BY started_at ASC", params)
    return [row["id"] for row in rows]


def _metrics_count_rows_db(db: Database, camera_id: str | None = None) -> int:
    if camera_id:
        return _scalar_count(
            db, "SELECT COUNT(*) FROM metrics WHERE camera_id = ?", (str(camera_id),)
        ) + _scalar_count(
            db, "SELECT COUNT(*) FROM metrics_1m WHERE camera_id = ?", (str(camera_id),)
        )
    return _scalar_count(db, "SELECT COUNT(*) FROM metrics") + _scalar_count(
        db, "SELECT COUNT(*) FROM metrics_1m"
    )


def _metrics_count_older_db(
    db: Database, cutoff: float, camera_id: str | None = None
) -> int:
    raw_sql = "SELECT COUNT(*) FROM metrics WHERE ts < ?"
    roll_sql = "SELECT COUNT(*) FROM metrics_1m WHERE bucket < ?"
    raw_params: list[Any] = [float(cutoff)]
    roll_params: list[Any] = [int(cutoff)]
    if camera_id:
        raw_sql += " AND camera_id = ?"
        roll_sql += " AND camera_id = ?"
        raw_params.append(str(camera_id))
        roll_params.append(str(camera_id))
    return _scalar_count(db, raw_sql, raw_params) + _scalar_count(db, roll_sql, roll_params)


def _metrics_delete_older_db(
    db: Database, cutoff: float, camera_id: str | None = None
) -> int:
    count = _metrics_count_older_db(db, cutoff, camera_id)
    if not count:
        return 0
    raw_where = "ts < ?"
    roll_where = "bucket < ?"
    raw_params: list[Any] = [float(cutoff)]
    roll_params: list[Any] = [int(cutoff)]
    if camera_id:
        raw_where += " AND camera_id = ?"
        roll_where += " AND camera_id = ?"
        raw_params.append(str(camera_id))
        roll_params.append(str(camera_id))
    db.execute(f"DELETE FROM metrics WHERE {raw_where}", raw_params)
    db.execute(f"DELETE FROM metrics_1m WHERE {roll_where}", roll_params)
    return count


def _metrics_delete_all_db(db: Database, camera_id: str | None = None) -> int:
    count = _metrics_count_rows_db(db, camera_id)
    if camera_id:
        db.execute("DELETE FROM metrics WHERE camera_id = ?", (str(camera_id),))
        db.execute("DELETE FROM metrics_1m WHERE camera_id = ?", (str(camera_id),))
    else:
        db.execute("DELETE FROM metrics")
        db.execute("DELETE FROM metrics_1m")
    return count


def _metrics_delete_oldest_db(
    db: Database, limit: int, camera_id: str | None = None
) -> int:
    limit = max(0, int(limit))
    if limit == 0:
        return 0
    if camera_id:
        sql = (
            "SELECT 'raw' AS kind, id AS ref, ts AS t FROM metrics WHERE camera_id = ? "
            "UNION ALL "
            "SELECT '1m' AS kind, rowid AS ref, bucket AS t FROM metrics_1m "
            "WHERE camera_id = ? ORDER BY t ASC LIMIT ?"
        )
        params: list[Any] = [str(camera_id), str(camera_id), limit]
    else:
        sql = (
            "SELECT 'raw' AS kind, id AS ref, ts AS t FROM metrics "
            "UNION ALL "
            "SELECT '1m' AS kind, rowid AS ref, bucket AS t FROM metrics_1m "
            "ORDER BY t ASC LIMIT ?"
        )
        params = [limit]
    rows = db.query(sql, params)
    raw_ids = [row["ref"] for row in rows if row["kind"] == "raw"]
    rollup_ids = [row["ref"] for row in rows if row["kind"] == "1m"]
    if raw_ids:
        placeholders = ",".join("?" * len(raw_ids))
        db.execute(f"DELETE FROM metrics WHERE id IN ({placeholders})", raw_ids)
    if rollup_ids:
        placeholders = ",".join("?" * len(rollup_ids))
        db.execute(f"DELETE FROM metrics_1m WHERE rowid IN ({placeholders})", rollup_ids)
    return len(raw_ids) + len(rollup_ids)


# ---------------------------------------------------------------------------
# Shared store-backed operations
# ---------------------------------------------------------------------------


def _flush_stores(state: Any) -> None:
    """Flush buffered ReID/metric rows so counts and deletes see live data."""
    for attr in ("reid_store", "metric_store"):
        store = getattr(state, attr, None)
        flush = getattr(store, "flush", None)
        if callable(flush):
            try:
                flush()
            except Exception:
                log.exception("storage: %s.flush failed", attr)


def _ensure_camera_exists(state: Any, camera_id: str) -> None:
    registry = getattr(state, "registry", None)
    if registry is not None:
        getter = getattr(registry, "get", None)
        if callable(getter):
            if getter(camera_id) is None:
                raise KeyError(f"camera {camera_id!r} not found")
            return
    db = getattr(state, "db", None)
    if db is not None:
        row = db.query_one("SELECT id FROM cameras WHERE id = ?", (camera_id,))
        if row is None:
            raise KeyError(f"camera {camera_id!r} not found")


def _empty_deleted() -> dict[str, int]:
    return {key: 0 for key in DELETED_KEYS}


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


def storage_usage(settings: Any, state: Any, camera_id: str | None = None) -> dict[str, Any]:
    """Build the ``GET /storage/usage`` response (global + optional camera).

    Top-level ``bytes``/``counts``/``oldest`` always describe global usage;
    when ``camera_id`` is provided a ``camera`` object carries the same
    camera-scoped counts/bytes impact used by the delete/cleanup dialogs.
    Raises ``KeyError`` when ``camera_id`` is unknown.
    """
    db = getattr(state, "db", None)
    if db is None:
        raise RuntimeError("database is not initialized")
    camera_id = camera_id or None
    if camera_id is not None:
        _ensure_camera_exists(state, camera_id)
    _flush_stores(state)

    evidence_bytes = _dir_size(settings.evidence_dir)
    clips_bytes = _dir_size(settings.clips_dir)
    reid_bytes = _dir_size(Path(settings.data_dir) / "reid")
    logs_bytes = _dir_size(settings.logs_dir)
    data_files_bytes = evidence_bytes + clips_bytes + reid_bytes + logs_bytes

    bytes_block = {
        "db_bytes": _db_size(Path(settings.db_path)),
        "evidence_bytes": evidence_bytes,
        "clips_bytes": clips_bytes,
        "reid_bytes": reid_bytes,
        "logs_bytes": logs_bytes,
        "models_bytes": _dir_size(settings.models_dir),
        "snapshots_bytes": _dir_size(settings.snapshots_dir, skip=settings.evidence_dir),
        "data_files_bytes": data_files_bytes,
        "free_bytes": _free_bytes(settings.data_dir),
    }

    log_entries = _scan_files(settings.logs_dir)
    clip_entries = _scan_files(settings.clips_dir)
    event_started = db.query_one("SELECT MIN(started_at) AS ts FROM events")
    reid_first = db.query_one("SELECT MIN(ts) AS ts FROM reid_tracks")
    metrics_raw = db.query_one("SELECT MIN(ts) AS ts FROM metrics")
    metrics_roll = db.query_one("SELECT MIN(bucket) AS ts FROM metrics_1m")
    metric_oldest_candidates = []
    for row in (metrics_raw, metrics_roll):
        if row is not None and row["ts"] is not None:
            metric_oldest_candidates.append(float(row["ts"]))
    metric_oldest = min(metric_oldest_candidates) if metric_oldest_candidates else None

    counts_block = {
        "events": _scalar_count(db, "SELECT COUNT(*) FROM events"),
        "events_open": _scalar_count(db, "SELECT COUNT(*) FROM events WHERE state = 'open'"),
        "event_clips": len(clip_entries),
        "reid_tracks": _scalar_count(db, "SELECT COUNT(*) FROM reid_tracks"),
        "reid_searches": _scalar_count(db, "SELECT COUNT(*) FROM reid_searches"),
        "metrics_rows": _metrics_count_rows_db(db),
        "log_files": len(log_entries),
    }

    oldest_block = {
        "event_started_at": _safe_ts(event_started["ts"] if event_started else None),
        "reid_first_ts": _safe_ts(reid_first["ts"] if reid_first else None),
        "metrics_ts": _safe_ts(metric_oldest),
    }

    result: dict[str, Any] = {
        "camera_id": camera_id,
        "bytes": bytes_block,
        "counts": counts_block,
        "oldest": oldest_block,
        "rules": load_rules(db),
    }

    if camera_id is not None:
        event_rows = db.query(
            "SELECT id, state FROM events WHERE camera_id = ?", (str(camera_id),)
        )
        event_ids = [row["id"] for row in event_rows]
        events_open = sum(1 for row in event_rows if row["state"] == "open")
        file_map = _scan_event_files(settings)
        evidence_cam = clips_cam = 0
        clip_file_count = 0
        for event_id in event_ids:
            found = file_map.get(event_id)
            if found is None:
                continue
            for _path, size in found[0]:
                evidence_cam += size
            for _path, size in found[1]:
                clips_cam += size
                clip_file_count += 1

        track_rows = db.query(
            "SELECT crop_path FROM reid_tracks WHERE camera_id = ?", (str(camera_id),)
        )
        reid_cam = 0
        for row in track_rows:
            path = _resolve_crop_path(settings, row["crop_path"])
            if path is None:
                continue
            info = _safe_stat(path)
            if info is not None:
                reid_cam += info[0]

        metrics_cam = _metrics_count_rows_db(db, str(camera_id))
        camera_counts = {
            "events": len(event_ids),
            "events_open": events_open,
            "event_clips": clip_file_count,
            "reid_tracks": len(track_rows),
            "metrics_rows": metrics_cam,
        }
        camera_bytes = {
            "evidence_bytes": evidence_cam,
            "clips_bytes": clips_cam,
            "reid_bytes": reid_cam,
            "total_bytes": evidence_cam + clips_cam + reid_cam,
        }
        result["camera"] = {
            "camera_id": camera_id,
            "counts": camera_counts,
            "bytes": camera_bytes,
        }
    return result


# ---------------------------------------------------------------------------
# Cleanup (manual POST /storage/cleanup)
# ---------------------------------------------------------------------------


def _delete_orphans(settings: Any, state: Any, *, dry_run: bool) -> tuple[int, int]:
    """Scan evidence/clips/reid-crops for unreferenced files.

    Returns ``(file_count, freed_bytes)`` (would-be counts in dry-run mode).
    """
    db = state.db
    reid_store = getattr(state, "reid_store", None)
    flush = getattr(reid_store, "flush", None)
    if callable(flush):
        try:
            flush()
        except Exception:
            log.exception("storage: reid flush before orphan scan failed")

    event_ids = {row["id"] for row in db.query("SELECT id FROM events")}
    referenced_crops: set[str] = set()
    for table in ("reid_tracks", "reid_searches"):
        try:
            rows = db.query(f"SELECT crop_path FROM {table} WHERE crop_path IS NOT NULL")
        except Exception:
            log.exception("storage: orphan scan could not read %s", table)
            rows = []
        for row in rows:
            path = _resolve_crop_path(settings, row["crop_path"])
            if path is not None:
                referenced_crops.add(str(path))

    candidates: list[Path] = []
    for path in _iter_regular_files(settings.evidence_dir):
        if path.stem not in event_ids:
            candidates.append(path)
    for path in _iter_regular_files(settings.clips_dir):
        if path.stem not in event_ids:
            candidates.append(path)
    crops_dir = Path(settings.data_dir) / "reid" / "crops"
    for path in _iter_regular_files(crops_dir):
        try:
            resolved = str(path.resolve())
        except OSError:
            continue
        if resolved not in referenced_crops:
            candidates.append(path)

    files = 0
    freed = 0
    for path in candidates:
        info = _safe_stat(path)
        if info is None:
            continue
        if dry_run:
            files += 1
            freed += info[0]
            continue
        try:
            path.unlink()
            files += 1
            freed += info[0]
        except FileNotFoundError:
            continue
        except OSError:
            log.exception("storage: could not delete orphan %s", path)
    return files, freed


def _cleanup_events(
    settings: Any,
    state: Any,
    result: dict[str, Any],
    *,
    before_ts: float | None,
    all_scope: bool,
    camera_id: str | None,
    dry_run: bool,
) -> None:
    db = state.db
    store = getattr(state, "event_store", None)
    if dry_run:
        ids = _event_ids_for_delete(
            db, before_ts=before_ts, camera_id=camera_id, all_scope=all_scope
        )
        deleted_count = len(ids)
    else:
        if all_scope:
            if store is not None and hasattr(store, "delete_all"):
                deleted_count, ids = store.delete_all(camera_id=camera_id)
            else:
                ids = _event_ids_for_delete(
                    db, before_ts=None, camera_id=camera_id, all_scope=True
                )
                deleted_count = _delete_ids_sql(db, "events", ids) if ids else 0
        else:
            if store is not None and hasattr(store, "purge"):
                deleted_count, ids = store.purge(float(before_ts), camera_id=camera_id)
            else:
                ids = _event_ids_for_delete(
                    db, before_ts=before_ts, camera_id=camera_id, all_scope=False
                )
                deleted_count = _delete_ids_sql(db, "events", ids) if ids else 0
    file_map = _scan_event_files(settings)
    if dry_run:
        evidence, clips, freed = _entries_totals(file_map, ids)
    else:
        evidence, clips, freed = _delete_event_entries(file_map, ids)
    result["deleted"]["events"] += int(deleted_count)
    result["deleted"]["evidence_files"] += evidence
    result["deleted"]["clips"] += clips
    result["freed_bytes"] += freed


def _reid_track_rows(
    db: Database,
    *,
    before_ts: float | None,
    all_scope: bool,
    camera_id: str | None,
) -> list[Any]:
    where: list[str] = []
    params: list[Any] = []
    if not all_scope and before_ts is not None:
        where.append("last_ts < ?")
        params.append(float(before_ts))
    if camera_id:
        where.append("camera_id = ?")
        params.append(str(camera_id))
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    return db.query(f"SELECT id, crop_path FROM reid_tracks{clause}", params)


def _crop_entries(
    settings: Any, rows: list[Any]
) -> tuple[list[Path], int, int]:
    """Existing crop files for rows with ``crop_path``; returns (paths, count, bytes)."""
    paths: list[Path] = []
    count = 0
    freed = 0
    seen: set[str] = set()
    for row in rows:
        path = _resolve_crop_path(settings, row["crop_path"])
        if path is None:
            continue
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        info = _safe_stat(path)
        if info is None:
            continue
        paths.append(path)
        count += 1
        freed += info[0]
    return paths, count, freed


def _unlink_crop_paths(paths: list[Path]) -> tuple[int, int]:
    deleted = 0
    freed = 0
    for path in paths:
        info = _safe_stat(path)
        if info is None:
            continue
        try:
            path.unlink()
            deleted += 1
            freed += info[0]
        except FileNotFoundError:
            continue
        except OSError:
            log.exception("storage: could not delete reid crop %s", path)
    return deleted, freed


def _cleanup_reid(
    settings: Any,
    state: Any,
    result: dict[str, Any],
    *,
    before_ts: float | None,
    all_scope: bool,
    camera_id: str | None,
    dry_run: bool,
) -> None:
    db = state.db
    store = getattr(state, "reid_store", None)
    if store is not None:
        flush = getattr(store, "flush", None)
        if callable(flush):
            try:
                flush()
            except Exception:
                log.exception("storage: reid flush failed before cleanup")

    rows = _reid_track_rows(
        db, before_ts=before_ts, all_scope=all_scope, camera_id=camera_id
    )
    crop_paths, crop_count, crop_bytes = _crop_entries(settings, rows)
    victim_ids = [row["id"] for row in rows]

    if dry_run:
        result["deleted"]["reid_tracks"] += len(victim_ids)
        result["deleted"]["reid_crops"] += crop_count
        result["freed_bytes"] += crop_bytes
    else:
        store_deleted = False
        deleted_tracks = 0
        if store is not None and hasattr(store, "delete"):
            try:
                deleted_tracks = int(
                    store.delete(
                        camera_id=camera_id,
                        until=None if all_scope else (float(before_ts) if before_ts is not None else None),
                    )
                )
                store_deleted = True
            except Exception:
                log.exception("storage: reid store delete failed; falling back to SQL")
        elif store is not None and hasattr(store, "delete_ids"):
            deleted_tracks = int(store.delete_ids(victim_ids))
            store_deleted = True
        if store_deleted:
            result["deleted"]["reid_tracks"] += deleted_tracks
            # store.delete removes crop files too; report the existing crop
            # files observed just before deletion.
            result["deleted"]["reid_crops"] += crop_count
            result["freed_bytes"] += crop_bytes
        else:
            deleted_tracks = _delete_ids_sql(db, "reid_tracks", victim_ids) if victim_ids else 0
            deleted_crops, freed = _unlink_crop_paths(crop_paths)
            result["deleted"]["reid_tracks"] += deleted_tracks
            result["deleted"]["reid_crops"] += deleted_crops
            result["freed_bytes"] += freed

    # Saved searches are not camera-scoped: only a global all:true ReID
    # cleanup removes them.
    if camera_id is None and all_scope:
        search_rows = db.query("SELECT id, crop_path FROM reid_searches")
        search_crop_paths, search_crop_count, search_crop_bytes = _crop_entries(
            settings, search_rows
        )
        if dry_run:
            result["deleted"]["reid_searches"] += len(search_rows)
            result["deleted"]["reid_crops"] += search_crop_count
            result["freed_bytes"] += search_crop_bytes
        else:
            if store is not None and hasattr(store, "delete_searches"):
                deleted_searches = store.delete_searches()
                result["deleted"]["reid_searches"] += int(deleted_searches)
                result["deleted"]["reid_crops"] += search_crop_count
                result["freed_bytes"] += search_crop_bytes
            else:
                search_ids = [row["id"] for row in search_rows]
                deleted_searches = (
                    _delete_ids_sql(db, "reid_searches", search_ids) if search_ids else 0
                )
                deleted_crops, freed = _unlink_crop_paths(search_crop_paths)
                result["deleted"]["reid_searches"] += deleted_searches
                result["deleted"]["reid_crops"] += deleted_crops
                result["freed_bytes"] += freed


def _cleanup_metrics(
    state: Any,
    result: dict[str, Any],
    *,
    before_ts: float | None,
    all_scope: bool,
    camera_id: str | None,
    dry_run: bool,
) -> None:
    db = state.db
    store = getattr(state, "metric_store", None)
    if store is not None:
        flush = getattr(store, "flush", None)
        if callable(flush):
            try:
                flush()
            except Exception:
                log.exception("storage: metrics flush failed before cleanup")

    if all_scope:
        if dry_run:
            if store is not None and hasattr(store, "count_rows"):
                count = store.count_rows(camera_id)
            else:
                count = _metrics_count_rows_db(db, camera_id)
        else:
            if store is not None and hasattr(store, "delete_all"):
                count = store.delete_all(camera_id)
            else:
                count = _metrics_delete_all_db(db, camera_id)
    else:
        cutoff = float(before_ts)
        if dry_run:
            if store is not None and hasattr(store, "count_older_than"):
                count = store.count_older_than(cutoff, camera_id)
            else:
                count = _metrics_count_older_db(db, cutoff, camera_id)
        else:
            if store is not None and hasattr(store, "purge"):
                count = store.purge(cutoff, camera_id=camera_id)
            else:
                count = _metrics_delete_older_db(db, cutoff, camera_id)
    result["deleted"]["metrics_rows"] += int(count)


def _cleanup_logs(
    settings: Any,
    result: dict[str, Any],
    *,
    before_ts: float | None,
    all_scope: bool,
    dry_run: bool,
) -> None:
    entries = _scan_files(settings.logs_dir)
    victims: list[tuple[Path, int, float]] = []
    for entry in entries:
        path, _size, mtime = entry
        if path.name == ACTIVE_LOG_NAME:
            continue
        if all_scope or (before_ts is not None and mtime < float(before_ts)):
            victims.append(entry)
    for path, size, _mtime in victims:
        if dry_run:
            result["deleted"]["log_files"] += 1
            result["freed_bytes"] += size
            continue
        try:
            path.unlink()
            result["deleted"]["log_files"] += 1
            result["freed_bytes"] += size
        except FileNotFoundError:
            continue
        except OSError:
            log.exception("storage: could not delete log file %s", path)


def cleanup(
    settings: Any,
    state: Any,
    *,
    targets: Any,
    before: Any = None,
    all: bool = False,
    camera_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute (or preview) a manual cleanup request.

    Validates targets/scope/cutoff, then runs each requested target in order.
    Per-target exceptions are logged and contained. Returns the exact
    ``POST /storage/cleanup`` response shape.
    """
    if not isinstance(targets, (list, tuple)):
        raise StorageValidationError("targets must be a list")
    normalized: list[str] = []
    for target in targets:
        if not isinstance(target, str):
            raise StorageValidationError("targets must be a list of strings")
        if target not in VALID_CLEANUP_TARGETS:
            raise StorageValidationError(f"unknown cleanup target: {target!r}")
        if target not in normalized:
            normalized.append(target)
    if not normalized:
        raise StorageValidationError("targets must not be empty")
    if not isinstance(all, bool):
        raise StorageValidationError("all must be a boolean")
    if not isinstance(dry_run, bool):
        raise StorageValidationError("dry_run must be a boolean")
    if camera_id is not None:
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise StorageValidationError("camera_id must be a non-empty string")
        _ensure_camera_exists(state, camera_id)

    before_ts: float | None = None
    # all:true deletes everything for a target and ignores ``before``.
    if before is not None and not all:
        before_ts = _parse_unix_or_iso(before)
    needs_cutoff = any(t in ("events", "reid", "metrics") for t in normalized)
    if needs_cutoff and before_ts is None and not all:
        raise StorageValidationError(
            "before or all:true is required for events/reid/metrics cleanup"
        )

    result: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "targets": normalized,
        "deleted": _empty_deleted(),
        "freed_bytes": 0,
        "vacuumed": False,
    }
    db = getattr(state, "db", None)
    if db is None:
        raise RuntimeError("database is not initialized")
    if dry_run:
        _flush_stores(state)

    for target in normalized:
        try:
            if target == "events":
                _cleanup_events(
                    settings,
                    state,
                    result,
                    before_ts=before_ts,
                    all_scope=all,
                    camera_id=camera_id,
                    dry_run=dry_run,
                )
            elif target == "reid":
                _cleanup_reid(
                    settings,
                    state,
                    result,
                    before_ts=before_ts,
                    all_scope=all,
                    camera_id=camera_id,
                    dry_run=dry_run,
                )
            elif target == "metrics":
                _cleanup_metrics(
                    state,
                    result,
                    before_ts=before_ts,
                    all_scope=all,
                    camera_id=camera_id,
                    dry_run=dry_run,
                )
            elif target == "logs":
                _cleanup_logs(
                    settings,
                    result,
                    before_ts=before_ts,
                    all_scope=all,
                    dry_run=dry_run,
                )
            elif target == "orphans":
                files, freed = _delete_orphans(settings, state, dry_run=dry_run)
                result["deleted"]["orphan_files"] += files
                result["freed_bytes"] += freed
            elif target == "vacuum":
                if not dry_run:
                    db.execute("VACUUM")
                    result["vacuumed"] = True
        except Exception:
            log.exception("storage cleanup target %r failed; continuing", target)
    return result


# ---------------------------------------------------------------------------
# Sweep (rules-driven automatic cleanup + POST /storage/sweep)
# ---------------------------------------------------------------------------


def _sweep_result(dry_run: bool) -> dict[str, Any]:
    return {
        "dry_run": bool(dry_run),
        "targets": list(_SWEEP_TARGETS),
        "deleted": _empty_deleted(),
        "freed_bytes": 0,
        "vacuumed": False,
    }


def _sweep_reid_crop_info(
    settings: Any, crop_path: Any
) -> tuple[Path | None, int]:
    """Resolve a track crop path and its current file size (0 when missing)."""
    path = _resolve_crop_path(settings, crop_path)
    if path is None:
        return None, 0
    info = _safe_stat(path)
    if info is None:
        return path, 0
    return path, info[0]


def sweep(
    settings: Any,
    state: Any,
    *,
    rules: dict[str, Any] | None = None,
    dry_run: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    """Apply saved storage rules immediately (``POST /storage/sweep`` + worker).

    Age purges run before capacity caps; capacity caps delete oldest-first;
    the global data-files cap purges oldest events, then oldest ReID tracks,
    then oldest log files until under the cap. Returns the same response
    shape as :func:`cleanup`; ``dry_run`` plans counts/bytes without deleting.
    """
    db = getattr(state, "db", None)
    if db is None:
        raise RuntimeError("database is not initialized")
    if rules is None:
        rules = load_rules(db)
    if not isinstance(rules, dict):
        raise StorageValidationError("storage rules are invalid")
    if not rules.get("enabled", True):
        return _sweep_result(dry_run)

    now_ts = float(now) if now is not None else time.time()
    _flush_stores(state)

    result = _sweep_result(dry_run)
    deleted = result["deleted"]

    # ---- Plan events ------------------------------------------------------
    event_map = _scan_event_files(settings)
    all_event_rows = db.query(
        "SELECT id, started_at FROM events ORDER BY started_at ASC, id ASC"
    )
    event_order = [row["id"] for row in all_event_rows]
    event_started = {row["id"]: float(row["started_at"]) for row in all_event_rows}
    event_victims: list[str] = []
    event_victim_set: set[str] = set()
    keep_days = float(rules.get("event_keep_days") or 0)
    if keep_days > 0:
        event_age_cutoff = now_ts - keep_days * 86400.0
        for event_id in event_order:
            if event_started[event_id] < event_age_cutoff:
                event_victims.append(event_id)
                event_victim_set.add(event_id)

    def event_bytes(event_id: str) -> int:
        found = event_map.get(event_id)
        if found is None:
            return 0
        return sum(size for _p, size in found[0]) + sum(size for _p, size in found[1])

    remaining_events = [eid for eid in event_order if eid not in event_victim_set]
    remaining_event_bytes = sum(event_bytes(eid) for eid in remaining_events)
    event_cap = _mb_to_bytes(rules.get("event_max_mb") or 0)
    if event_cap > 0 and remaining_event_bytes > event_cap:
        for event_id in remaining_events:
            event_victims.append(event_id)
            event_victim_set.add(event_id)
            remaining_event_bytes -= event_bytes(event_id)
            if remaining_event_bytes <= event_cap:
                break

    # ---- Plan ReID tracks -------------------------------------------------
    reid_rows = db.query(
        "SELECT id, last_ts, crop_path FROM reid_tracks ORDER BY last_ts ASC, id ASC"
    )
    reid_tracks: list[dict[str, Any]] = []
    for row in reid_rows:
        _path, crop_size = _sweep_reid_crop_info(settings, row["crop_path"])
        reid_tracks.append(
            {
                "id": row["id"],
                "last_ts": float(row["last_ts"]),
                "crop_path": row["crop_path"],
                "crop_size": crop_size,
            }
        )
    reid_order = [track["id"] for track in reid_tracks]
    track_by_id = {track["id"]: track for track in reid_tracks}
    reid_victims: list[str] = []
    reid_victim_set: set[str] = set()
    keep_days = float(rules.get("reid_keep_days") or 0)
    if keep_days > 0:
        cutoff = now_ts - keep_days * 86400.0
        for track in reid_tracks:
            if track["last_ts"] < cutoff:
                reid_victims.append(track["id"])
                reid_victim_set.add(track["id"])
    remaining_tracks = [tid for tid in reid_order if tid not in reid_victim_set]
    reid_dir = Path(settings.data_dir) / "reid"
    remaining_reid_bytes = _dir_size(reid_dir) - sum(
        track_by_id[tid]["crop_size"] for tid in reid_victim_set
    )
    if remaining_reid_bytes < 0:
        remaining_reid_bytes = 0
    reid_cap = _mb_to_bytes(rules.get("reid_max_mb") or 0)
    if reid_cap > 0 and remaining_reid_bytes > reid_cap:
        for track_id in remaining_tracks:
            reid_victims.append(track_id)
            reid_victim_set.add(track_id)
            remaining_reid_bytes -= track_by_id[track_id]["crop_size"]
            if remaining_reid_bytes <= reid_cap:
                break

    # ---- Plan logs --------------------------------------------------------
    log_entries = [
        entry for entry in _scan_files(settings.logs_dir) if entry[0].name != ACTIVE_LOG_NAME
    ]
    log_entries.sort(key=lambda item: (item[2], str(item[0])))
    log_victims: list[tuple[Path, int, float]] = []
    log_victim_paths: set[Path] = set()
    keep_days = float(rules.get("logs_keep_days") or 0)
    if keep_days > 0:
        cutoff = now_ts - keep_days * 86400.0
        for entry in log_entries:
            if entry[2] < cutoff:
                log_victims.append(entry)
                log_victim_paths.add(entry[0])
    remaining_logs = [e for e in log_entries if e[0] not in log_victim_paths]
    remaining_log_bytes = sum(entry[1] for entry in remaining_logs)
    logs_cap = _mb_to_bytes(rules.get("logs_max_mb") or 0)
    if logs_cap > 0 and remaining_log_bytes > logs_cap:
        for entry in remaining_logs:
            log_victims.append(entry)
            log_victim_paths.add(entry[0])
            remaining_log_bytes -= entry[1]
            if remaining_log_bytes <= logs_cap:
                break

    # ---- Global data-files cap -------------------------------------------
    global_cap = _mb_to_bytes(rules.get("global_max_mb") or 0)
    if global_cap > 0:
        current_data_files = (
            _dir_size(settings.evidence_dir)
            + _dir_size(settings.clips_dir)
            + _dir_size(reid_dir)
            + _dir_size(settings.logs_dir)
        )
        planned_freed = (
            sum(event_bytes(eid) for eid in event_victims)
            + sum(track_by_id[tid]["crop_size"] for tid in reid_victims)
            + sum(entry[1] for entry in log_victims)
        )
        remaining_global = current_data_files - planned_freed
        if remaining_global > global_cap:
            # 1) oldest events
            for event_id in event_order:
                if event_id in event_victim_set:
                    continue
                event_victims.append(event_id)
                event_victim_set.add(event_id)
                remaining_global -= event_bytes(event_id)
                if remaining_global <= global_cap:
                    break
        if remaining_global > global_cap:
            # 2) oldest ReID tracks
            for track_id in reid_order:
                if track_id in reid_victim_set:
                    continue
                reid_victims.append(track_id)
                reid_victim_set.add(track_id)
                remaining_global -= track_by_id[track_id]["crop_size"]
                if remaining_global <= global_cap:
                    break
        if remaining_global > global_cap:
            # 3) oldest log files
            for entry in log_entries:
                if entry[0] in log_victim_paths:
                    continue
                log_victims.append(entry)
                log_victim_paths.add(entry[0])
                remaining_global -= entry[1]
                if remaining_global <= global_cap:
                    break

    # ---- Plan metrics -----------------------------------------------------
    metric_store = getattr(state, "metric_store", None)
    total_metrics = (
        metric_store.count_rows()
        if metric_store is not None and hasattr(metric_store, "count_rows")
        else _metrics_count_rows_db(db)
    )
    metrics_age_cutoff: float | None = None
    metrics_age_count = 0
    keep_days = float(rules.get("metrics_keep_days") or 0)
    if keep_days > 0:
        metrics_age_cutoff = now_ts - keep_days * 86400.0
        if metric_store is not None and hasattr(metric_store, "count_older_than"):
            metrics_age_count = metric_store.count_older_than(metrics_age_cutoff)
        else:
            metrics_age_count = _metrics_count_older_db(db, metrics_age_cutoff)
    remaining_metrics = max(0, int(total_metrics) - int(metrics_age_count))
    metrics_cap = _mb_to_bytes(rules.get("metrics_max_mb") or 0)
    metrics_cap_delete = 0
    if metrics_cap > 0 and remaining_metrics * METRICS_ROW_BYTES_ESTIMATE > metrics_cap:
        max_rows = int(math.floor(metrics_cap / METRICS_ROW_BYTES_ESTIMATE))
        metrics_cap_delete = max(0, remaining_metrics - max(0, max_rows))
        if metrics_cap_delete > remaining_metrics:
            metrics_cap_delete = remaining_metrics

    if dry_run:
        deleted["events"] = len(event_victims)
        evidence_count, clips_count, event_freed = _entries_totals(event_map, event_victims)
        deleted["evidence_files"] = evidence_count
        deleted["clips"] = clips_count

        crop_victims = [
            resolve
            for track_id in reid_victims
            for resolve in [_resolve_crop_path(settings, track_by_id[track_id]["crop_path"])]
        ]
        reid_crop_count = 0
        reid_freed = 0
        for path in crop_victims:
            if path is None:
                continue
            info = _safe_stat(path)
            if info is not None:
                reid_crop_count += 1
                reid_freed += info[0]
        deleted["reid_tracks"] = len(reid_victims)
        deleted["reid_searches"] = 0
        deleted["reid_crops"] = reid_crop_count
        log_freed = sum(entry[1] for entry in log_victims)
        deleted["log_files"] = len(log_victims)
        deleted["metrics_rows"] = int(metrics_age_count + metrics_cap_delete)
        result["freed_bytes"] = event_freed + reid_freed + log_freed
        return result

    # ---- Execute: events --------------------------------------------------
    if event_victims:
        event_store = getattr(state, "event_store", None)
        if event_store is not None and hasattr(event_store, "delete_ids"):
            actual_events = event_store.delete_ids(event_victims)
        else:
            actual_events = _delete_ids_sql(db, "events", event_victims)
        evidence_count, clips_count, event_freed = _delete_event_entries(
            event_map, event_victims
        )
        deleted["events"] = int(actual_events)
        deleted["evidence_files"] = evidence_count
        deleted["clips"] = clips_count
        result["freed_bytes"] += event_freed

    # ---- Execute: ReID tracks --------------------------------------------
    if reid_victims:
        reid_store = getattr(state, "reid_store", None)
        crop_paths: list[Path] = []
        crop_bytes = 0
        for track_id in reid_victims:
            path = _resolve_crop_path(settings, track_by_id[track_id]["crop_path"])
            if path is None:
                continue
            info = _safe_stat(path)
            if info is not None:
                crop_paths.append(path)
                crop_bytes += info[0]
        if reid_store is not None and hasattr(reid_store, "delete_ids"):
            deleted_tracks = reid_store.delete_ids(reid_victims)
            deleted["reid_tracks"] = int(deleted_tracks)
            deleted["reid_crops"] = len(crop_paths)
            result["freed_bytes"] += crop_bytes
        else:
            deleted_tracks = _delete_ids_sql(db, "reid_tracks", reid_victims)
            crop_count, crop_freed = _unlink_crop_paths(crop_paths)
            deleted["reid_tracks"] = int(deleted_tracks)
            deleted["reid_crops"] = crop_count
            result["freed_bytes"] += crop_freed

    # ---- Execute: logs ----------------------------------------------------
    for path, size, _mtime in log_victims:
        try:
            if path.is_file():
                path.unlink()
                deleted["log_files"] += 1
                result["freed_bytes"] += size
        except FileNotFoundError:
            continue
        except OSError:
            log.exception("storage sweep: could not delete log file %s", path)

    # ---- Execute: metrics ------------------------------------------------
    if metrics_age_count:
        cutoff = float(metrics_age_cutoff)
        if metric_store is not None and hasattr(metric_store, "purge"):
            actual_age = metric_store.purge(cutoff)
        else:
            actual_age = _metrics_delete_older_db(db, cutoff)
        deleted["metrics_rows"] += int(actual_age)
    if metrics_cap_delete:
        if metric_store is not None and hasattr(metric_store, "delete_oldest_rows"):
            actual_cap = metric_store.delete_oldest_rows(metrics_cap_delete)
        else:
            actual_cap = _metrics_delete_oldest_db(db, metrics_cap_delete)
        deleted["metrics_rows"] += int(actual_cap)
    return result


# ---------------------------------------------------------------------------
# Camera-delete cascade (DELETE /cameras/{id}?purge_data=1)
# ---------------------------------------------------------------------------


def purge_camera_data(settings: Any, state: Any, camera_id: str) -> dict[str, int]:
    """Delete every stored artifact belonging to one camera.

    Removes the camera's rules, events + evidence/clip files, ReID tracks +
    crop files, metrics rows (raw + rollups) and the ``nvr:<camera_id>``
    settings key. Does not delete the camera row itself (the registry owns
    that) or global ReID saved searches. Returns per-item deleted counts.
    """
    db = getattr(state, "db", None)
    if db is None:
        raise RuntimeError("database is not initialized")
    _flush_stores(state)
    counts: dict[str, int] = {
        "rules": 0,
        "events": 0,
        "evidence_files": 0,
        "clips": 0,
        "reid_tracks": 0,
        "reid_crops": 0,
        "metrics_rows": 0,
        "nvr_config": 0,
    }

    # Rules
    try:
        rule_store = getattr(state, "rule_store", None)
        counts["rules"] = _scalar_count(
            db, "SELECT COUNT(*) FROM rules WHERE camera_id = ?", (str(camera_id),)
        )
        if rule_store is not None and hasattr(rule_store, "delete_for_camera"):
            rule_store.delete_for_camera(camera_id)
        else:
            db.execute("DELETE FROM rules WHERE camera_id = ?", (str(camera_id),))
    except Exception:
        log.exception("camera purge: rules cleanup failed for %s", camera_id)

    # Events + evidence/clips
    try:
        event_store = getattr(state, "event_store", None)
        if event_store is not None and hasattr(event_store, "delete_for_camera"):
            ids = list(event_store.delete_for_camera(camera_id) or [])
        else:
            rows = db.query(
                "SELECT id FROM events WHERE camera_id = ? ORDER BY started_at ASC",
                (str(camera_id),),
            )
            ids = [row["id"] for row in rows]
            if ids:
                _delete_ids_sql(db, "events", ids)
        file_map = _scan_event_files(settings)
        evidence, clips, _freed = _delete_event_entries(file_map, ids)
        counts["events"] = len(ids)
        counts["evidence_files"] = evidence
        counts["clips"] = clips
    except Exception:
        log.exception("camera purge: event cleanup failed for %s", camera_id)

    # ReID tracks + crops
    try:
        reid_rows = db.query(
            "SELECT id, crop_path FROM reid_tracks WHERE camera_id = ?", (str(camera_id),)
        )
        track_ids = [row["id"] for row in reid_rows]
        crop_paths: list[Path] = []
        for row in reid_rows:
            path = _resolve_crop_path(settings, row["crop_path"])
            if path is not None:
                crop_paths.append(path)
        existing_crops = sum(1 for path in crop_paths if _safe_stat(path) is not None)
        reid_store = getattr(state, "reid_store", None)
        if reid_store is not None and hasattr(reid_store, "delete_ids"):
            deleted_tracks = reid_store.delete_ids(track_ids)
        elif reid_store is not None and hasattr(reid_store, "delete"):
            deleted_tracks = reid_store.delete(camera_id=camera_id)
        else:
            deleted_tracks = _delete_ids_sql(db, "reid_tracks", track_ids) if track_ids else 0
            existing_crops, _freed = _unlink_crop_paths(crop_paths)
        counts["reid_tracks"] = int(deleted_tracks)
        counts["reid_crops"] = int(existing_crops)
    except Exception:
        log.exception("camera purge: reid cleanup failed for %s", camera_id)

    # Metrics
    try:
        metric_store = getattr(state, "metric_store", None)
        if metric_store is not None and hasattr(metric_store, "delete_for_camera"):
            counts["metrics_rows"] = int(metric_store.delete_for_camera(camera_id))
        else:
            counts["metrics_rows"] = _metrics_delete_all_db(db, str(camera_id))
    except Exception:
        log.exception("camera purge: metrics cleanup failed for %s", camera_id)

    # NVR config stored in the shared settings table (owned by B2).
    try:
        key = f"nvr:{camera_id}"
        existed = db.query_one("SELECT key FROM settings WHERE key = ?", (key,))
        _settings_delete(db, key)
        counts["nvr_config"] = 1 if existed is not None else 0
    except Exception:
        log.exception("camera purge: nvr config cleanup failed for %s", camera_id)

    return counts
