"""ReID embedding store.

:class:`ReidStore` keeps one in-memory per-kind matrix of L2-normalized
embeddings for brute-force cosine search (a single ``matrix @ query`` matmul),
backed by SQLite (``reid_tracks`` / ``reid_searches`` tables, migration v2)
and a crop JPEG writer under ``data/reid/crops/``.

Memory bound: the index is capped at ``settings.reid_max_tracks`` rows.
Worst case at the default cap of 50,000 rows with 512-dim float32 vectors is
50,000 x 512 x 4 B ≈ 100 MB (plus small per-row Python metadata). When the
cap is exceeded on ``add``, the row with the oldest ``last_ts`` is evicted
from memory, from the database and its crop file is deleted.

Write buffering: ``add`` appends to a pending list flushed to SQLite every
``flush_seconds`` (2 s) or 256 rows, whichever comes first — the analysis tick
never waits on disk beyond the crop JPEG write. ``close()`` flushes.

Search is exact: candidates are filtered (camera / time window / threshold),
scored with one matmul on the normalized matrix, top-k selected via
``np.argpartition`` and deduplicated by ``(camera_id, track_key)`` keeping
the best score; a full-sort fallback guarantees exact ordering when the
partition slack misses duplicates.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from nanovision.db import Database

logger = logging.getLogger(__name__)

__all__ = ["ReidStore"]

DEFAULT_MIN_SCORE = 0.35
FLUSH_SECONDS = 2.0
FLUSH_MAX_ROWS = 256
#: Crop JPEG letterbox target (width, height) and quality.
CROP_SIZE = (96, 224)
CROP_JPEG_QUALITY = 80

_TRACK_COLUMNS = (
    "id, camera_id, track_key, ts, last_ts, bbox_json, crop_path, embedding, "
    "embedding_kind, quality"
)


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(vec)
    return (vec / norm).astype(np.float32)


def _encode_embedding(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def _decode_embedding(blob) -> np.ndarray:
    return np.frombuffer(bytes(blob), dtype="<f4").astype(np.float32)


class _KindIndex:
    """Append-only per-kind vector index with O(1) swap-remove eviction."""

    __slots__ = (
        "dim",
        "size",
        "matrix",
        "ids",
        "cameras",
        "keys",
        "ts",
        "last_ts",
        "quality",
        "bboxes",
        "paths",
        "_cap",
    )

    def __init__(self, dim: int, capacity: int = 1024) -> None:
        self.dim = int(dim)
        self.size = 0
        self._cap = max(16, int(capacity))
        self.matrix = np.zeros((self._cap, self.dim), dtype=np.float32)
        self.ids: list[str] = []
        self.cameras: list[str] = []
        self.bboxes: list[list[float]] = []
        self.paths: list[str | None] = []
        self.keys = np.zeros(self._cap, dtype=np.int64)
        self.ts = np.zeros(self._cap, dtype=np.float64)
        self.last_ts = np.zeros(self._cap, dtype=np.float64)
        self.quality = np.zeros(self._cap, dtype=np.float32)

    def _grow(self) -> None:
        self._cap = max(16, self._cap * 2)
        matrix = np.zeros((self._cap, self.dim), dtype=np.float32)
        matrix[: self.size] = self.matrix[: self.size]
        self.matrix = matrix
        for name in ("keys", "ts", "last_ts", "quality"):
            arr = getattr(self, name)
            grown = np.zeros(self._cap, dtype=arr.dtype)
            grown[: self.size] = arr[: self.size]
            setattr(self, name, grown)

    def append(
        self,
        row_id: str,
        camera_id: str,
        track_key: int,
        ts: float,
        last_ts: float,
        quality: float,
        bbox: list[float],
        path: str | None,
        vector: np.ndarray,
    ) -> None:
        if self.size == self._cap:
            self._grow()
        i = self.size
        self.matrix[i] = vector
        self.ids.append(row_id)
        self.cameras.append(camera_id)
        self.bboxes.append(bbox)
        self.paths.append(path)
        self.keys[i] = int(track_key)
        self.ts[i] = float(ts)
        self.last_ts[i] = float(last_ts)
        self.quality[i] = float(quality)
        self.size = i + 1

    def remove_at(self, index: int) -> None:
        """Swap-with-last removal: O(1), row order is not preserved by design."""
        last = self.size - 1
        if index != last:
            self.matrix[index] = self.matrix[last]
            self.ids[index] = self.ids[last]
            self.cameras[index] = self.cameras[last]
            self.bboxes[index] = self.bboxes[last]
            self.paths[index] = self.paths[last]
            self.keys[index] = self.keys[last]
            self.ts[index] = self.ts[last]
            self.last_ts[index] = self.last_ts[last]
            self.quality[index] = self.quality[last]
        self.ids.pop()
        self.cameras.pop()
        self.bboxes.pop()
        self.paths.pop()
        self.size = last

    def oldest_index(self) -> int:
        return int(np.argmin(self.last_ts[: self.size]))


class ReidStore:
    """Bounded person-embedding store: memory matrix + SQLite + crop files."""

    def __init__(self, db: Database, settings, *, flush_seconds: float = FLUSH_SECONDS) -> None:
        self._db = db
        self._settings = settings
        self._max_tracks = max(1, int(getattr(settings, "reid_max_tracks", 50000)))
        data_dir = Path(getattr(settings, "data_dir", Path("data")))
        self._data_dir = data_dir
        self._crops_dir = data_dir / "reid" / "crops"
        self._crops_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._kinds: dict[str, _KindIndex] = {}
        self._dim_kind: dict[int, str] = {}
        self._pending: list[tuple] = []
        self._flush_seconds = max(0.0, float(flush_seconds))
        self._last_flush = time.monotonic()
        self._load_from_db()

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _load_from_db(self) -> None:
        """Load the most recent ``max_tracks`` rows so searches survive restarts."""
        try:
            rows = self._db.query(
                f"SELECT {_TRACK_COLUMNS} FROM reid_tracks ORDER BY last_ts DESC LIMIT ?",
                (self._max_tracks,),
            )
        except Exception:
            logger.exception("reid store could not load existing tracks")
            return
        for row in rows:
            kind = row["embedding_kind"]
            vector = _decode_embedding(row["embedding"])
            if vector.size == 0:
                continue
            index = self._kinds.get(kind)
            if index is None or index.dim != vector.size:
                index = _KindIndex(vector.size)
                self._kinds[kind] = index
                self._dim_kind[vector.size] = kind
            index.append(
                row["id"],
                row["camera_id"],
                row["track_key"],
                row["ts"],
                row["last_ts"],
                row["quality"] or 0.0,
                Database.loads(row["bbox_json"], [0.0, 0.0, 0.0, 0.0]),
                row["crop_path"],
                vector,
            )
        if rows:
            logger.info("reid store loaded %d existing track row(s)", len(rows))

    def flush(self) -> int:
        """Write buffered rows to SQLite; returns the number of rows flushed."""
        with self._lock:
            self._last_flush = time.monotonic()
            if not self._pending:
                return 0
            rows, self._pending = self._pending, []
            try:
                for row in rows:
                    self._db.execute(
                        "INSERT OR REPLACE INTO reid_tracks "
                        "(id, camera_id, track_key, ts, last_ts, bbox_json, crop_path, "
                        " embedding, embedding_kind, quality) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        row,
                    )
            except Exception:
                logger.exception("reid store flush failed; %d row(s) dropped", len(rows))
                return 0
            return len(rows)

    def _maybe_flush(self) -> None:
        if not self._pending:
            return
        due = time.monotonic() - self._last_flush >= self._flush_seconds
        if due or len(self._pending) >= FLUSH_MAX_ROWS:
            self.flush()

    # ------------------------------------------------------------------
    # Crop files
    # ------------------------------------------------------------------

    def _write_crop(self, row_id: str, crop_bgr) -> str | None:
        """Letterbox a crop to 96x224 JPEG (quality 80), atomic tmp+rename."""
        if crop_bgr is None:
            return None
        try:
            import cv2

            arr = np.asarray(crop_bgr)
            if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
                return None
            target_w, target_h = CROP_SIZE
            height, width = arr.shape[:2]
            scale = min(target_w / width, target_h / height)
            new_w = max(1, int(round(width * scale)))
            new_h = max(1, int(round(height * scale)))
            resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((target_h, target_w, 3), dtype=resized.dtype)
            top, left = max(0, (target_h - new_h) // 2), max(0, (target_w - new_w) // 2)
            canvas[top : top + new_h, left : left + new_w] = resized
            dest = self._crops_dir / f"{row_id}.jpg"
            # Temp name must keep a .jpg extension (cv2 picks the writer by
            # extension); the final rename makes the write atomic.
            tmp = dest.with_name(dest.stem + ".tmp.jpg")
            if not cv2.imwrite(
                str(tmp), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), CROP_JPEG_QUALITY]
            ):
                logger.warning("reid crop write failed for %s", dest)
                return None
            os.replace(tmp, dest)  # atomic: readers never see partial JPEGs
            return f"reid/crops/{dest.name}"
        except Exception:
            logger.exception("reid crop could not be written for %s", row_id)
            return None

    def _delete_crop_file(self, crop_path: str | None) -> None:
        """Delete a stored crop file (``crop_path`` is relative to the data dir)."""
        if not crop_path:
            return
        try:
            (self._data_dir / crop_path).unlink()
        except FileNotFoundError:
            return
        except OSError:
            logger.exception("reid crop file could not be deleted: %s", crop_path)

    # ------------------------------------------------------------------
    # add / evict
    # ------------------------------------------------------------------

    def _index_for(self, vector: np.ndarray, kind: str | None) -> tuple[str, _KindIndex]:
        dim = int(vector.size)
        kind = kind or self._dim_kind.get(dim)
        if kind is None:
            raise ValueError(f"unknown embedding dim {dim}; pass kind= explicitly the first time")
        index = self._kinds.get(kind)
        if index is None or index.dim != dim:
            index = _KindIndex(dim)
            self._kinds[kind] = index
            self._dim_kind[dim] = kind
        return kind, index

    def _evict_over_cap(self) -> None:
        while sum(index.size for index in self._kinds.values()) > self._max_tracks:
            evict_kind, evict_at = None, -1
            oldest = float("inf")
            for kind, index in self._kinds.items():
                if index.size == 0:
                    continue
                candidate = index.oldest_index()
                if index.last_ts[candidate] < oldest:
                    oldest = float(index.last_ts[candidate])
                    evict_kind, evict_at = kind, candidate
            if evict_kind is None:
                return
            index = self._kinds[evict_kind]
            row_id = index.ids[evict_at]
            crop_path = index.paths[evict_at]
            index.remove_at(evict_at)
            try:
                self._db.execute("DELETE FROM reid_tracks WHERE id = ?", (row_id,))
            except Exception:
                logger.exception("reid eviction could not delete db row %s", row_id)
            self._delete_crop_file(crop_path)

    def add(
        self,
        camera_id: str,
        track_key: int,
        ts: float,
        bbox,
        crop_bgr,
        embedding,
        quality: float,
        kind: str | None = None,
    ) -> str:
        """Add one embedded track sighting; returns the row id ``rt.<uuid>``.

        ``crop_bgr`` may be ``None`` (no JPEG is written). The embedding kind
        is taken from ``kind`` when given, otherwise inferred from the vector
        dimension of a previously seen kind.
        """
        vector = _l2_normalize(embedding)
        row_id = f"rt.{uuid.uuid4().hex[:24]}"
        with self._lock:
            resolved_kind, index = self._index_for(vector, kind)
            crop_path = self._write_crop(row_id, crop_bgr)
            bbox_list = [float(v) for v in bbox] if bbox else [0.0, 0.0, 0.0, 0.0]
            index.append(
                row_id,
                str(camera_id),
                int(track_key),
                float(ts),
                float(ts),
                float(quality or 0.0),
                bbox_list,
                crop_path,
                vector,
            )
            self._pending.append(
                (
                    row_id,
                    str(camera_id),
                    int(track_key),
                    float(ts),
                    float(ts),
                    json.dumps(bbox_list),
                    crop_path,
                    _encode_embedding(vector),
                    resolved_kind,
                    float(quality or 0.0),
                )
            )
            self._evict_over_cap()
            self._maybe_flush()
        return row_id

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    def search(
        self,
        vector,
        kind: str,
        top_k: int = 50,
        camera_ids=None,
        since: float | None = None,
        until: float | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[dict]:
        """Exact top-k cosine search over rows of one embedding kind.

        Filters: ``camera_ids`` (list), ``since``/``until`` on the sighting
        window (a row matches when ``last_ts >= since`` and ``ts <= until``),
        and ``min_score`` cosine threshold. Results are deduplicated by
        ``(camera_id, track_key)`` keeping the best score, sorted descending.
        A dim mismatch or zero vector returns ``[]`` (never raises).
        """
        with self._lock:
            index = self._kinds.get(kind)
            if index is None or index.size == 0:
                return []
            query = _l2_normalize(vector)
            if query.size != index.dim or not query.any():
                return []
            top_k = max(1, int(top_k))
            threshold = float(min_score)

            mask = np.ones(index.size, dtype=bool)
            if camera_ids:
                wanted = {str(c) for c in camera_ids}
                mask &= np.fromiter(
                    (c in wanted for c in index.cameras[: index.size]),
                    dtype=bool,
                    count=index.size,
                )
            if since is not None:
                mask &= index.last_ts[: index.size] >= float(since)
            if until is not None:
                mask &= index.ts[: index.size] <= float(until)
            rows = np.flatnonzero(mask)
            if rows.size == 0:
                return []

            # Score without materializing a filtered matrix copy: fancy-index
            # ``matrix[:size][rows]`` would copy dim*rows*4 bytes (up to ~100 MB
            # at the 50k cap) on every search. When most rows pass the filter,
            # run the gemv over the contiguous prefix (zero-copy view) and
            # subset the 1-D scores instead; keep the row-gather path only for
            # highly selective filters, where the copy is tiny.
            if rows.size * 4 >= index.size:
                scores = (index.matrix[: index.size] @ query)[rows]
            else:
                scores = index.matrix[: index.size][rows] @ query
            keep = scores >= threshold
            rows, scores = rows[keep], scores[keep]
            if rows.size == 0:
                return []
            if rows.size > top_k:
                slack = min(rows.size, top_k * 4 + 64)
                part = np.argpartition(-scores, slack - 1)[:slack]
                results = self._collect(index, rows[part], scores[part], top_k)
                if len(results) < top_k:
                    results = self._collect(index, rows, scores, top_k)
                return results
            return self._collect(index, rows, scores, top_k)

    def _collect(
        self, index: _KindIndex, rows: np.ndarray, scores: np.ndarray, top_k: int
    ) -> list[dict]:
        """Sort candidates desc, dedupe by (camera_id, track_key), cut at top_k."""
        order = np.argsort(-scores, kind="stable")
        seen: set[tuple[str, int]] = set()
        items: list[dict] = []
        for pos in order:
            row = int(rows[pos])
            key = (index.cameras[row], int(index.keys[row]))
            if key in seen:
                continue
            seen.add(key)
            items.append(
                {
                    "id": index.ids[row],
                    "camera_id": key[0],
                    "track_key": key[1],
                    "ts": float(index.ts[row]),
                    "last_ts": float(index.last_ts[row]),
                    "score": float(scores[pos]),
                    "crop_path": index.paths[row],
                    "bbox": list(index.bboxes[row]),
                }
            )
            if len(items) >= top_k:
                break
        return items

    # ------------------------------------------------------------------
    # tracks (keyset pagination over SQLite, like the events store)
    # ------------------------------------------------------------------

    def tracks(
        self,
        camera_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[dict], str | None]:
        """Page through stored track rows, newest first (``ts DESC, id DESC``).

        ``cursor`` is the opaque ``next_cursor`` token from the previous page.
        Raises ``ValueError`` on a malformed cursor. Returns ``(items, next_cursor)``.
        """
        limit = max(1, min(200, int(limit)))
        where: list[str] = []
        params: list = []
        if camera_id:
            where.append("camera_id = ?")
            params.append(str(camera_id))
        if since is not None:
            where.append("ts >= ?")
            params.append(float(since))
        if until is not None:
            where.append("ts <= ?")
            params.append(float(until))
        if cursor:
            cursor_ts, cursor_id = _decode_cursor(cursor)
            where.append("(ts < ? OR (ts = ? AND id < ?))")
            params.extend([cursor_ts, cursor_ts, cursor_id])
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        sql = (
            f"SELECT {_TRACK_COLUMNS} FROM reid_tracks"
            + clause
            + " ORDER BY ts DESC, id DESC LIMIT ?"
        )
        rows = self._db.query(sql, [*params, limit + 1])
        has_more = len(rows) > limit
        items = [_row_to_item(row) for row in rows[:limit]]
        next_cursor = None
        if has_more and items:
            last = items[-1]
            next_cursor = _encode_cursor(float(last["ts"]), str(last["id"]))
        return items, next_cursor

    def crop_path_for(self, track_id: str) -> str | None:
        """Relative crop path for a track row id (None when unknown).

        Checks the in-memory index first (covers rows still buffered for the
        batch insert), then falls back to SQLite.
        """
        needle = str(track_id)
        with self._lock:
            for index in self._kinds.values():
                try:
                    position = index.ids.index(needle)
                except ValueError:
                    continue
                return index.paths[position]
        row = self._db.query_one("SELECT crop_path FROM reid_tracks WHERE id = ?", (needle,))
        return row["crop_path"] if row is not None else None

    # ------------------------------------------------------------------
    # delete / counts
    # ------------------------------------------------------------------

    def delete(self, camera_id: str | None = None, until: float | None = None) -> int:
        """Delete rows (and their crop files); returns the deleted count.

        ``until`` matches rows whose **most recent sighting** (``last_ts``) is
        before it, so tracks still being seen survive a retention sweep.
        """
        self.flush()
        with self._lock:
            where: list[str] = []
            params: list = []
            if camera_id:
                where.append("camera_id = ?")
                params.append(str(camera_id))
            if until is not None:
                where.append("last_ts < ?")
                params.append(float(until))
            clause = (" WHERE " + " AND ".join(where)) if where else ""
            try:
                rows = self._db.query(f"SELECT id, crop_path FROM reid_tracks{clause}", params)
                if rows:
                    self._db.execute(f"DELETE FROM reid_tracks{clause}", params)
            except Exception:
                logger.exception("reid delete failed")
                return 0
            victims = {row["id"] for row in rows}
            for row in rows:
                self._delete_crop_file(row["crop_path"])
            if victims:
                for index in self._kinds.values():
                    for i in range(index.size - 1, -1, -1):
                        if index.ids[i] in victims:
                            index.remove_at(i)
            return len(rows)

    def delete_ids(self, track_ids, batch: int = 500) -> int:
        """Delete specific track rows (and crop files); returns rows removed."""
        ids = [str(track_id) for track_id in dict.fromkeys(track_ids)]
        if not ids:
            return 0
        self.flush()
        batch = max(1, int(batch))
        with self._lock:
            rows: list = []
            try:
                for start in range(0, len(ids), batch):
                    chunk = ids[start : start + batch]
                    placeholders = ",".join("?" * len(chunk))
                    rows.extend(
                        self._db.query(
                            f"SELECT id, crop_path FROM reid_tracks WHERE id IN ({placeholders})",
                            chunk,
                        )
                    )
                    self._db.execute(
                        f"DELETE FROM reid_tracks WHERE id IN ({placeholders})", chunk
                    )
            except Exception:
                logger.exception("reid bulk delete failed")
                return 0
            for row in rows:
                self._delete_crop_file(row["crop_path"])
            victims = {row["id"] for row in rows}
            if victims:
                for index in self._kinds.values():
                    for i in range(index.size - 1, -1, -1):
                        if index.ids[i] in victims:
                            index.remove_at(i)
            return len(rows)

    def counts(self) -> dict[str, int]:
        """Row counts per embedding kind plus a ``total`` (flushes first)."""
        self.flush()
        out: dict[str, int] = {"total": 0}
        try:
            rows = self._db.query(
                "SELECT embedding_kind, COUNT(*) AS n FROM reid_tracks GROUP BY embedding_kind"
            )
        except Exception:
            logger.exception("reid counts query failed")
            return out
        for row in rows:
            out[str(row["embedding_kind"])] = int(row["n"])
            out["total"] += int(row["n"])
        return out

    # ------------------------------------------------------------------
    # Saved searches (reid_searches)
    # ------------------------------------------------------------------

    def add_search(
        self,
        embedding,
        kind: str,
        result_count: int,
        crop_bgr=None,
        note: str | None = None,
    ) -> str:
        """Persist a query (``rs.<uuid>``) so it can be re-run via ``search_id``."""
        search_id = f"rs.{uuid.uuid4().hex[:24]}"
        vector = _l2_normalize(embedding)
        crop_path = self._write_crop(search_id, crop_bgr)
        self._db.execute(
            "INSERT INTO reid_searches (id, ts, crop_path, embedding, embedding_kind, note, result_count)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                search_id,
                time.time(),
                crop_path,
                _encode_embedding(vector),
                str(kind),
                note,
                int(result_count),
            ),
        )
        return search_id

    def get_search(self, search_id: str) -> dict | None:
        """Load one saved search (embedding decoded to a float32 vector)."""
        row = self._db.query_one(
            "SELECT id, ts, crop_path, embedding, embedding_kind, note, result_count"
            " FROM reid_searches WHERE id = ?",
            (str(search_id),),
        )
        if row is None:
            return None
        return {
            "id": row["id"],
            "ts": row["ts"],
            "crop_path": row["crop_path"],
            "embedding": _decode_embedding(row["embedding"]),
            "embedding_kind": row["embedding_kind"],
            "note": row["note"],
            "result_count": row["result_count"],
        }

    def crop_path_for_search(self, search_id: str) -> str | None:
        """Relative crop path for a saved search id (None when unknown)."""
        row = self._db.query_one(
            "SELECT crop_path FROM reid_searches WHERE id = ?", (str(search_id),)
        )
        return row["crop_path"] if row is not None else None

    def delete_searches(self, until: float | None = None) -> int:
        """Delete saved searches (and their query crop files).

        ``until`` matches rows whose ``ts`` is strictly before it; with no
        ``until`` every saved search is removed. Returns the number of rows
        deleted.
        """
        where = ""
        params: list = []
        if until is not None:
            where = " WHERE ts < ?"
            params.append(float(until))
        try:
            rows = self._db.query(
                f"SELECT id, crop_path FROM reid_searches{where}", params
            )
            if not rows:
                return 0
            self._db.execute(f"DELETE FROM reid_searches{where}", params)
        except Exception:
            logger.exception("reid searches delete failed")
            return 0
        for row in rows:
            self._delete_crop_file(row["crop_path"])
        return len(rows)

    def close(self) -> None:
        """Flush buffered inserts; the store is unusable for writes after this."""
        self.flush()


# ---------------------------------------------------------------------------
# Cursor helpers (same shape as the events store)
# ---------------------------------------------------------------------------


def _encode_cursor(ts: float, row_id: str) -> str:
    import base64

    raw = f"{ts!r}|{row_id}".encode()
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_cursor(cursor: str) -> tuple[float, str]:
    import base64
    import binascii

    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        ts_raw, row_id = raw.split("|", 1)
        return float(ts_raw), row_id
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise ValueError(f"invalid pagination cursor: {cursor!r}") from exc


def _row_to_item(row) -> dict:
    return {
        "id": row["id"],
        "camera_id": row["camera_id"],
        "track_key": row["track_key"],
        "ts": row["ts"],
        "last_ts": row["last_ts"],
        "bbox": Database.loads(row["bbox_json"], [0.0, 0.0, 0.0, 0.0]),
        "crop_path": row["crop_path"],
        "quality": row["quality"],
        "embedding_kind": row["embedding_kind"],
    }
