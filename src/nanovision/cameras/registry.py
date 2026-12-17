"""Camera registry: in-memory CRUD backed by SQLite persistence.

The registry loads all camera rows at startup (:meth:`CameraRegistry.load`)
and then serves reads from memory while every mutation validates, mutates
the pydantic model, and persists the row. Status updates coming from the
capture pipeline follow the same path with one exception: numeric stats
(:meth:`CameraRegistry.set_status_stats`) update the in-memory model on
every call but coalesce their SQLite writes to at most one row per camera
per second (the analysis engine calls it on every tick). State transitions
(:meth:`CameraRegistry.set_status`) and API mutations always persist
immediately; :meth:`CameraRegistry.flush_pending` writes any stats that
are still coalescing (used at shutdown).

ONVIF credentials are stored as-is in the local database (local-first
product, local DB) but never leave this module: API responses are built
with :func:`public_camera_dict`, which excludes credentials and only
exposes the ONVIF endpoint host.
"""

from __future__ import annotations

import logging
import threading
import time
import urllib.parse
from collections.abc import Callable

from pydantic import ValidationError

from ..clock import iso, now_unix
from ..config import Settings
from ..db import Database
from ..models import (
    AnalysisConfig,
    Camera,
    CameraStatus,
    CameraStatusKind,
    OnvifConfig,
    StreamConfig,
    datetime_from_unix,
)
from .source import get_source_kind, source_kinds

log = logging.getLogger(__name__)

_UPDATABLE_KEYS = {
    "name",
    "enabled",
    "location",
    "tags",
    "analysis",
    "stream",
    "onvif",
    "source_url",
}

#: ``set_status_stats`` writes to SQLite at most once per this interval per
#: camera (the engine calls it on every analysis tick, ~8-15 Hz per camera).
#: State transitions and API mutations persist immediately regardless.
_STATUS_PERSIST_SECONDS = 1.0

_INSERT_SQL = """
INSERT INTO cameras (
  id, name, source_kind, source_url, enabled, location, tags_json,
  onvif_json, analysis_json, stream_json, status_json, revision, created_at, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
  name=excluded.name,
  source_kind=excluded.source_kind,
  source_url=excluded.source_url,
  enabled=excluded.enabled,
  location=excluded.location,
  tags_json=excluded.tags_json,
  onvif_json=excluded.onvif_json,
  analysis_json=excluded.analysis_json,
  stream_json=excluded.stream_json,
  status_json=excluded.status_json,
  revision=excluded.revision,
  updated_at=excluded.updated_at
"""


class RevisionConflict(Exception):
    """Raised when an update carries a stale ``revision`` value."""


def _validated(model_cls, payload, field_name: str):
    """Validate a partial dict payload into a pydantic model (ValueError on bad)."""
    if payload is None:
        return model_cls()
    if not isinstance(payload, dict):
        raise ValueError(f"invalid {field_name}: expected an object, got {type(payload).__name__}")
    try:
        return model_cls(**payload)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first.get("loc", ()))
        raise ValueError(
            f"invalid {field_name}: {loc}: {first.get('msg', 'invalid value')}"
        ) from None


def _to_bool(value, field_name: str) -> bool:
    """Coerce a patch value to bool (accepts bools and 'true'/'false'/0/1)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0", "yes", "no"):
        return value.strip().lower() in ("true", "1", "yes")
    raise ValueError(f"invalid {field_name}: expected a boolean")


def _row_to_camera(row) -> Camera:
    """Materialize a Camera model from a ``cameras`` table row."""
    onvif_raw = Database.loads(row["onvif_json"], None)
    return Camera(
        id=row["id"],
        name=row["name"],
        source_kind=row["source_kind"],
        source_url=row["source_url"],
        enabled=bool(row["enabled"]),
        location=row["location"],
        tags=Database.loads(row["tags_json"], []) or [],
        onvif=OnvifConfig(**onvif_raw) if onvif_raw else None,
        analysis=AnalysisConfig(**(Database.loads(row["analysis_json"], {}) or {})),
        stream=StreamConfig(**(Database.loads(row["stream_json"], {}) or {})),
        status=CameraStatus(**(Database.loads(row["status_json"], {}) or {})),
        revision=int(row["revision"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _endpoint_host(endpoint: str | None) -> str | None:
    """Extract the host part of an ONVIF endpoint URL (no credentials path)."""
    if not endpoint:
        return None
    try:
        parts = urllib.parse.urlsplit(endpoint)
        host = parts.hostname or parts.netloc or None
    except ValueError:  # pragma: no cover - malformed endpoint
        return None
    return host


def public_camera_dict(camera: Camera) -> dict:
    """Serialize a camera into the public API shape.

    Excludes ONVIF credentials entirely; ONVIF cameras expose only the
    endpoint host (``onvif_endpoint``) and booleans (``has_onvif``, ``ptz``).
    Timestamps are RFC 3339 strings via :func:`nanovision.clock.iso`.
    """
    status = camera.status
    onvif = camera.onvif
    out = {
        "id": camera.id,
        "name": camera.name,
        "source_kind": camera.source_kind,
        "enabled": camera.enabled,
        "location": camera.location,
        "tags": list(camera.tags),
        "analysis": camera.analysis.model_dump(),
        "stream": camera.stream.model_dump(),
        "status": {
            "state": camera.display_status(),
            "detail": status.detail,
            "fps_capture": round(float(status.fps_capture), 2),
            "fps_inference": round(float(status.fps_inference), 2),
            "last_frame_at": iso(datetime_from_unix(status.last_frame_at))
            if status.last_frame_at > 0
            else None,
        },
        "has_onvif": onvif is not None,
        "ptz": bool(onvif and onvif.ptz),
        "onvif_endpoint": _endpoint_host(onvif.endpoint) if onvif else None,
        "revision": camera.revision,
        "created_at": iso(datetime_from_unix(camera.created_at)),
        "updated_at": iso(datetime_from_unix(camera.updated_at)),
    }
    if camera.source_kind != "onvif":
        out["source_url"] = camera.source_url
    return out


class CameraRegistry:
    """CRUD + persistence + live status for cameras.

    Reads are served from an in-memory dict loaded by :meth:`load`; every
    mutation persists to the ``cameras`` table immediately.
    """

    def __init__(self, db: Database, settings: Settings, max_cameras: int | None = None) -> None:
        self._db = db
        self._settings = settings
        self._max_cameras = (
            int(max_cameras) if max_cameras is not None else int(settings.max_cameras)
        )
        self._lock = threading.RLock()
        self._cameras: dict[str, Camera] = {}
        # Stats-write coalescing state (monotonic timestamps per camera id and
        # the set of cameras whose stats changed but are not yet on disk).
        self._status_persisted_at: dict[str, float] = {}
        self._status_pending: set[str] = set()

    # -- loading -------------------------------------------------------------

    def load(self) -> None:
        """Read all camera rows from the database into memory."""
        rows = self._db.query("SELECT * FROM cameras ORDER BY created_at")
        with self._lock:
            self._cameras = {}
            self._status_persisted_at = {}
            self._status_pending = set()
            for row in rows:
                try:
                    cam = _row_to_camera(row)
                except (ValidationError, KeyError, ValueError) as exc:
                    log.error("skipping malformed camera row %s: %s", row["id"], exc)
                    continue
                self._cameras[cam.id] = cam
        log.info("loaded %d camera(s) from database", len(self._cameras))

    # -- reads ---------------------------------------------------------------

    def list(self) -> list[Camera]:
        """All cameras ordered by creation time."""
        with self._lock:
            return sorted(self._cameras.values(), key=lambda c: (c.created_at, c.id))

    def get(self, camera_id: str) -> Camera | None:
        """Camera by id, or None."""
        with self._lock:
            return self._cameras.get(camera_id)

    def exists(self, camera_id: str) -> bool:
        """True when the camera id is registered."""
        with self._lock:
            return camera_id in self._cameras

    def count(self) -> int:
        """Number of registered cameras."""
        with self._lock:
            return len(self._cameras)

    # -- validation helpers --------------------------------------------------

    @staticmethod
    def _clean_name(name) -> str:
        if not isinstance(name, str):
            raise ValueError("name must be a non-empty string")
        name = name.strip()
        if not name:
            raise ValueError("name must be a non-empty string")
        if len(name) > 120:
            raise ValueError("name must be at most 120 characters")
        return name

    def _ensure_unique_name(self, name: str, exclude_id: str | None = None) -> None:
        for cam in self._cameras.values():
            if cam.id != exclude_id and cam.name.casefold() == name.casefold():
                raise ValueError(f"name already exists: {name!r}")

    @staticmethod
    def _clean_tags(tags) -> list[str]:
        if tags is None:
            return []
        if not isinstance(tags, (list, tuple)):
            raise ValueError("invalid tags: expected a list of strings")
        out = []
        for tag in tags:
            if not isinstance(tag, str):
                raise ValueError("invalid tags: expected a list of strings")
            tag = tag.strip()
            if tag:
                out.append(tag)
        return out

    def _validate_source(
        self, kind: str, source_url, onvif_payload
    ) -> tuple[str, OnvifConfig | None]:
        """Validate kind-specific source fields; returns (source_url, onvif).

        ``rtsp`` needs a non-empty URL, ``onvif`` needs an ``onvif`` block with
        an endpoint (the stream URI may be resolved later by a probe), and any
        other kind delegates to the validator registered alongside its source
        builder (:func:`nanovision.cameras.source.register_source_kind`).
        """
        onvif: OnvifConfig | None = None
        if onvif_payload is not None:
            if kind != "onvif":
                raise ValueError("onvif config only applies to onvif cameras")
            onvif = _validated(OnvifConfig, onvif_payload, "onvif")
        if kind == "rtsp":
            url = str(source_url).strip() if source_url else ""
            if not url:
                raise ValueError("source_url is required for rtsp cameras")
            return url, onvif
        if kind == "onvif":
            # Stream URI may be resolved later; the endpoint is required.
            if onvif is None or not onvif.endpoint or not str(onvif.endpoint).strip():
                raise ValueError(
                    "onvif cameras require an 'onvif' object with a non-empty 'endpoint'"
                )
            url = str(source_url).strip() if source_url else (onvif.stream_uri or "")
            return url, onvif
        custom = get_source_kind(kind)
        if custom is None:
            raise ValueError(
                f"unknown source_kind: {kind!r} (expected one of {', '.join(source_kinds())})"
            )
        if custom.validate is not None:
            return str(custom.validate(source_url, onvif_payload)), onvif
        return (str(source_url).strip() if source_url else ""), onvif

    # -- mutations -----------------------------------------------------------

    def _locked_update(self, camera_id: str, mutator: Callable[[Camera], Camera]) -> Camera:
        """Snapshot + mutate + persist under one lock (no lost updates).

        ``mutator`` receives the current model snapshot and returns the updated
        one; it runs inside the registry lock, so concurrent read-modify-write
        cycles can never interleave. Exceptions from the mutator abort the
        update without touching in-memory or on-disk state.
        """
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is None:
                raise KeyError(f"camera {camera_id} not found")
            updated = mutator(cam)
            self._cameras[camera_id] = updated
            self._persist(updated)
        return updated

    def create(self, data: dict) -> Camera:
        """Create a camera from an API POST payload. Persists the row.

        Raises:
            ValueError: with a clear message on unknown ``source_kind``,
                missing/invalid fields, duplicate names, invalid
                analysis/stream/onvif payloads, or when ``max_cameras``
                is exceeded.
        """
        if not isinstance(data, dict):
            raise ValueError("camera payload must be an object")
        name = self._clean_name(data.get("name"))
        kind = data.get("source_kind")
        kinds = source_kinds()
        if kind not in kinds:
            raise ValueError(f"unknown source_kind: {kind!r} (expected one of {', '.join(kinds)})")
        source_url, onvif = self._validate_source(kind, data.get("source_url"), data.get("onvif"))
        analysis = _validated(AnalysisConfig, data.get("analysis"), "analysis")
        stream = _validated(StreamConfig, data.get("stream"), "stream")
        enabled = _to_bool(data.get("enabled", True), "enabled")
        location = str(data.get("location") or "").strip()
        tags = self._clean_tags(data.get("tags"))

        with self._lock:
            self._ensure_unique_name(name)
            if self.count() >= self._max_cameras:
                raise ValueError(f"camera limit reached ({self._max_cameras})")
            try:
                camera = Camera(
                    name=name,
                    source_kind=kind,
                    source_url=source_url,
                    enabled=enabled,
                    location=location,
                    tags=tags,
                    onvif=onvif,
                    analysis=analysis,
                    stream=stream,
                )
            except ValidationError as exc:
                first = exc.errors()[0]
                loc = ".".join(str(p) for p in first.get("loc", ()))
                raise ValueError(
                    f"invalid camera payload: {loc}: {first.get('msg', 'invalid value')}"
                ) from None
            self._cameras[camera.id] = camera
            self._persist(camera)
        log.info("created camera %s (%s %s)", camera.id, camera.source_kind, camera.name)
        return camera

    def update(self, camera_id: str, patch: dict, revision: int | None = None) -> Camera:
        """Apply a partial update (API PATCH). Bumps revision and updated_at.

        The whole snapshot -> validate -> mutate -> persist cycle runs under
        the registry lock (via :meth:`_locked_update`) so concurrent PATCHes
        can never lose an update: every successful call bumps the revision by
        exactly one and persisted rows match in-memory state.

        Args:
            camera_id: camera to update.
            patch: allowed keys are ``name, enabled, location, tags,
                analysis`` (partial, merged), ``stream`` (partial, merged),
                ``onvif`` (full replacement) and ``source_url`` (rtsp cameras
                only).
            revision: when not None, must match the current revision, else
                :class:`RevisionConflict` is raised.

        Raises:
            KeyError: unknown camera id.
            RevisionConflict: stale revision.
            ValueError: invalid patch.
        """
        if not isinstance(patch, dict):
            raise ValueError("patch must be an object")
        unknown = set(patch) - _UPDATABLE_KEYS
        if unknown:
            raise ValueError(f"unknown field(s): {', '.join(sorted(unknown))}")

        def mutate(cam: Camera) -> Camera:
            if revision is not None and int(revision) != cam.revision:
                raise RevisionConflict(
                    f"revision mismatch: expected {cam.revision}, got {revision}"
                )
            update: dict = {}
            if "name" in patch:
                name = self._clean_name(patch["name"])
                self._ensure_unique_name(name, exclude_id=camera_id)
                update["name"] = name
            if "enabled" in patch:
                update["enabled"] = _to_bool(patch["enabled"], "enabled")
            if "location" in patch:
                update["location"] = str(patch["location"] or "").strip()
            if "tags" in patch:
                update["tags"] = self._clean_tags(patch["tags"])
            if "analysis" in patch:
                payload = patch["analysis"]
                if not isinstance(payload, dict):
                    raise ValueError("invalid analysis: expected an object")
                update["analysis"] = _validated(
                    AnalysisConfig, {**cam.analysis.model_dump(), **payload}, "analysis"
                )
            if "stream" in patch:
                payload = patch["stream"]
                if not isinstance(payload, dict):
                    raise ValueError("invalid stream: expected an object")
                update["stream"] = _validated(
                    StreamConfig, {**cam.stream.model_dump(), **payload}, "stream"
                )
            if "onvif" in patch:
                if cam.source_kind != "onvif":
                    raise ValueError("onvif config only applies to onvif cameras")
                update["onvif"] = _validated(OnvifConfig, patch["onvif"], "onvif")
            if "source_url" in patch:
                # Only manual stream sources can be edited in place; ONVIF
                # stream URIs are resolved through the probe flow instead.
                if cam.source_kind != "rtsp":
                    raise ValueError(
                        f"source_url can only be edited for rtsp cameras, not {cam.source_kind}"
                    )
                url = str(patch["source_url"] or "").strip()
                if not url:
                    raise ValueError(f"source_url is required for {cam.source_kind} cameras")
                update["source_url"] = url

            update["revision"] = cam.revision + 1
            update["updated_at"] = now_unix()
            return cam.model_copy(update=update)

        updated = self._locked_update(camera_id, mutate)
        log.info("updated camera %s (revision %d)", camera_id, updated.revision)
        return updated

    def apply_onvif_probe(self, camera_id: str, probe_update: dict) -> Camera:
        """Merge an ONVIF probe result into the camera (locked, persisted).

        Only the keys present in ``probe_update`` are replaced (``endpoint``,
        ``profile_token``, ``stream_uri``, ``snapshot_uri``, ``ptz``,
        ``device_info``); stored credentials are preserved. Bumps revision and
        ``updated_at`` like any other mutation. ``source_url`` tracks the
        resolved stream URI: it is backfilled when empty and updated when it
        still points at the previous stream URI, so a profile switch (e.g.
        H.265 main -> H.264 sub stream) restarts capture on the new profile.

        Raises:
            KeyError: unknown camera id.
            ValueError: camera is not an onvif camera.
        """
        allowed = {
            "endpoint",
            "profile_token",
            "stream_uri",
            "snapshot_uri",
            "ptz",
            "device_info",
        }

        def mutate(cam: Camera) -> Camera:
            if cam.source_kind != "onvif" or cam.onvif is None:
                raise ValueError("onvif config only applies to onvif cameras")
            old_stream = cam.onvif.stream_uri
            merged = {
                **cam.onvif.model_dump(),
                **{k: v for k, v in probe_update.items() if k in allowed},
            }
            onvif = OnvifConfig(**merged)
            update: dict = {
                "onvif": onvif,
                "revision": cam.revision + 1,
                "updated_at": now_unix(),
            }
            if onvif.stream_uri and (not cam.source_url or cam.source_url == old_stream):
                update["source_url"] = onvif.stream_uri
            return cam.model_copy(update=update)

        return self._locked_update(camera_id, mutate)

    def delete(self, camera_id: str) -> None:
        """Remove a camera. Raises KeyError when missing.

        Deleting dependent rules is the caller's responsibility.
        """
        with self._lock:
            if camera_id not in self._cameras:
                raise KeyError(f"camera {camera_id} not found")
            del self._cameras[camera_id]
            self._status_persisted_at.pop(camera_id, None)
            self._status_pending.discard(camera_id)
        self._db.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
        log.info("deleted camera %s", camera_id)

    # -- live status ---------------------------------------------------------

    def public_camera_dict(self, camera: Camera | str) -> dict:
        """Instance flavor of :func:`public_camera_dict`.

        The API serializers (``server.deps.serialize_camera``) and WebSocket
        ``camera.status`` payloads prefer this instance method when present.
        Accepts a ``Camera`` model or an id and returns the same public shape
        as the module-level function.
        """
        if isinstance(camera, str):
            resolved = self.get(camera)
            if resolved is None:
                raise KeyError(f"camera {camera} not found")
            camera = resolved
        return public_camera_dict(camera)

    def set_status(self, camera_id: str, state: str, detail: str = "") -> None:
        """Update the camera's live status (state + detail) and persist it.

        The whole snapshot -> mutate -> persist cycle runs under one lock
        (see :meth:`_locked_update`). ``since`` resets only when the state
        actually changes; FPS counters and ``last_frame_at`` are preserved
        (see ``set_status_stats``).
        """
        state_names = CameraStatusKind.__args__  # type: ignore[attr-defined]
        if state not in state_names:
            raise ValueError(f"unknown camera state: {state!r}")

        def mutate(cam: Camera) -> Camera:
            prev = cam.status
            status = CameraStatus(
                state=state,
                detail=str(detail or ""),
                since=now_unix() if state != prev.state else prev.since,
                fps_capture=prev.fps_capture,
                fps_inference=prev.fps_inference,
                last_frame_at=prev.last_frame_at,
            )
            # The full row (including any coalesced stats) is now on disk.
            self._status_pending.discard(camera_id)
            return cam.model_copy(update={"status": status})

        self._locked_update(camera_id, mutate)

    def set_status_stats(
        self,
        camera_id: str,
        fps_capture: float | None = None,
        fps_inference: float | None = None,
        last_frame_at: float | None = None,
    ) -> None:
        """Update the numeric status counters (FPS, last frame time) only.

        The in-memory model always reflects the new values, but SQLite
        persistence is coalesced to at most one row write per camera per
        :data:`_STATUS_PERSIST_SECONDS` — the engine calls this on every
        analysis tick, so writing the full row each time would amplify
        SQLite traffic far beyond the useful data rate. Pending stats are
        written by the next eligible call or by :meth:`flush_pending`.
        """
        with self._lock:
            cam = self._cameras.get(camera_id)
            if cam is None:
                raise KeyError(f"camera {camera_id} not found")
            prev = cam.status
            status = prev.model_copy(
                update={
                    "fps_capture": float(fps_capture)
                    if fps_capture is not None
                    else prev.fps_capture,
                    "fps_inference": float(fps_inference)
                    if fps_inference is not None
                    else prev.fps_inference,
                    "last_frame_at": float(last_frame_at)
                    if last_frame_at is not None
                    else prev.last_frame_at,
                }
            )
            updated = cam.model_copy(update={"status": status})
            self._cameras[camera_id] = updated
            now = time.monotonic()
            if now - self._status_persisted_at.get(camera_id, 0.0) >= _STATUS_PERSIST_SECONDS:
                self._persist(updated)
                self._status_persisted_at[camera_id] = now
                self._status_pending.discard(camera_id)
            else:
                self._status_pending.add(camera_id)

    # -- pending writes --------------------------------------------------------

    def flush_pending(self) -> None:
        """Persist cameras whose coalesced stats have not reached SQLite yet.

        Called at server shutdown so the last per-camera stats survive a
        restart; the coalescing window otherwise delays them by up to one
        second, which is acceptable while the process keeps running.
        """
        with self._lock:
            pending = [self._cameras[cid] for cid in self._status_pending if cid in self._cameras]
            self._status_pending.clear()
            for camera in pending:
                self._persist(camera)
                self._status_persisted_at[camera.id] = time.monotonic()
        if pending:
            log.debug("flushed pending status for %d camera(s)", len(pending))

    # -- persistence ---------------------------------------------------------

    def _persist(self, camera: Camera) -> None:
        """Upsert a camera row (status_json carries the live status)."""
        self._db.execute(
            _INSERT_SQL,
            (
                camera.id,
                camera.name,
                camera.source_kind,
                camera.source_url,
                1 if camera.enabled else 0,
                camera.location,
                Database.dumps(camera.tags),
                Database.dumps(camera.onvif.model_dump()) if camera.onvif else None,
                Database.dumps(camera.analysis.model_dump()),
                Database.dumps(camera.stream.model_dump()),
                Database.dumps(camera.status.model_dump()),
                camera.revision,
                camera.created_at,
                camera.updated_at,
            ),
        )
