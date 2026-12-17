"""System endpoints: ping, info, settings read-out, health."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, Depends

from nanovision import __version__
from nanovision.config import Settings

from . import storage_ops
from .auth import require_auth
from .deps import AppState, app_state

log = logging.getLogger(__name__)

#: Cap for storage directory walks so a runaway evidence directory cannot
#: stall the endpoint; sizes are under-reported (truncated) when hit.
_STORAGE_WALK_MAX_FILES = 100_000


def _device_label(resolved: str) -> str:
    """Human-friendly device name for ``/system/info``."""
    value = (resolved or "").lower()
    if value.startswith("cuda"):
        return f"NVIDIA CUDA ({resolved})"
    if value.startswith("rocm"):
        return "AMD ROCm"
    if value == "mps":
        return "Apple MPS (Metal)"
    return "CPU"


def _models_in_use(state: AppState) -> dict[str, int]:
    """Cameras per effective detector model from the engine ({} when unknown).

    The engine counts each analyzed camera by ``analysis.model`` (or the
    server default when unset); used to answer "which models are actually
    running" independently of ``settings.model``.
    """
    if state.engine is None or not hasattr(state.engine, "stats"):
        return {}
    try:
        raw = state.engine.stats().get("models_in_use") or {}
    except Exception:
        log.exception("engine.stats failed while collecting models_in_use")
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(name): int(count) for name, count in raw.items()}


def _detector_check(state: AppState) -> dict[str, Any]:
    """Best-effort detector status for ``/system/health``."""
    if state.engine is None:
        return {
            "state": "unavailable",
            "detail": "analysis engine is not available in this build",
        }
    default = str(state.model_info.get("name") or state.settings.model)
    loaded = bool(state.model_info.get("loaded"))
    models_in_use = _models_in_use(state)
    if models_in_use:
        usage = ", ".join(f"{name}: {count}" for name, count in sorted(models_in_use.items()))
        detail = f"{usage} (server default {default})"
    else:
        detail = default
    return {"state": "loaded" if loaded else "idle", "detail": detail, "models_in_use": models_in_use}


def _dir_size(path: Path, skip: Path | None = None) -> int:
    """Sum file sizes under ``path``; iterative walk with a file-count cap.

    Missing/unreadable directories yield 0 (tolerated);
    symlinks are never followed. ``skip`` excludes one subtree so nested
    groups (``snapshots/evidence`` inside ``snapshots``) are not double-counted.
    """
    skip_real = os.path.realpath(skip) if skip is not None else None
    total = 0
    scanned = 0
    stack = [str(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    scanned += 1
                    if scanned > _STORAGE_WALK_MAX_FILES:
                        log.warning("storage walk hit the %d-entry cap at %s", scanned, current)
                        return total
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
    return total


def _db_size(db_path: Path) -> int:
    """Database file size including WAL/SHM sidecars (0 when missing)."""
    total = 0
    for suffix in ("", "-wal", "-shm"):
        try:
            total += Path(str(db_path) + suffix).stat().st_size
        except OSError:
            continue
    return total


def _data_free_bytes(path: Path) -> int:
    """Free bytes on the volume holding ``path`` (nearest existing ancestor)."""
    probe = path
    while True:
        try:
            return shutil.disk_usage(probe).free
        except OSError:
            parent = probe.parent
            if parent == probe:
                return 0
            probe = parent


def _storage_usage(settings: Settings) -> dict[str, int]:
    """Per-directory usage sums from the derived ``Settings`` paths."""
    return {
        "db_bytes": _db_size(settings.db_path),
        "clips_bytes": _dir_size(settings.clips_dir),
        # evidence lives inside snapshots/ — skip it there and count separately
        "snapshots_bytes": _dir_size(settings.snapshots_dir, skip=settings.evidence_dir),
        "evidence_bytes": _dir_size(settings.evidence_dir),
        "reid_bytes": _dir_size(settings.data_dir / "reid"),
        "models_bytes": _dir_size(settings.models_dir),
        "data_free_bytes": _data_free_bytes(settings.data_dir),
    }


def build_router(settings: Settings) -> APIRouter:
    """Build the /system router with token auth applied router-wide."""
    router = APIRouter(prefix="/system", tags=["system"], dependencies=[Depends(require_auth(settings))])

    @router.get("/ping")
    async def ping() -> dict[str, bool]:
        """Liveness probe (auth-exempt)."""
        return {"pong": True}

    @router.get("/info")
    async def info(state: Annotated[AppState, Depends(app_state)]) -> dict[str, Any]:
        """Server, device, model, camera and event summary."""
        cameras = []
        if state.registry is not None:
            try:
                cameras = state.registry.list()
            except Exception:
                log.exception("registry.list failed for /system/info")
        online = sum(1 for c in cameras if c.enabled and c.status.state == "online")
        events_open = 0
        if state.event_store is not None:
            try:
                events_open = await anyio.to_thread.run_sync(state.event_store.count_open)
            except Exception:
                log.exception("event_store.count_open failed for /system/info")
        model_info = dict(state.model_info)
        model_info.setdefault("name", settings.model)
        model_info.setdefault("loaded", False)
        model_info.setdefault("classes", [])
        # ``model.name`` stays the server default; ``models_in_use`` reports
        # what the cameras actually run (e.g. {"yolo11n.pt": 4}).
        model_info["models_in_use"] = _models_in_use(state)
        return {
            "version": __version__,
            "device": {
                "requested": state.device_requested,
                "resolved": state.device_resolved,
                "name": state.device_name,
            },
            "model": model_info,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cameras": {"total": len(cameras), "online": online},
            "events_open": events_open,
            "uptime_seconds": round(time.time() - state.started_at, 3),
            "settings": {
                "max_cameras": settings.max_cameras,
                "analysis_max_fps": settings.analysis_max_fps,
            },
        }

    @router.get("/settings")
    async def settings_readout(state: Annotated[AppState, Depends(app_state)]) -> dict[str, Any]:
        """Effective server settings — a READ-ONLY view.

        ``Settings`` is a frozen dataclass built from the environment at
        process startup; this endpoint only reports what the server started
        with plus current storage usage. Runtime patching is intentionally out
        of scope — set the ``NV_*`` environment variables before startup.
        Secrets are never included: ``api_token_set`` is a boolean.
        """
        # Directory walks / DB reads are blocking I/O; keep them off the event
        # loop like the db call in /system/health.
        storage = await anyio.to_thread.run_sync(_storage_usage, settings)
        rules = await anyio.to_thread.run_sync(storage_ops.load_rules, state.db)
        return {
            "server": {
                "host": settings.host,
                "port": settings.port,
                "api_token_set": bool(settings.api_token),
                "max_cameras": settings.max_cameras,
                "log_level": settings.log_level,
                "allow_private_webhooks": bool(settings.allow_private_webhooks),
            },
            "analysis": {
                "device": {
                    "requested": state.device_requested,
                    "resolved": state.device_resolved,
                },
                "model": settings.model,
                "confidence": settings.confidence,
                "image_size": settings.image_size,
                "analysis_max_fps": settings.analysis_max_fps,
                "workers": settings.analysis_workers,
            },
            "retention": {
                "mode": "runtime",
                "rules": rules,
            },
            "media": {
                "jpeg_quality": settings.jpeg_quality,
                "clip_ring_seconds": settings.clip_ring_seconds,
                "clip_post_seconds": settings.clip_post_seconds,
                "clip_width": settings.clip_width,
                "rtsp_transport": settings.rtsp_transport,
            },
            "reid": {
                "mode": settings.reid_enabled,
                "max_tracks": settings.reid_max_tracks,
                "embedder": settings.reid_embedder,
            },
            "metrics_push": {"max_rate": settings.metrics_max_rate},
            "storage": storage,
            "paths": {"data_dir": str(settings.data_dir), "db_path": str(settings.db_path)},
        }

    @router.get("/health")
    async def health(state: Annotated[AppState, Depends(app_state)]) -> dict[str, Any]:
        """Component health: database, detector, per-camera capture status."""
        db_ok = True
        db_detail = "ok"
        try:
            row = await anyio.to_thread.run_sync(state.db.query_one, "SELECT 1 AS ok")
            db_ok = row is not None
        except Exception as exc:
            db_ok = False
            db_detail = f"{exc.__class__.__name__}: {exc}"

        detector = _detector_check(state)

        camera_checks: list[dict[str, Any]] = []
        if state.registry is not None:
            try:
                for camera in state.registry.list():
                    status = camera.status
                    camera_checks.append(
                        {
                            "id": camera.id,
                            "name": camera.name,
                            "state": status.state if camera.enabled else "disabled",
                            "detail": status.detail,
                            "fps_capture": status.fps_capture,
                            "fps_inference": status.fps_inference,
                        }
                    )
            except Exception as exc:
                camera_checks.append({"id": "-", "name": "-", "state": "error", "detail": str(exc)})

        return {
            "healthy": db_ok,
            "checks": {"db": {"ok": db_ok, "detail": db_detail}, "detector": detector, "cameras": camera_checks},
        }

    return router
