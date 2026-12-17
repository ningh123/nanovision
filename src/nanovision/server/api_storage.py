"""Storage endpoints: usage, runtime cleanup rules, manual cleanup, sweep.

All handlers are async and offload the blocking SQLite/filesystem work in
``server/storage_ops.py`` to worker threads. Shapes are documented in
``docs/API.md`` ("Storage & cleanup").
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, Depends, Query

from nanovision.config import Settings

from . import storage_ops
from .auth import require_auth
from .deps import AppState, api_error, app_state

log = logging.getLogger(__name__)


def _error_message(exc: Exception) -> str:
    return str(exc) or "request failed"


def build_router(settings: Settings) -> APIRouter:
    """Build the /storage router with token auth applied router-wide."""
    router = APIRouter(
        prefix="/storage",
        tags=["storage"],
        dependencies=[Depends(require_auth(settings))],
    )

    @router.get("/usage")
    async def storage_usage(
        state: Annotated[AppState, Depends(app_state)],
        camera_id: Annotated[str | None, Query()] = None,
    ):
        """Global storage usage (+ optional per-camera counts/bytes)."""
        try:
            return await anyio.to_thread.run_sync(
                storage_ops.storage_usage, settings, state, camera_id
            )
        except KeyError as exc:
            return api_error(404, "not_found", _error_message(exc).strip("'\""))
        except storage_ops.StorageValidationError as exc:
            return api_error(400, "validation_failed", _error_message(exc))
        except Exception:
            log.exception("storage usage failed")
            return api_error(500, "internal_error", "storage usage failed")

    @router.get("/rules")
    async def get_storage_rules(state: Annotated[AppState, Depends(app_state)]):
        """Runtime automatic-cleanup rules (defaults when never saved)."""
        try:
            return await anyio.to_thread.run_sync(storage_ops.load_rules, state.db)
        except Exception:
            log.exception("storage rules read failed")
            return api_error(500, "internal_error", "storage rules read failed")

    @router.put("/rules")
    async def put_storage_rules(
        body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]
    ):
        """Validate/merge partial runtime rules, persist and wake the worker."""
        try:
            saved = await anyio.to_thread.run_sync(storage_ops.save_rules, state.db, body)
        except storage_ops.StorageValidationError as exc:
            return api_error(400, "validation_failed", _error_message(exc))
        except Exception:
            log.exception("storage rules update failed")
            return api_error(500, "internal_error", "storage rules update failed")
        storage_ops.wake_retention_worker(state)
        return saved

    @router.post("/cleanup")
    async def run_cleanup(
        state: Annotated[AppState, Depends(app_state)],
        body: dict[str, Any] | None = None,
    ):
        """Manual cleanup (events/reid/metrics/logs/orphans/vacuum)."""
        payload = body if isinstance(body, dict) else {}
        call = partial(
            storage_ops.cleanup,
            settings,
            state,
            targets=payload.get("targets"),
            before=payload.get("before"),
            all=payload.get("all", False),
            camera_id=payload.get("camera_id"),
            dry_run=payload.get("dry_run", False),
        )
        try:
            return await anyio.to_thread.run_sync(call)
        except storage_ops.StorageValidationError as exc:
            return api_error(400, "validation_failed", _error_message(exc))
        except KeyError as exc:
            return api_error(404, "not_found", _error_message(exc).strip("'\""))
        except Exception:
            log.exception("storage cleanup failed")
            return api_error(500, "internal_error", "storage cleanup failed")

    @router.post("/sweep")
    async def run_sweep(
        state: Annotated[AppState, Depends(app_state)],
        body: dict[str, Any] | None = None,
    ):
        """Apply the saved runtime cleanup rules immediately."""
        payload = body if isinstance(body, dict) else {}
        dry_run = payload.get("dry_run", False)
        if not isinstance(dry_run, bool):
            return api_error(400, "validation_failed", "dry_run must be a boolean")
        call = partial(storage_ops.sweep, settings, state, dry_run=dry_run)
        try:
            return await anyio.to_thread.run_sync(call)
        except storage_ops.StorageValidationError as exc:
            return api_error(400, "validation_failed", _error_message(exc))
        except KeyError as exc:
            return api_error(404, "not_found", _error_message(exc).strip("'\""))
        except Exception:
            log.exception("storage sweep failed")
            return api_error(500, "internal_error", "storage sweep failed")

    return router
