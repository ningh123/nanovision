"""Per-tile WebSocket JPEG stream: ``GET /api/v1/cameras/{id}/stream.ws``.

Live-wall tiles receive annotated JPEG frames over a WebSocket instead of an
``<img src=".../stream.mjpeg">`` multipart response. Browsers cap concurrent
HTTP/1.1 connections per origin (6 in Chrome), so a 6+ tile MJPEG wall starves
every REST call and lazy module import on the same origin. WebSockets do not
share that cap, which keeps the Live wall responsive at 9/16 layouts.

Auth mirrors ``/api/v1/ws`` (bearer header or ``?token=``). Query parameters:
``overlay=1|0`` (default 1) and optional ``max_fps`` (clamped 1..30; defaults
to the camera stream target fps). Each binary message is one self-contained
JPEG frame.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import APIRouter
from fastapi.websockets import WebSocket, WebSocketDisconnect

from nanovision.config import Settings

from .auth import ws_authorized
from .deps import AppState

log = logging.getLogger(__name__)


def build_router(settings: Settings) -> APIRouter:
    """Build the tile WebSocket stream router (mounted under ``/api/v1``)."""
    router = APIRouter(tags=["stream"])

    @router.websocket("/cameras/{camera_id}/stream.ws")
    async def stream_ws(websocket: WebSocket, camera_id: str) -> None:
        await websocket.accept()
        if not ws_authorized(websocket, settings):
            await websocket.close(code=1008, reason="unauthorized")
            return
        state: AppState | None = getattr(websocket.app.state, "nanovision", None)
        if state is None:
            await websocket.close(code=1011, reason="server not initialized")
            return
        registry = state.registry
        if registry is None:
            await websocket.close(code=1011, reason="camera registry unavailable")
            return
        try:
            camera = await asyncio.to_thread(registry.get, camera_id)
        except Exception:
            camera = None
        if camera is None:
            await websocket.close(code=1008, reason="camera not found")
            return

        query = websocket.query_params
        annotated = (query.get("overlay") or "1") != "0"
        raw_fps = query.get("max_fps")
        max_fps: float | None = None
        if raw_fps:
            try:
                max_fps = float(raw_fps)
            except (TypeError, ValueError):
                max_fps = None
        if max_fps is None:
            stream_cfg = getattr(camera, "stream", None)
            target = getattr(stream_cfg, "target_fps", 12.0) if stream_cfg is not None else 12.0
            try:
                max_fps = float(target)
            except (TypeError, ValueError):
                max_fps = 12.0
        max_fps = max(1.0, min(30.0, max_fps or 12.0))

        hub = state.stream_hub
        handle = hub.attach(camera_id, annotated=annotated)

        async def pump() -> None:
            try:
                async for jpeg in hub.stream_jpegs(camera_id, handle, max_fps=max_fps):
                    await websocket.send_bytes(jpeg)
            except (WebSocketDisconnect, asyncio.CancelledError):
                raise
            except Exception:
                log.debug("stream.ws send failed for camera %s", camera_id, exc_info=True)

        async def drain() -> None:
            try:
                while True:
                    await websocket.receive_text()
            except WebSocketDisconnect:
                return
            except Exception:
                return

        pump_task = asyncio.create_task(pump())
        drain_task = asyncio.create_task(drain())
        try:
            done, pending = await asyncio.wait(
                {pump_task, drain_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            for task in pending:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            for task in done:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    task.result()
        finally:
            hub.detach(camera_id, handle)
            for task in (pump_task, drain_task):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

    return router
