"""Camera endpoints: CRUD, MJPEG stream, snapshot, detections, PTZ, source test.

SPEC section 4. Engine hooks (``camera_added`` / ``camera_updated`` /
``camera_removed``) fire after successful registry mutations.
"""

from __future__ import annotations

import asyncio
import logging
import urllib.parse
from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import StreamingResponse

from nanovision.config import Settings

from . import storage_ops
from .auth import require_auth
from .deps import (
    AppState,
    api_error,
    app_state,
    require_component,
    serialize_camera,
)
from .streaming import StreamHub

log = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 8.0


def _camera_or_error(state: AppState, camera_id: str):
    """Fetch a camera or return a 404 error response."""
    camera = state.registry.get(camera_id)
    if camera is None:
        return None, api_error(404, "not_found", f"camera {camera_id!r} not found")
    return camera, None


def _engine_hook(state: AppState, name: str, *args: Any) -> None:
    """Best-effort engine notification; never breaks the request."""
    engine = state.engine
    if engine is None:
        return
    hook = getattr(engine, name, None)
    if hook is None:
        return
    try:
        hook(*args)
    except Exception:
        log.exception("engine hook %s failed", name)


_CODEC_FOURCC_LABELS = {
    "h264": "H.264",
    "avc1": "H.264",
    "x264": "H.264",
    "hevc": "H.265",
    "h265": "H.265",
    "hvc1": "H.265",
    "hev1": "H.265",
    "mjpg": "MJPEG",
    "jpeg": "MJPEG",
    "mp4v": "MPEG-4",
}


def _redact_target(target: str) -> str:
    """Strip credentials from a URL for error messages/logs (rtsp://u:p@host -> host)."""
    try:
        parts = urllib.parse.urlsplit(target)
    except ValueError:
        return target
    if not parts.scheme or parts.hostname is None:
        return target
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = f"{host}:{port}" if port else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _codec_label(fourcc: str) -> str:
    """Friendly codec name from OpenCV's FOURCC string (h264 -> H.264, hevc -> H.265)."""
    cleaned = fourcc.strip("\x00 ").strip().lower()
    if not cleaned:
        return ""
    return _CODEC_FOURCC_LABELS.get(cleaned, cleaned.upper())


def _probe_capture(target: str) -> dict[str, Any]:
    """Open a media source with OpenCV and decode one frame (sync, thread).

    Returns width/height/fps plus a friendly ``codec`` label when OpenCV can
    report the FOURCC (both H.264 and H.265 sources decode through the FFmpeg
    backend). Errors never echo credentials embedded in the URL.
    """
    import cv2  # lazy: heavy import

    cap = cv2.VideoCapture(target)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"could not open source: {_redact_target(target)}")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("source opened but no frame could be decoded")
        height, width = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)) if fourcc_int else ""
        detail: dict[str, Any] = {
            "opened": True,
            "width": int(width),
            "height": int(height),
            "fps": round(fps, 2),
        }
        codec = _codec_label(fourcc)
        if codec:
            detail["codec"] = codec
        return detail
    finally:
        cap.release()


async def _probe_media(target: str) -> dict[str, Any]:
    """Probe an RTSP URL with a hard timeout."""
    redacted = _redact_target(target)
    try:
        detail = await asyncio.wait_for(
            anyio.to_thread.run_sync(_probe_capture, target), timeout=_PROBE_TIMEOUT_S
        )
        return {"ok": True, "detail": detail}
    except TimeoutError:
        return {
            "ok": False,
            "error": {"code": "timeout", "message": f"probe timed out after {_PROBE_TIMEOUT_S:.0f}s"},
        }
    except ImportError:
        return {
            "ok": False,
            "error": {"code": "dependency_unavailable", "message": "OpenCV is not installed"},
        }
    except Exception as exc:
        message = str(exc)
        if target and target != redacted:
            message = message.replace(target, redacted)
        return {"ok": False, "error": {"code": "probe_failed", "message": message}}


async def _ptz_command(state: AppState, camera_id: str, operation: str, body: dict[str, Any]):
    """Shared PTZ plumbing: capability check + OnvifClient dispatch."""
    camera, err = _camera_or_error(state, camera_id)
    if err is not None:
        return err
    onvif = camera.onvif
    if onvif is None or not onvif.ptz:
        return api_error(
            501, "unsupported_capability", f"camera {camera_id!r} has no PTZ capability"
        )
    try:
        from nanovision.cameras.onvif_client import OnvifClient  # lazy import
    except ImportError:
        return api_error(503, "dependency_unavailable", "ONVIF support is not installed")

    client = OnvifClient(onvif)
    try:
        if operation == "move":
            def clamp(v: float) -> float:
                return max(-1.0, min(1.0, float(v)))

            await client.ptz_continuous(
                clamp(body.get("pan_speed", 0.0)),
                clamp(body.get("tilt_speed", 0.0)),
                clamp(body.get("zoom_speed", 0.0)),
            )
        elif operation == "stop":
            await client.ptz_stop()
        elif operation == "preset":
            preset_token = body.get("preset_token")
            if not preset_token:
                return api_error(400, "validation_failed", "preset_token is required")
            await client.ptz_goto_preset(str(preset_token))
        return {"ok": True}
    except Exception as exc:
        log.warning("PTZ %s failed for camera %s: %s", operation, camera_id, exc)
        return api_error(502, "onvif_error", f"PTZ command failed: {exc}")
    finally:
        client.close()


async def _ptz_presets(state: AppState, camera_id: str):
    """List the camera's REAL ONVIF presets (``GetPresets`` via the PTZ service).

    Error contract: 404 unknown id, 400 ``not_onvif`` for non-ONVIF cameras,
    501 ``unsupported_capability`` when the camera has no PTZ, 502
    ``onvif_error`` on ONVIF failure.
    """
    camera, err = _camera_or_error(state, camera_id)
    if err is not None:
        return err
    onvif = camera.onvif
    if onvif is None:
        return api_error(400, "not_onvif", f"camera {camera_id!r} is not an ONVIF camera")
    if not onvif.ptz:
        return api_error(
            501, "unsupported_capability", f"camera {camera_id!r} has no PTZ capability"
        )
    try:
        from nanovision.cameras.onvif_client import OnvifClient  # lazy import
    except ImportError:
        return api_error(503, "dependency_unavailable", "ONVIF support is not installed")

    client = OnvifClient(onvif)
    try:
        presets = await client.ptz_get_presets()
        return {"items": presets, "total": len(presets)}
    except Exception as exc:
        log.warning("PTZ presets failed for camera %s: %s", camera_id, exc)
        return api_error(502, "onvif_error", f"PTZ preset lookup failed: {exc}")
    finally:
        client.close()


def _parse_purge_flag(raw: str | None) -> bool | None:
    """Parse ``purge_data`` query value; None signals an invalid value."""
    if raw is None:
        return False
    value = str(raw).strip().lower()
    if value in ("1", "true"):
        return True
    if value in ("0", "false"):
        return False
    return None


def build_router(settings: Settings) -> APIRouter:
    """Build the /cameras router with token auth applied router-wide."""
    router = APIRouter(prefix="/cameras", tags=["cameras"], dependencies=[Depends(require_auth(settings))])

    @router.get("")
    async def list_cameras(state: Annotated[AppState, Depends(app_state)]):
        require_component(state.registry, "camera registry")
        cameras = state.registry.list()
        items = [serialize_camera(c, state.registry) for c in cameras]
        return {"items": items, "total": len(items)}

    @router.post("", status_code=201)
    async def create_camera(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        require_component(state.registry, "camera registry")
        camera = state.registry.create(body)
        _engine_hook(state, "camera_added", camera)
        return serialize_camera(camera, state.registry)

    @router.get("/test")
    async def test_source_get():
        return api_error(405, "method_not_allowed", "use POST /cameras/test")

    @router.post("/test")
    async def test_source(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        """Probe a source without saving it (``onvif`` probe or ``rtsp`` decode test)."""
        kind = body.get("source_kind")
        url = str(body.get("source_url") or "")
        if kind == "onvif":
            cfg = body.get("onvif") or {}
            endpoint = cfg.get("endpoint") or url
            if not endpoint:
                return {
                    "ok": False,
                    "error": {"code": "missing_endpoint", "message": "onvif endpoint is required"},
                }
            try:
                from nanovision.cameras.onvif_client import probe_onvif  # lazy import
            except ImportError:
                return {
                    "ok": False,
                    "error": {"code": "dependency_unavailable", "message": "ONVIF support is not installed"},
                }
            kwargs: dict[str, Any] = {}
            profile_token = cfg.get("profile_token")
            if isinstance(profile_token, str) and profile_token.strip():
                kwargs["profile_token"] = profile_token.strip()
            result = await probe_onvif(
                str(endpoint),
                str(cfg.get("username") or ""),
                str(cfg.get("password") or ""),
                **kwargs,
            )
            if getattr(result, "ok", False):
                detail = result.model_dump(exclude={"ok", "error"}) if hasattr(result, "model_dump") else {"raw": str(result)}
                return {"ok": True, "detail": detail}
            message = getattr(result, "error", None) or "ONVIF probe failed"
            return {"ok": False, "error": {"code": "probe_failed", "message": str(message)}}
        if kind == "rtsp":
            if not url:
                return api_error(400, "validation_failed", "source_url is required for rtsp sources")
            return await _probe_media(url)
        return api_error(400, "validation_failed", f"unsupported source_kind: {kind!r}")

    @router.get("/{camera_id}")
    async def get_camera(camera_id: str, state: Annotated[AppState, Depends(app_state)]):
        require_component(state.registry, "camera registry")
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        return serialize_camera(camera, state.registry)

    @router.patch("/{camera_id}")
    async def patch_camera(camera_id: str, body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        require_component(state.registry, "camera registry")
        body = dict(body)
        revision = body.pop("revision", None)
        camera = state.registry.update(camera_id, body, revision)
        _engine_hook(state, "camera_updated", camera)
        return serialize_camera(camera, state.registry)

    @router.delete("/{camera_id}", status_code=204)
    async def delete_camera(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        purge_data: Annotated[str | None, Query()] = None,
    ):
        """Delete a camera; ``?purge_data=1|true`` cascades its stored data."""
        require_component(state.registry, "camera registry")
        purge = _parse_purge_flag(purge_data)
        if purge is None:
            return api_error(
                400, "validation_failed", "purge_data must be one of 1, true, 0, false"
            )
        state.registry.delete(camera_id)
        _engine_hook(state, "camera_removed", camera_id)
        if purge:
            try:
                await anyio.to_thread.run_sync(
                    storage_ops.purge_camera_data, settings, state, camera_id
                )
            except Exception:
                log.exception("camera %s data purge failed", camera_id)
                return api_error(500, "internal_error", "camera data purge failed")
            _engine_hook(state, "rule_changed", camera_id)
        return Response(status_code=204)

    @router.get("/{camera_id}/snapshot.jpg")
    async def snapshot_jpg(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        overlay: str = "1",
    ):
        """Latest single frame; overlay=0 serves the raw (no boxes) feed."""
        require_component(state.registry, "camera registry")
        _, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        hub: StreamHub = state.stream_hub
        jpeg = hub.latest_raw(camera_id) if overlay == "0" else hub.latest_annotated(camera_id)
        if not jpeg:
            return api_error(
                409, "camera_offline", f"camera {camera_id!r} has no frames yet"
            )
        return Response(content=jpeg, media_type="image/jpeg")

    @router.get("/{camera_id}/stream.mjpeg")
    async def stream_mjpeg(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        max_fps: Annotated[float | None, Query(gt=0)] = None,
        overlay: str = "1",
    ):
        """Multipart MJPEG live stream; overlay=0 serves the raw feed."""
        require_component(state.registry, "camera registry")
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        if max_fps is not None:
            fps = max(1.0, min(30.0, float(max_fps)))
        else:
            fps = max(1.0, min(30.0, float(camera.stream.target_fps)))
        hub: StreamHub = state.stream_hub
        annotated = overlay != "0"
        handle = hub.attach(camera_id, annotated=annotated)

        async def frame_generator():
            try:
                async for jpeg in hub.stream_jpegs(camera_id, handle, max_fps=fps):
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
            finally:
                hub.detach(camera_id, handle)

        return StreamingResponse(
            frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    @router.get("/{camera_id}/detections")
    async def latest_detections(camera_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Latest DetectionFrame for a camera, or null when none yet."""
        if state.engine is None:
            return None
        get_latest = getattr(state.engine, "latest_detections", None)
        if get_latest is None:
            return None
        try:
            dframe = get_latest(camera_id)
        except Exception:
            log.exception("latest_detections failed for camera %s", camera_id)
            return None
        return dframe.model_dump() if dframe is not None else None

    @router.post("/{camera_id}/ptz/move")
    async def ptz_move(camera_id: str, body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        return await _ptz_command(state, camera_id, "move", body)

    @router.post("/{camera_id}/ptz/stop")
    async def ptz_stop(camera_id: str, state: Annotated[AppState, Depends(app_state)]):
        return await _ptz_command(state, camera_id, "stop", {})

    @router.post("/{camera_id}/ptz/preset")
    async def ptz_preset(camera_id: str, body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        return await _ptz_command(state, camera_id, "preset", body)

    @router.get("/{camera_id}/ptz/presets")
    async def ptz_presets(camera_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Device's real preset list: ``{"items": [{token, name}], "total": N}``."""
        return await _ptz_presets(state, camera_id)

    return router
