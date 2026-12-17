"""ONVIF endpoints: WS-Discovery, device probe, per-camera re-probe (SPEC 4/10).

The router carries the ``/onvif/*`` routes plus one prefix-less alias
``POST|GET /cameras/{id}/probe`` (the onvif and cameras routers merge under
``/api/v1``, so the effective path is ``/api/v1/cameras/{id}/probe``).
"""

from __future__ import annotations

import inspect
import logging
from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, Depends

from nanovision.config import Settings

from .auth import require_auth
from .deps import (
    AppState,
    api_error,
    app_state,
    require_component,
    serialize_camera,
)

log = logging.getLogger(__name__)

#: Accepted ``mode`` values for ``POST /onvif/discover``.
DISCOVERY_MODES = ("multicast", "unicast", "both")

#: Upper bound on ``targets`` (mirrors onvif_discovery.MAX_UNICAST_TARGETS).
MAX_DISCOVER_TARGETS = 16

#: Wall-clock budget for the per-camera re-probe (seconds).
PROBE_TIMEOUT_S = 8.0


def _validate_discover_body(
    payload: dict[str, Any], parse_target: Any
) -> tuple[float, str, list[tuple[str, int]]] | Any:
    """Validate a ``POST /onvif/discover`` body.

    ``parse_target`` is ``onvif_discovery.parse_unicast_target`` (injected so
    this helper stays import-light). Returns ``(timeout, mode, targets)`` with
    targets parsed to ``(host, port)`` pairs, or a ready-to-return error
    response. ``targets`` given without an explicit ``mode`` defaults to
    ``unicast`` (the camfarm/CI no-multicast case); an explicit ``mode`` wins.
    """
    payload = payload or {}
    try:
        timeout = float(payload.get("timeout", 3.0))
    except (TypeError, ValueError):
        timeout = 3.0
    timeout = max(1.0, min(10.0, timeout))

    mode = payload.get("mode")
    if mode is not None and not isinstance(mode, str):
        return api_error(400, "validation_failed", "mode must be a string")
    mode = (str(mode).strip().lower() if mode else "") or ""

    raw_targets = payload.get("targets")
    if raw_targets in (None, []):
        targets: list[tuple[str, int]] = []
    else:
        if not isinstance(raw_targets, list) or any(not isinstance(t, str) for t in raw_targets):
            return api_error(
                400, "validation_failed", "targets must be a list of 'host:port' strings"
            )
        if len(raw_targets) > MAX_DISCOVER_TARGETS:
            return api_error(
                400,
                "validation_failed",
                f"too many targets: {len(raw_targets)} (max {MAX_DISCOVER_TARGETS})",
            )
        targets = []
        for target in raw_targets:
            try:
                targets.append(parse_target(target.strip()))
            except ValueError as exc:
                return api_error(400, "validation_failed", str(exc))

    if not targets and not mode:
        mode = "multicast"
    elif targets and not mode:
        mode = "unicast"
    elif not targets and mode == "unicast":
        return api_error(400, "validation_failed", "mode 'unicast' requires at least one target")
    if targets and mode == "multicast":
        return api_error(
            400,
            "validation_failed",
            "targets require mode 'unicast' or 'both' (multicast targets the whole subnet)",
        )
    if mode and mode not in DISCOVERY_MODES:
        return api_error(
            400,
            "validation_failed",
            f"invalid mode {mode!r} (expected one of {', '.join(DISCOVERY_MODES)})",
        )
    return timeout, mode, targets


def build_router(settings: Settings) -> APIRouter:
    """Build the ONVIF router tree with token auth applied router-wide.

    Two branches merged into one prefix-less root: the ``/onvif/*`` endpoints
    and the ``/cameras/{id}/probe`` alias. Keeping the root prefix-less means
    each child keeps its own prefix, so app.py's single ``include_router``
    mounts everything under ``/api/v1``.
    """
    auth = Depends(require_auth(settings))
    onvif_router = APIRouter(prefix="/onvif", tags=["onvif"], dependencies=[auth])
    cameras_router = APIRouter(tags=["onvif"], dependencies=[auth])

    @onvif_router.post("/discover")
    async def discover(
        state: Annotated[AppState, Depends(app_state)], body: dict[str, Any] | None = None
    ):
        """WS-Discovery probe on the local network (blocking work offloaded).

        Body: ``{"timeout?", "mode?", "targets?"}`` where ``mode`` is
        ``multicast`` (default) | ``unicast`` | ``both`` and ``targets`` is a
        list of up to 16 ``host:port`` strings probed directly. Response
        ``items`` gain ``"via": "multicast"|"unicast"``.
        """
        try:
            from nanovision.cameras import onvif_discovery  # lazy import
        except ImportError:
            return api_error(
                503, "dependency_unavailable", "ONVIF discovery module is not installed"
            )

        validated = _validate_discover_body(body or {}, onvif_discovery.parse_unicast_target)
        if not isinstance(validated, tuple):
            return validated  # validation error response
        timeout, mode, target_pairs = validated

        def _discover():
            return onvif_discovery.discover_onvif(
                timeout,
                mode=mode,
                # Already validated -> pass pre-parsed (host, port) tuples.
                unicast_targets=target_pairs or None,
            )

        try:
            devices = await anyio.to_thread.run_sync(_discover)
            if inspect.isawaitable(devices):  # module shipped an async impl instead
                devices = await devices
        except Exception as exc:
            log.warning("ONVIF discovery failed: %s", exc)
            return api_error(502, "discovery_failed", f"discovery failed: {exc}")
        devices = list(devices or [])
        return {"items": devices, "total": len(devices)}

    @onvif_router.post("/probe")
    async def probe(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        """Probe one ONVIF endpoint: device info, profiles, PTZ capability.

        Optional ``profile_token`` selects which media profile's stream and
        snapshot URIs are resolved into ``stream_uri`` / ``snapshot_uri``
        (default: the first profile). The result's ``profile_token`` reports
        the profile the URIs belong to.
        """
        endpoint = body.get("endpoint")
        if not endpoint:
            return api_error(400, "validation_failed", "endpoint is required")
        profile_token = body.get("profile_token")
        if profile_token is not None and not isinstance(profile_token, str):
            return api_error(400, "validation_failed", "profile_token must be a string")
        try:
            from nanovision.cameras.onvif_client import probe_onvif  # lazy import
        except ImportError:
            return api_error(503, "dependency_unavailable", "ONVIF support is not installed")
        kwargs: dict[str, Any] = {}
        if profile_token:
            kwargs["profile_token"] = profile_token.strip()
        result = await probe_onvif(
            str(endpoint),
            str(body.get("username") or ""),
            str(body.get("password") or ""),
            **kwargs,
        )
        if hasattr(result, "model_dump"):
            return result.model_dump()
        return {"ok": False, "error": str(result)}

    @cameras_router.post("/cameras/{camera_id}/probe")
    @cameras_router.get("/cameras/{camera_id}/probe")
    async def probe_camera(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        body: dict[str, Any] | None = None,
    ):
        """Re-probe an adopted ONVIF camera and refresh its onvif block.

        Optional body ``{"profile_token": "..."}`` switches the camera to
        that media profile: its stream/snapshot URIs are resolved and stored
        (``GET`` uses the camera's stored ``profile_token``).

        Loads the camera from the registry (400 ``not_onvif`` for non-ONVIF
        cameras), re-runs the probe with the stored endpoint + credentials,
        then PATCHes ``onvif`` (device_info incl. profiles, stream/snapshot
        URIs, profile token, ptz flag, working endpoint) under the registry
        lock with a revision bump. Returns the updated public camera dict (no
        credentials).
        """
        require_component(state.registry, "camera registry")
        camera = state.registry.get(camera_id)
        if camera is None:
            return api_error(404, "not_found", f"camera {camera_id!r} not found")
        onvif = camera.onvif
        if camera.source_kind != "onvif" or onvif is None:
            return api_error(400, "not_onvif", f"camera {camera_id!r} is not an ONVIF camera")
        requested_token: str | None = None
        if isinstance(body, dict) and body.get("profile_token") is not None:
            raw_token = body.get("profile_token")
            if not isinstance(raw_token, str):
                return api_error(400, "validation_failed", "profile_token must be a string")
            requested_token = raw_token.strip() or None
        try:
            from nanovision.cameras.onvif_client import probe_onvif  # lazy import
        except ImportError:
            return api_error(503, "dependency_unavailable", "ONVIF support is not installed")

        token = requested_token or onvif.profile_token
        kwargs: dict[str, Any] = {}
        if token:
            kwargs["profile_token"] = token
        result = await probe_onvif(
            onvif.endpoint, onvif.username, onvif.password, timeout=PROBE_TIMEOUT_S, **kwargs
        )
        if not result.ok:
            return api_error(
                502,
                "onvif_probe_failed",
                result.error or "probe failed",
                details={"endpoint": result.endpoint or onvif.endpoint},
            )

        # OnvifConfig has no profiles list field, so the probe's profiles ride
        # along inside the device_info dict (public dict hides them anyway).
        resolved_token = result.profile_token or token or onvif.profile_token
        probe_update = {
            "endpoint": result.endpoint or onvif.endpoint,
            "profile_token": resolved_token,
            "stream_uri": result.stream_uri,
            "snapshot_uri": result.snapshot_uri,
            "ptz": bool(result.ptz),
            "device_info": {**result.device_info, "profiles": result.profiles},
        }
        try:
            updated = state.registry.apply_onvif_probe(camera_id, probe_update)
        except KeyError:
            return api_error(404, "not_found", f"camera {camera_id!r} not found")
        except ValueError as exc:
            return api_error(400, "validation_failed", str(exc))

        # Best-effort engine notification (parity with camera PATCH).
        engine = state.engine
        hook = getattr(engine, "camera_updated", None) if engine is not None else None
        if hook is not None:
            try:
                hook(updated)
            except Exception:
                log.exception("engine hook camera_updated failed")

        return serialize_camera(updated, state.registry)

    @cameras_router.get("/cameras/{camera_id}/onvif/profiles")
    async def camera_onvif_profiles(camera_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Media profiles known from the last probe of an ONVIF camera.

        Response: ``{"items": [{token, name, width, height, encoder}],
        "total": n, "profile_token": <active token|null>, "encoder": <active
        encoder>}``. Tokens/names/resolutions only — never credentials or URIs.
        """
        require_component(state.registry, "camera registry")
        camera = state.registry.get(camera_id)
        if camera is None:
            return api_error(404, "not_found", f"camera {camera_id!r} not found")
        onvif = camera.onvif
        if camera.source_kind != "onvif" or onvif is None:
            return api_error(400, "not_onvif", f"camera {camera_id!r} is not an ONVIF camera")
        raw = onvif.device_info.get("profiles") if isinstance(onvif.device_info, dict) else None
        profiles: list[dict[str, Any]] = []
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                profiles.append(
                    {
                        "token": str(entry.get("token") or ""),
                        "name": str(entry.get("name") or ""),
                        "width": int(entry.get("width") or 0),
                        "height": int(entry.get("height") or 0),
                        "encoder": str(entry.get("encoder") or ""),
                    }
                )
        active = next((p["encoder"] for p in profiles if p["token"] == onvif.profile_token), "")
        return {
            "items": profiles,
            "total": len(profiles),
            "profile_token": onvif.profile_token,
            "encoder": active,
        }

    root = APIRouter(tags=["onvif"])
    root.include_router(onvif_router)
    root.include_router(cameras_router)
    return root
