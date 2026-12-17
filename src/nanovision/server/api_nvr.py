"""ONVIF Profile G NVR endpoints: per-camera NVR config, probe, search, playback.

Per-camera NVR configuration is stored in the existing SQLite ``settings``
table under key ``nvr:<camera_id>`` as JSON (no schema migration needed; the
camera-delete cascade in B1 removes the key). Passwords are stored for the
device connection but never returned by any endpoint.

Routes (mounted under ``/api/v1``):

- ``GET/PUT/DELETE /cameras/{id}/nvr`` - config CRUD.
- ``POST /cameras/{id}/nvr/probe`` - Profile G discovery/probe (always 200
  for an existing camera; device failures come back as ``ok: false``).
- ``GET /cameras/{id}/nvr/recordings?from=&to=&limit=`` - recording ranges.
- ``GET /cameras/{id}/nvr/playback.mjpeg?start=&duration=&recording_token=`` -
  server-side replay relay to browser MJPEG.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Query, Response
from fastapi.responses import JSONResponse, StreamingResponse

from nanovision.cameras import nvr_adapters, nvr_client
from nanovision.cameras.nvr_client import (
    NvrClientConfig,
    NvrDependencyError,
    NvrDeviceError,
    NvrError,
    NvrNotConfiguredError,
    NvrProbeResult,
    NvrRecordingNotFoundError,
    NvrUnsupportedError,
    NvrValidationError,
    validate_nvr_endpoint,
    validate_transport,
    validate_vendor,
)
from nanovision.clock import iso, parse_iso
from nanovision.config import Settings
from nanovision.db import Database
from nanovision.media import nvr_playback

from .auth import require_auth
from .deps import AppState, api_error, app_state, require_component

log = logging.getLogger(__name__)

CONFIG_KEY_PREFIX = "nvr:"
PROBE_TIMEOUT_S = 8.0
DEFAULT_RECORDINGS_LIMIT = 100
MAX_RECORDINGS_LIMIT = 200
DEFAULT_PLAYBACK_DURATION = 120.0
MIN_PLAYBACK_DURATION = 5.0
MAX_PLAYBACK_DURATION = 3600.0

UPDATABLE_FIELDS = {
    "enabled",
    "endpoint",
    "username",
    "password",
    "vendor",
    "channel",
    "recording_token",
    "transport",
}
PROBE_OVERRIDE_FIELDS = {
    "endpoint",
    "username",
    "password",
    "vendor",
    "channel",
    "recording_token",
}


def _config_key(camera_id: str) -> str:
    return f"{CONFIG_KEY_PREFIX}{camera_id}"


def _load_config(db: Database, camera_id: str) -> dict[str, Any]:
    row = db.query_one(
        "SELECT value_json FROM settings WHERE key = ?", (_config_key(camera_id),)
    )
    if row is None:
        return {}
    data = db.loads(row["value_json"], {})
    return dict(data) if isinstance(data, dict) else {}


def _save_config(db: Database, camera_id: str, config: Mapping[str, Any]) -> None:
    db.execute(
        "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, "
        "updated_at = excluded.updated_at",
        (_config_key(camera_id), db.dumps(dict(config)), iso()),
    )


def _delete_config(db: Database, camera_id: str) -> None:
    db.execute("DELETE FROM settings WHERE key = ?", (_config_key(camera_id),))


def _normalize_stored(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Normalize stored/legacy JSON into the canonical config dict."""
    raw = raw if isinstance(raw, Mapping) else {}
    enabled = raw.get("enabled")
    endpoint = raw.get("endpoint")
    username = raw.get("username")
    password = raw.get("password")
    vendor = raw.get("vendor")
    channel = raw.get("channel")
    transport = raw.get("transport")
    token = raw.get("recording_token")
    last_probe = raw.get("last_probe")
    try:
        vendor_value = validate_vendor(vendor)
    except ValueError:
        vendor_value = "auto"
    try:
        transport_value = validate_transport(transport)
    except ValueError:
        transport_value = "tcp"
    return {
        "enabled": enabled if isinstance(enabled, bool) else False,
        "endpoint": endpoint.strip() if isinstance(endpoint, str) else "",
        "username": username if isinstance(username, str) else "",
        "password": password if isinstance(password, str) else "",
        "vendor": vendor_value,
        "channel": channel.strip() if isinstance(channel, str) else "",
        "recording_token": (
            token.strip() or None if isinstance(token, str) else None
        ),
        "transport": transport_value,
        "last_probe": dict(last_probe) if isinstance(last_probe, Mapping) else None,
    }


def _is_configured(cfg: Mapping[str, Any]) -> bool:
    return bool(
        cfg.get("enabled") or cfg.get("endpoint") or cfg.get("recording_token")
    )


def _inherits_camera_onvif(camera: Any, cfg: Mapping[str, Any]) -> bool:
    return not cfg.get("endpoint") and getattr(camera, "onvif", None) is not None


def _public_config(camera: Any, raw_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build the API-visible config shape (never includes the password)."""
    cfg = _normalize_stored(raw_cfg)
    last_probe = cfg.get("last_probe")
    supported: bool | None = None
    device_info: dict[str, Any] = {}
    vendor_detected: str | None = None
    capabilities = {"search": False, "replay": False}
    probe_error: str | None = None
    if isinstance(last_probe, Mapping):
        supported = bool(last_probe.get("supported"))
        raw_info = last_probe.get("device_info")
        if isinstance(raw_info, Mapping):
            device_info = dict(raw_info)
        raw_detected = last_probe.get("vendor_detected")
        vendor_detected = str(raw_detected) if raw_detected else None
        raw_caps = last_probe.get("capabilities")
        if isinstance(raw_caps, Mapping):
            capabilities = {
                "search": bool(raw_caps.get("search")),
                "replay": bool(raw_caps.get("replay")),
            }
        raw_error = last_probe.get("error")
        probe_error = str(raw_error) if raw_error else None
    return {
        "configured": _is_configured(cfg),
        "enabled": bool(cfg["enabled"]),
        "endpoint": cfg["endpoint"],
        "username": cfg["username"],
        "has_password": bool(cfg["password"]),
        "vendor": cfg["vendor"],
        "channel": cfg["channel"],
        "recording_token": cfg["recording_token"],
        "transport": cfg["transport"],
        "inherits_camera_onvif": _inherits_camera_onvif(camera, cfg),
        "supported": supported,
        "device_info": device_info,
        "vendor_detected": vendor_detected,
        "capabilities": capabilities,
        "probe_error": probe_error,
    }


def _camera_or_error(state: AppState, camera_id: str):
    require_component(state.registry, "camera registry")
    camera = state.registry.get(camera_id)
    if camera is None:
        return None, api_error(404, "not_found", f"camera {camera_id!r} not found")
    return camera, None


# ---------------------------------------------------------------------------
# Request body validation
# ---------------------------------------------------------------------------


def _validate_username(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("username must be a string")
    return value


def _validate_channel(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        raise ValueError("channel must be a string")
    if isinstance(value, (int, float)):
        value = str(value)
    if not isinstance(value, str):
        raise ValueError("channel must be a string")
    return value.strip()


def _validate_recording_token(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("recording_token must be a string or null")
    return value.strip() or None


def _parse_body_object(body: Any) -> dict[str, Any]:
    if body is None:
        return {}
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    return body


def _parse_config_patch(body: Any) -> dict[str, Any]:
    """Validate a PUT /cameras/{id}/nvr body (partial update semantics)."""
    data = _parse_body_object(body)
    unknown = sorted(set(data) - UPDATABLE_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(unknown)}")
    patch: dict[str, Any] = {}
    if "enabled" in data:
        value = data["enabled"]
        if not isinstance(value, bool):
            raise ValueError("enabled must be a boolean")
        patch["enabled"] = value
    if "endpoint" in data:
        patch["endpoint"] = validate_nvr_endpoint(data["endpoint"], allow_empty=True)
    if "username" in data:
        patch["username"] = _validate_username(data["username"])
    if "password" in data:
        value = data["password"]
        if not isinstance(value, str):
            raise ValueError("password must be a string")
        patch["password"] = value
    if "vendor" in data:
        patch["vendor"] = validate_vendor(data["vendor"])
    if "channel" in data:
        patch["channel"] = _validate_channel(data["channel"])
    if "recording_token" in data:
        patch["recording_token"] = _validate_recording_token(data["recording_token"])
    if "transport" in data:
        patch["transport"] = validate_transport(data["transport"])
    return patch


def _parse_probe_overrides(body: Any) -> dict[str, Any]:
    """Validate optional probe overrides (only present keys are applied)."""
    data = _parse_body_object(body)
    unknown = sorted(set(data) - PROBE_OVERRIDE_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(unknown)}")
    overrides: dict[str, Any] = {}
    if "endpoint" in data:
        overrides["endpoint"] = validate_nvr_endpoint(data["endpoint"], allow_empty=True)
    if "username" in data:
        overrides["username"] = _validate_username(data["username"])
    if "password" in data:
        value = data["password"]
        if not isinstance(value, str):
            raise ValueError("password must be a string")
        overrides["password"] = value
    if "vendor" in data:
        overrides["vendor"] = validate_vendor(data["vendor"])
    if "channel" in data:
        overrides["channel"] = _validate_channel(data["channel"])
    if "recording_token" in data:
        overrides["recording_token"] = _validate_recording_token(data["recording_token"])
    return overrides


# ---------------------------------------------------------------------------
# Probe helpers / capability gating
# ---------------------------------------------------------------------------


def _coerce_probe_result(value: Any) -> NvrProbeResult:
    """Normalize dict/model/other probe return values to NvrProbeResult."""
    if isinstance(value, NvrProbeResult):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    data = dict(value) if isinstance(value, Mapping) else {}
    raw_caps = data.get("capabilities")
    caps = raw_caps if isinstance(raw_caps, Mapping) else {}
    raw_info = data.get("device_info")
    raw_recordings = data.get("recordings_info")
    detected = data.get("vendor_detected")
    token = data.get("recording_token")
    return NvrProbeResult(
        ok=bool(data.get("ok")),
        error=str(data.get("error") or ""),
        endpoint_used=str(data.get("endpoint_used") or ""),
        device_info=dict(raw_info) if isinstance(raw_info, Mapping) else {},
        vendor=str(data.get("vendor") or nvr_adapters.DEFAULT_VENDOR),
        vendor_detected=str(detected) if detected else None,
        capabilities={
            "search": bool(caps.get("search")),
            "replay": bool(caps.get("replay")),
        },
        supported=bool(data.get("supported")),
        recording_token=str(token) if token else None,
        recordings_info=(
            dict(raw_recordings)
            if isinstance(raw_recordings, Mapping)
            else nvr_client.empty_recordings_info()
        ),
    )


def _probe_failure(
    camera: Any,
    cfg: Mapping[str, Any],
    message: str,
) -> dict[str, Any]:
    """Build a 200 probe payload for pre-network validation failures."""
    try:
        connection = nvr_client.resolve_client_config(
            camera, cfg, timeout=PROBE_TIMEOUT_S
        )
    except Exception:
        connection = None
    return NvrProbeResult(
        ok=False,
        error=message,
        endpoint_used=(
            nvr_client.redact_uri(connection.endpoint) if connection is not None else ""
        ),
        vendor=(
            connection.effective_vendor()
            if connection is not None
            else nvr_adapters.DEFAULT_VENDOR
        ),
        vendor_detected=connection.vendor_detected if connection is not None else None,
        capabilities={"search": False, "replay": False},
        supported=False,
        recording_token=connection.recording_token if connection is not None else None,
        recordings_info=nvr_client.empty_recordings_info(),
    ).model_dump()


def _error_from_exception(exc: BaseException, camera_id: str = "") -> JSONResponse:
    """Map NvrError subclasses to spec error envelopes."""
    if isinstance(exc, NvrUnsupportedError):
        return api_error(501, "unsupported_capability", str(exc))
    if isinstance(exc, NvrDependencyError):
        return api_error(503, "dependency_unavailable", str(exc))
    if isinstance(exc, NvrRecordingNotFoundError):
        return api_error(404, "not_found", str(exc))
    if isinstance(exc, NvrValidationError):
        return api_error(400, "validation_failed", str(exc))
    if isinstance(exc, NvrNotConfiguredError):
        return api_error(400, "nvr_not_configured", str(exc))
    if isinstance(exc, NvrDeviceError):
        return api_error(502, "onvif_error", str(exc))
    if isinstance(exc, NvrError):
        return api_error(502, "onvif_error", str(exc))
    log.exception("NVR operation failed for camera %s", camera_id)
    return api_error(502, "onvif_error", "NVR operation failed")


async def _ensure_probe(
    camera: Any, state: AppState, raw_cfg: Mapping[str, Any]
) -> tuple[NvrProbeResult, NvrClientConfig] | JSONResponse:
    """Return a successful probe result + connection config, probing lazily.

    Cached ``last_probe`` results are reused when ``ok``; otherwise a live
    probe runs and is cached. Errors are mapped to JSON error envelopes.
    """
    cfg = _normalize_stored(raw_cfg)
    if not _is_configured(cfg):
        return api_error(
            400,
            "nvr_not_configured",
            f"NVR playback is not configured for camera {camera.id!r}",
        )
    connection = nvr_client.resolve_client_config(camera, cfg, timeout=PROBE_TIMEOUT_S)
    if not connection.endpoint:
        return api_error(
            400,
            "nvr_not_configured",
            f"NVR ONVIF endpoint is not configured for camera {camera.id!r}",
        )
    last_probe = cfg.get("last_probe")
    if isinstance(last_probe, Mapping) and bool(last_probe.get("ok")):
        result = _coerce_probe_result(last_probe)
        connection = nvr_client.resolve_client_config(camera, cfg, timeout=PROBE_TIMEOUT_S)
        return result, connection
    if not nvr_client.onvif_available():
        return api_error(
            503,
            "dependency_unavailable",
            "ONVIF support is not installed (onvif-zeep-async missing)",
        )
    try:
        raw_result = await nvr_client.probe_nvr(connection, timeout=PROBE_TIMEOUT_S)
    except asyncio.CancelledError:
        raise
    except NvrError as exc:
        return _error_from_exception(exc, camera.id)
    except Exception as exc:
        log.warning(
            "NVR lazy probe failed for camera %s: %s",
            camera.id,
            nvr_client.scrub_text(nvr_client.concise_error(exc), connection.password),
        )
        return api_error(502, "onvif_error", "NVR probe failed")
    result = _coerce_probe_result(raw_result)
    cfg["last_probe"] = result.model_dump()
    _save_config(state.db, camera.id, cfg)
    if not result.ok:
        err = result.error or "NVR probe failed"
        if "not installed" in err.lower():
            return api_error(503, "dependency_unavailable", err)
        return api_error(502, "onvif_error", err)
    connection = nvr_client.resolve_client_config(camera, cfg, timeout=PROBE_TIMEOUT_S)
    return result, connection


# ---------------------------------------------------------------------------
# Query parsing helpers
# ---------------------------------------------------------------------------


def _parse_ts_value(value: Any, name: str, *, require_positive: bool = False) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{name} is required")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a timestamp or unix seconds")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        try:
            number = float(text)
        except ValueError:
            try:
                number = parse_iso(text).timestamp()
            except ValueError as exc:
                raise ValueError(
                    f"invalid {name} timestamp {value!r} (use RFC 3339 or unix seconds)"
                ) from exc
    if not math.isfinite(number):
        raise ValueError(f"invalid {name} timestamp")
    if require_positive and number <= 0:
        raise ValueError(f"{name} must be a positive unix timestamp")
    if not require_positive and number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _parse_time_range(from_raw: Any, to_raw: Any) -> tuple[float, float]:
    now = time.time()
    to_ts = (
        _parse_ts_value(to_raw, "to")
        if to_raw is not None and str(to_raw).strip()
        else now
    )
    from_ts = (
        _parse_ts_value(from_raw, "from")
        if from_raw is not None and str(from_raw).strip()
        else to_ts - 86400.0
    )
    if from_ts >= to_ts:
        raise ValueError("'from' must be before 'to'")
    return from_ts, to_ts


def _parse_limit(value: Any) -> int:
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_RECORDINGS_LIMIT
    if isinstance(value, bool):
        raise ValueError("limit must be an integer")
    try:
        limit = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("limit must be an integer") from exc
    if limit < 1 or limit > MAX_RECORDINGS_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_RECORDINGS_LIMIT}")
    return limit


def _parse_duration(value: Any) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_PLAYBACK_DURATION
    try:
        duration = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("duration must be a number of seconds") from exc
    if not math.isfinite(duration):
        raise ValueError("duration must be a finite number of seconds")
    if duration < MIN_PLAYBACK_DURATION or duration > MAX_PLAYBACK_DURATION:
        raise ValueError(
            f"duration must be between {int(MIN_PLAYBACK_DURATION)} and "
            f"{int(MAX_PLAYBACK_DURATION)} seconds"
        )
    return duration


def _iso_unix(ts: float) -> str:
    return iso(datetime.fromtimestamp(float(ts), tz=UTC))


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def build_router(settings: Settings) -> APIRouter:
    """Build the NVR router with token auth applied router-wide."""
    router = APIRouter(tags=["nvr"], dependencies=[Depends(require_auth(settings))])

    @router.get("/cameras/{camera_id}/nvr")
    async def get_nvr_config(camera_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Per-camera NVR playback configuration (password never returned)."""
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        raw = _load_config(state.db, camera_id)
        return _public_config(camera, raw)

    @router.put("/cameras/{camera_id}/nvr")
    async def put_nvr_config(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        body: Annotated[Any, Body()] = None,
    ):
        """Partial update of the per-camera NVR config.

        ``password`` omitted keeps the stored password; ``""`` clears it.
        Invalid vendor/transport/endpoint or unknown fields -> 400.
        """
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        try:
            patch = _parse_config_patch(body)
        except ValueError as exc:
            return api_error(400, "validation_failed", str(exc))
        raw = _load_config(state.db, camera_id)
        cfg = _normalize_stored(raw)
        old_connection = (cfg["endpoint"], cfg["username"], cfg["password"])
        for key, value in patch.items():
            cfg[key] = value
        new_connection = (cfg["endpoint"], cfg["username"], cfg["password"])
        if new_connection != old_connection:
            # Cached probe results belong to the previous endpoint/credentials.
            cfg["last_probe"] = None
        if "endpoint" in patch and cfg["endpoint"] == "":
            # Clearing the endpoint returns to camera-ONVIF inheritance.
            cfg["last_probe"] = None
        _save_config(state.db, camera_id, cfg)
        return _public_config(camera, cfg)

    @router.delete("/cameras/{camera_id}/nvr", status_code=204)
    async def delete_nvr_config(
        camera_id: str, state: Annotated[AppState, Depends(app_state)]
    ):
        """Clear the per-camera NVR configuration (idempotent)."""
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        del camera
        _delete_config(state.db, camera_id)
        return Response(status_code=204)

    @router.post("/cameras/{camera_id}/nvr/probe")
    async def probe_nvr_route(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        body: Annotated[Any, Body()] = None,
    ):
        """Probe the NVR endpoint for Profile G services (always 200).

        Optional overrides: ``{endpoint?, username?, password?, vendor?,
        channel?, recording_token?}``. The result is cached as ``last_probe``
        in the stored config. Device/network failures return ``ok: false``
        with an ``error`` string instead of a 5xx.
        """
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        raw = _load_config(state.db, camera_id)
        cfg = _normalize_stored(raw)
        try:
            overrides = _parse_probe_overrides(body)
        except ValueError as exc:
            return _probe_failure(camera, cfg, str(exc))
        merged = dict(cfg)
        for key in PROBE_OVERRIDE_FIELDS:
            if key in overrides:
                merged[key] = overrides[key]
        connection = nvr_client.resolve_client_config(
            camera, merged, timeout=PROBE_TIMEOUT_S
        )
        try:
            raw_result = await nvr_client.probe_nvr(connection, timeout=PROBE_TIMEOUT_S)
            result = _coerce_probe_result(raw_result)
        except asyncio.CancelledError:
            raise
        except NvrDependencyError as exc:
            result = _coerce_probe_result(
                {
                    "ok": False,
                    "error": str(exc),
                    "endpoint_used": nvr_client.redact_uri(connection.endpoint),
                    "vendor": connection.effective_vendor(),
                    "vendor_detected": connection.vendor_detected,
                    "recording_token": connection.recording_token,
                }
            )
        except Exception as exc:
            log.warning(
                "NVR probe failed for camera %s: %s",
                camera_id,
                nvr_client.scrub_text(nvr_client.concise_error(exc), connection.password),
            )
            result = _coerce_probe_result(
                {
                    "ok": False,
                    "error": nvr_client.scrub_text(
                        nvr_client.concise_error(exc), connection.password
                    ),
                    "endpoint_used": nvr_client.redact_uri(connection.endpoint),
                    "vendor": connection.effective_vendor(),
                    "vendor_detected": connection.vendor_detected,
                    "recording_token": connection.recording_token,
                }
            )
        payload = result.model_dump()
        cfg["last_probe"] = payload
        _save_config(state.db, camera_id, cfg)
        return payload

    @router.get("/cameras/{camera_id}/nvr/recordings")
    async def list_nvr_recordings(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        from_raw: Annotated[str | None, Query(alias="from")] = None,
        to: str | None = None,
        limit: str | None = None,
    ):
        """List recordings overlapping ``[from, to]`` (default last 24h)."""
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        try:
            from_ts, to_ts = _parse_time_range(from_raw, to)
            limit_value = _parse_limit(limit)
        except ValueError as exc:
            return api_error(400, "validation_failed", str(exc))
        raw = _load_config(state.db, camera_id)
        ensured = await _ensure_probe(camera, state, raw)
        if isinstance(ensured, JSONResponse):
            return ensured
        probe_result, connection = ensured
        caps = probe_result.capabilities or {}
        if not caps.get("search"):
            return api_error(
                501,
                "unsupported_capability",
                "NVR does not support ONVIF recording search",
            )
        client = nvr_client.NvrClient(connection)
        try:
            recordings = await client.find_recordings(from_ts, to_ts, limit=limit_value)
        except NvrError as exc:
            return _error_from_exception(exc, camera_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(
                "NVR recording search failed for camera %s: %s",
                camera_id,
                nvr_client.scrub_text(nvr_client.concise_error(exc), connection.password),
            )
            return api_error(502, "onvif_error", "NVR recording search failed")
        finally:
            await client.aclose()
        items = [recording.to_dict() for recording in recordings]
        return {
            "items": items,
            "total": len(items),
            "from": _iso_unix(from_ts),
            "to": _iso_unix(to_ts),
            "supported": True,
        }

    @router.get("/cameras/{camera_id}/nvr/playback.mjpeg")
    async def nvr_playback_mjpeg(
        camera_id: str,
        state: Annotated[AppState, Depends(app_state)],
        start: str | None = None,
        duration: str | None = None,
        recording_token: str | None = None,
    ):
        """Relay a Profile G replay as multipart MJPEG."""
        camera, err = _camera_or_error(state, camera_id)
        if err is not None:
            return err
        try:
            start_ts = _parse_ts_value(start, "start", require_positive=True)
            duration_value = _parse_duration(duration)
        except ValueError as exc:
            return api_error(400, "validation_failed", str(exc))
        token = (recording_token or "").strip() or None
        raw = _load_config(state.db, camera_id)
        ensured = await _ensure_probe(camera, state, raw)
        if isinstance(ensured, JSONResponse):
            return ensured
        probe_result, connection = ensured
        caps = probe_result.capabilities or {}
        effective_token = token or connection.recording_token
        if not caps.get("replay"):
            return api_error(
                501,
                "unsupported_capability",
                "NVR does not support ONVIF replay",
            )
        if not effective_token and not caps.get("search"):
            return api_error(
                501,
                "unsupported_capability",
                "NVR does not support ONVIF recording search",
            )
        try:
            session = await nvr_playback.open_replay_session(
                camera,
                connection,
                start_ts,
                duration_value,
                recording_token=effective_token,
                timeout=PROBE_TIMEOUT_S,
            )
        except NvrError as exc:
            return _error_from_exception(exc, camera_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error(
                "NVR playback open failed for camera %s: %s",
                camera_id,
                nvr_client.scrub_text(nvr_client.concise_error(exc), connection.password),
            )
            return api_error(502, "onvif_error", "NVR playback failed")

        async def frame_generator():
            try:
                async for jpeg in session.iter_jpegs():
                    yield nvr_playback.format_mjpeg_part(jpeg)
            finally:
                try:
                    await session.aclose()
                except Exception:
                    log.debug("NVR playback session cleanup failed", exc_info=True)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return router
