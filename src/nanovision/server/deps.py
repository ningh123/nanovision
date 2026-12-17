"""Request-scoped dependencies, application state, and API boundary serializers.

Everything a request handler may need lives in :class:`AppState`, built once in
the app lifespan and attached to ``app.state.nanovision``. Handlers pull it via
the :func:`app_state` dependency. Domain modules (registry, stores, engine, ...)
are stored untyped here because they are imported lazily at startup and may be
absent (the server degrades gracefully when the vision stack is incomplete).
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from nanovision.clock import iso, now_unix
from nanovision.config import Settings
from nanovision.db import Database
from nanovision.models import Rule, datetime_from_unix

__all__ = [
    "AppState",
    "api_error",
    "app_state",
    "require_component",
    "serialize_camera",
    "serialize_event",
    "serialize_rule",
]


@dataclass
class AppState:
    """Shared server state assembled during the application lifespan."""

    settings: Settings
    db: Database
    registry: Any = None       # cameras.registry.CameraRegistry (optional)
    rule_store: Any = None     # rules.store.RuleStore (optional)
    event_store: Any = None    # events.store.EventStore (optional)
    bus: Any = None            # events.bus.EventBus (optional)
    stream_hub: Any = None     # server.streaming.StreamHub (always)
    engine: Any = None         # inference.pipeline.AnalysisEngine (optional)
    action_runner: Any = None  # events.actions.ActionRunner (optional)
    clip_recorder: Any = None  # media.clips.ClipRecorder (optional, engine-owned)
    metric_store: Any = None   # metrics.store.MetricsStore (optional)
    metric_sink: Any = None    # metrics.sink.MetricSink (optional, owns flusher)
    reid_store: Any = None     # reid.store.ReidStore (optional; API may lazy-build)
    reid_embedder: Any = None  # reid.embedder.PersonEmbedder (optional)
    reid_collector: Any = None  # reid.collector.ReIDCollector (optional, engine hook)
    started_at: float = field(default_factory=now_unix)
    device_requested: str = "auto"
    device_resolved: str = "unknown"
    device_name: str = "Unknown"
    model_info: dict[str, Any] = field(default_factory=dict)


def app_state(request: Request) -> AppState:
    """FastAPI dependency returning the shared :class:`AppState`."""
    state = getattr(request.app.state, "nanovision", None)
    if state is None:
        raise HTTPException(status_code=503, detail="server is not initialized")
    return state


def require_component(component: Any, name: str) -> None:
    """Raise 503 when an optional domain subsystem is unavailable."""
    if component is None:
        raise HTTPException(
            status_code=503, detail=f"{name} subsystem is not available in this build"
        )


# ---------------------------------------------------------------------------
# Serializers (domain objects -> API JSON, timestamps as RFC 3339 strings)
# ---------------------------------------------------------------------------


def _fmt_ts(value: float) -> str | None:
    """Format a unix timestamp as RFC 3339; ``None``/0 renders as null."""
    if not value:
        return None
    return iso(datetime_from_unix(float(value)))


def _status_dict(status: Any) -> dict[str, Any]:
    data = status.model_dump()
    data["since"] = _fmt_ts(data.get("since", 0.0))
    data["last_frame_at"] = _fmt_ts(data.get("last_frame_at", 0.0))
    return data


def _endpoint_origin(endpoint: str) -> str:
    """Reduce an ONVIF device-service URL to ``scheme://host[:port]``.

    The public camera payload never carries credentials or full resolved URLs.
    """
    try:
        parts = urllib.parse.urlsplit(endpoint)
    except ValueError:
        return ""
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    if parts.scheme:
        return f"{parts.scheme}://{host}"
    return host


def _default_camera_dict(camera: Any) -> dict[str, Any]:
    """Serialize a Camera when the registry does not provide its own shape."""
    data: dict[str, Any] = {
        "id": camera.id,
        "name": camera.name,
        "source_kind": camera.source_kind,
        "enabled": camera.enabled,
        "location": camera.location,
        "tags": list(camera.tags),
        "analysis": camera.analysis.model_dump(),
        "stream": camera.stream.model_dump(),
        "status": _status_dict(camera.status),
        "has_onvif": camera.onvif is not None,
        "ptz": bool(camera.onvif.ptz) if camera.onvif is not None else False,
        "revision": camera.revision,
        "created_at": _fmt_ts(camera.created_at),
        "updated_at": _fmt_ts(camera.updated_at),
    }
    if camera.onvif is not None:
        data["onvif_endpoint"] = _endpoint_origin(camera.onvif.endpoint)
    else:
        data["source_url"] = camera.source_url
    return data


def serialize_camera(camera: Any, registry: Any = None) -> dict[str, Any]:
    """Serialize a camera for the API.

    Prefers ``registry.public_camera_dict`` (method on the registry instance,
    or the module-level function in ``nanovision.cameras.registry``) so the
    public shape has a single source of truth; otherwise falls back to the
    SPEC section 4 shape built here. Credentials are never included.
    """
    public = getattr(registry, "public_camera_dict", None) if registry is not None else None
    if not callable(public):
        try:
            from nanovision.cameras.registry import public_camera_dict as public  # lazy import

        except ImportError:
            public = None
    if callable(public):
        try:
            return public(camera)
        except TypeError:
            # Some implementations take the camera id instead of the model.
            return public(camera.id)
    return _default_camera_dict(camera)


def serialize_rule(rule: Rule) -> dict[str, Any]:
    """Serialize a rule: model dump with RFC 3339 timestamps."""
    data = rule.model_dump()
    for key in ("created_at", "updated_at"):
        value = data.get(key)
        if isinstance(value, (int, float)) and value > 0:
            data[key] = iso(datetime_from_unix(float(value)))
    return data


def serialize_event(event: Any) -> dict[str, Any]:
    """Serialize an event (``Event.to_api`` when available)."""
    to_api = getattr(event, "to_api", None)
    if callable(to_api):
        return to_api()
    return event.model_dump()


# ---------------------------------------------------------------------------
# Error envelope
# ---------------------------------------------------------------------------


def api_error(
    status_code: int, code: str, message: str, details: dict[str, Any] | None = None
) -> JSONResponse:
    """Build the standard error envelope ``{"error": {code, message, details}}``."""
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": str(message), "details": details or {}}},
    )
