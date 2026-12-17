"""Metrics REST endpoints: latest, keys, series.

Conventions follow ``api_events`` exactly: router-wide bearer auth, the
standard error envelope, and the shared ``_parse_ts`` helper (unix seconds or
RFC 3339). Responses are 404-free — unknown cameras/keys yield empty result
sets. Output timestamps are RFC 3339 strings (API-boundary convention).

The metrics store is attached to the app state by the pipeline wiring as
``state.metric_store`` (see ``nanovision.metrics``); until wired, endpoints
degrade with the standard 503 envelope.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from nanovision.clock import iso
from nanovision.config import Settings
from nanovision.models import datetime_from_unix

from .auth import require_auth
from .deps import AppState, api_error, app_state, require_component

log = logging.getLogger(__name__)

_AGGS = ("raw", "1m")
_SERIES_FIELDS = ("vmin", "vmax", "vlast")


def _fmt_ts(value: float) -> str:
    """Unix seconds -> RFC 3339 (0/negative renders as epoch-1970, never null)."""
    return iso(datetime_from_unix(float(value)))


def _metric_store(state: AppState):
    """The wired MetricsStore (or None until pipeline integration attaches it)."""
    return getattr(state, "metric_store", None)


def build_router(settings: Settings) -> APIRouter:
    """Build the /metrics router with token auth applied router-wide."""
    router = APIRouter(
        prefix="/metrics", tags=["metrics"], dependencies=[Depends(require_auth(settings))]
    )

    @router.get("/latest")
    async def metrics_latest(state: Annotated[AppState, Depends(app_state)]):
        """Latest in-memory sample per (camera, key).

        -> ``{"items": [{"camera_id", "series": {key: {"v", "ts", "rule_id"}}}], "ts"}``
        with ``ts`` values as RFC 3339 strings.
        """
        store = _metric_store(state)
        require_component(store, "metrics store")
        latest = store.latest()
        items = [
            {
                "camera_id": camera_id,
                "series": {
                    key: {
                        "v": entry["v"],
                        "ts": _fmt_ts(entry["ts"]),
                        "rule_id": entry.get("rule_id"),
                    }
                    for key, entry in series.items()
                },
            }
            for camera_id, series in sorted(latest.items())
        ]
        return {"items": items, "ts": iso()}

    @router.get("/keys")
    async def metrics_keys(
        state: Annotated[AppState, Depends(app_state)],
        camera_id: Annotated[str | None, Query()] = None,
    ):
        """Sorted distinct metric keys, optionally scoped to one camera."""
        store = _metric_store(state)
        require_component(store, "metrics store")
        return {"items": store.keys(camera_id)}

    @router.get("/series")
    async def metrics_series(
        state: Annotated[AppState, Depends(app_state)],
        camera_id: Annotated[str, Query()],
        key: Annotated[str, Query()],
        since: Annotated[str | None, Query()] = None,
        until: Annotated[str | None, Query()] = None,
        agg: Annotated[str, Query()] = "raw",
        max_points: Annotated[int, Query(ge=1, le=2000)] = 300,
        fields: Annotated[str | None, Query()] = None,
    ):
        """Downsampled series for one (camera, key).

        ``since``/``until`` accept unix seconds or RFC 3339; ``agg`` is
        ``raw`` (stride downsampled, last value per bucket) or ``1m`` (per
        minute rollups, ``v`` = ``vavg`` plus requested ``fields`` — a comma
        list drawn from ``vmin,vmax,vlast``). Unknown camera/key combos give
        ``points: []`` (404-free).
        """
        store = _metric_store(state)
        require_component(store, "metrics store")
        if not camera_id.strip():
            return api_error(400, "validation_failed", "camera_id must be a non-empty string")
        if not key.strip():
            return api_error(400, "validation_failed", "key must be a non-empty string")
        if agg not in _AGGS:
            return api_error(
                400, "validation_failed", f"agg must be one of {list(_AGGS)}", details={"got": agg}
            )
        extra_fields: list[str] = []
        if fields:
            for part in fields.split(","):
                name = part.strip()
                if not name:
                    continue
                if name not in _SERIES_FIELDS:
                    return api_error(
                        400,
                        "validation_failed",
                        f"unknown field {name!r}; fields must be a comma list from "
                        f"{list(_SERIES_FIELDS)}",
                    )
                if name not in extra_fields:
                    extra_fields.append(name)
            if agg != "1m" and extra_fields:
                return api_error(
                    400,
                    "validation_failed",
                    "fields applies to agg='1m' only (raw points carry {ts, v})",
                )
        from .api_events import _parse_ts  # shared helper (same package)

        try:
            since_ts = _parse_ts(since)
            until_ts = _parse_ts(until)
        except (ValueError, TypeError):
            return api_error(
                400,
                "validation_failed",
                "since/until must be unix seconds or RFC 3339 timestamps",
            )
        result = store.series(
            camera_id,
            key,
            since=since_ts,
            until=until_ts,
            agg=agg,
            max_points=max_points,
            fields=extra_fields or None,
        )
        points = []
        for point in result["points"]:
            out: dict[str, Any] = {"ts": _fmt_ts(point["ts"]), "v": point["v"]}
            for name in extra_fields:
                if name in point:
                    out[name] = point[name]
            points.append(out)
        return {
            "camera_id": camera_id,
            "key": key,
            "agg": agg,
            "max_points": max_points,
            "points": points,
        }

    return router
