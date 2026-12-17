"""Event endpoints: query, detail, ack/close/resolve, export, evidence (SPEC 4)."""

from __future__ import annotations

import csv
import io
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, StreamingResponse

from nanovision.clock import iso, parse_iso
from nanovision.config import Settings

from .auth import require_auth
from .deps import AppState, api_error, app_state, require_component, serialize_event

log = logging.getLogger(__name__)

#: Batch ops are capped so a runaway client cannot lock the store.
_BATCH_MAX_IDS = 200
_BATCH_ACTIONS = ("ack", "close", "resolve")
_FILTER_KEYS = ("camera_id", "rule_id", "severity", "state", "until")

#: Export defaults/caps: streamed in store-sized batches, the
#: requested ``limit`` is clamped to the hard max instead of being rejected.
_EXPORT_DEFAULT_LIMIT = 5000
_EXPORT_MAX_LIMIT = 50000
#: store.query serves at most 200 rows per call; export pages through the
#: result set with keyset cursors, never materializing the whole set.
_EXPORT_BATCH = 200

#: Fixed CSV column order for ``GET /events/export?format=csv``.
_CSV_COLUMNS = (
    "id",
    "kind",
    "type",
    "severity",
    "state",
    "title",
    "description",
    "camera_id",
    "camera_name",
    "rule_id",
    "rule_name",
    "zone_names",
    "confidence",
    "track_ids",
    "payload",
    "snapshot_path",
    "dry_run",
    "started_at",
    "ended_at",
    "ack_at",
    "closed_at",
)


def _parse_ts(value: str | None) -> float | None:
    """Accept unix seconds or RFC 3339 timestamps for since/until filters."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return parse_iso(value).timestamp()


# --------------------------------------------------------------------------
# Export streaming
# --------------------------------------------------------------------------


def _iter_export_events(
    state: AppState, query_kwargs: dict[str, Any], limit: int
) -> Iterator[Any]:
    """Yield export events in store-sized batches, newest first.

    store.query serves at most 200 rows per call and hands back a keyset
    cursor; export pages through the filtered result with that cursor until
    ``limit`` events were yielded or the store is exhausted. Only one batch
    of ``Event`` objects is alive at a time — the full set is never
    materialized.
    """
    store = state.event_store
    cursor: str | None = None
    emitted = 0
    while emitted < limit:
        batch, next_cursor = store.query(
            limit=min(_EXPORT_BATCH, limit - emitted), cursor=cursor, **query_kwargs
        )
        if not batch:
            return
        yield from batch
        emitted += len(batch)
        if not next_cursor:
            return
        cursor = next_cursor


def _jsonl_stream(state: AppState, query_kwargs: dict[str, Any], limit: int) -> Iterator[str]:
    """Newline-delimited JSON chunks, one event per line (RFC 3339 timestamps)."""
    for event in _iter_export_events(state, query_kwargs, limit):
        yield json.dumps(serialize_event(event), separators=(",", ":")) + "\n"


def _csv_row(data: dict[str, Any]) -> list[str]:
    """One fixed-column CSV row; container values are JSON-encoded, bools lowercase."""
    row: list[str] = []
    for column in _CSV_COLUMNS:
        value = data.get(column)
        if value is None:
            value = ""
        elif isinstance(value, (dict, list)):
            value = json.dumps(value, separators=(",", ":"))
        elif isinstance(value, bool):
            value = "true" if value else "false"
        row.append(str(value))
    return row


def _csv_stream(state: AppState, query_kwargs: dict[str, Any], limit: int) -> Iterator[str]:
    """CSV chunks (header row first) built through the csv module for correct quoting."""
    buffer = io.StringIO()
    csv.writer(buffer).writerow(_CSV_COLUMNS)
    yield buffer.getvalue()
    for event in _iter_export_events(state, query_kwargs, limit):
        buffer = io.StringIO()
        csv.writer(buffer).writerow(_csv_row(serialize_event(event)))
        yield buffer.getvalue()


async def _publish_event_update(state: AppState, event: Any) -> None:
    """Push ``event.updated`` onto the bus after an API-driven state change."""
    bus = state.bus
    if bus is None:
        return
    publish = getattr(bus, "publish", None)
    if not callable(publish):
        return
    try:
        await publish(
            {"v": 1, "type": "event.updated", "ts": iso(), "event": serialize_event(event)}
        )
    except Exception:
        log.exception("failed to publish event.updated for %s", getattr(event, "id", "?"))


def _event_or_error(state: AppState, event_id: str):
    event = state.event_store.get(event_id)
    if event is None:
        return None, api_error(404, "not_found", f"event {event_id!r} not found")
    return event, None


def _resolve_mode_for(state: AppState, rule_id: str | None) -> str:
    """Resolve-mode of a rule for batch guards; unknown rule -> ``manual``.

    Missing rule store (degraded build), unknown rule id, or empty ``rule_id``
    (e.g. health events) all resolve to ``manual`` so bulk resolves stay
    conservative.
    """
    rule_store = getattr(state, "rule_store", None)
    if not rule_id or rule_store is None:
        return "manual"
    try:
        rule = rule_store.get(rule_id)
    except Exception:
        log.exception("rule lookup failed for %s; treating as manual", rule_id)
        return "manual"
    if rule is None:
        return "manual"
    return getattr(rule, "resolve_mode", "manual") or "manual"


def _validate_batch_action(body: dict[str, Any]):
    """Return ``(action, error)`` for a batch request body."""
    action = body.get("action")
    if action not in _BATCH_ACTIONS:
        return None, api_error(
            400,
            "validation_failed",
            f"action must be one of {list(_BATCH_ACTIONS)}",
            details={"got": action},
        )
    return action, None


async def _apply_batch(state: AppState, action: str, ids: list[str], resolve_only_if_auto: bool):
    """Run a batch action over ``ids`` and publish one update per processed event.

    ``resolve_only_if_auto`` only affects ``action == "resolve"``: events whose
    rule has ``resolve_mode="manual"`` (or whose rule is unknown) are skipped —
    they are neither updated nor reported as failures.
    """
    store = state.event_store
    if action == "ack":
        result = store.ack_many(ids)
    elif action == "close":
        result = store.close_many(ids)
    elif resolve_only_if_auto:
        todo: list[str] = []
        for event_id in ids:
            event = store.get(event_id)
            if event is not None and _resolve_mode_for(state, event.rule_id) != "auto":
                continue  # skipped: manual (or unknown) rule
            todo.append(event_id)
        result = store.resolve_many(todo)
    else:
        result = store.resolve_many(ids)

    for event in result.get("events", []):
        await _publish_event_update(state, event)
    return result


def build_router(settings: Settings) -> APIRouter:
    """Build the /events router with token auth applied router-wide."""
    router = APIRouter(
        prefix="/events", tags=["events"], dependencies=[Depends(require_auth(settings))]
    )

    @router.get("")
    async def query_events(
        state: Annotated[AppState, Depends(app_state)],
        camera_id: Annotated[str | None, Query()] = None,
        rule_id: Annotated[str | None, Query()] = None,
        severity: Annotated[str | None, Query()] = None,
        event_state: Annotated[str | None, Query(alias="state")] = None,
        kind: Annotated[str | None, Query()] = None,
        since: Annotated[str | None, Query()] = None,
        until: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: Annotated[str | None, Query()] = None,
    ):
        require_component(state.event_store, "event store")
        items, next_cursor = state.event_store.query(
            camera_id=camera_id,
            rule_id=rule_id,
            severity=severity,
            state=event_state,
            kind=kind,
            since=_parse_ts(since),
            until=_parse_ts(until),
            limit=limit,
            cursor=cursor,
        )
        return {"items": [serialize_event(e) for e in items], "next_cursor": next_cursor}

    @router.get("/stats")
    async def event_stats(
        state: Annotated[AppState, Depends(app_state)],
        hours: Annotated[int, Query(ge=1, le=720)] = 24,
    ):
        require_component(state.event_store, "event store")
        return state.event_store.stats(hours)

    @router.get("/export")
    async def export_events(
        state: Annotated[AppState, Depends(app_state)],
        format: Annotated[str, Query()] = "jsonl",
        camera_id: Annotated[str | None, Query()] = None,
        rule_id: Annotated[str | None, Query()] = None,
        severity: Annotated[str | None, Query()] = None,
        event_state: Annotated[str | None, Query(alias="state")] = None,
        since: Annotated[str | None, Query()] = None,
        until: Annotated[str | None, Query()] = None,
        limit: Annotated[int | None, Query()] = None,
    ):
        """Stream the filtered event set as a file download.

        Query: ``format=jsonl|csv`` (default ``jsonl``), the same filters as
        ``GET /events`` minus ``kind``/``cursor`` (``camera_id``, ``rule_id``,
        ``severity`` (comma list ok), ``state``, ``since``, ``until`` — unix
        seconds or RFC 3339), and ``limit`` (default 5000, clamped to the
        50000 hard max, minimum 1). Bad filters -> 400 ``validation_failed``.

        The body is generated in store-sized batches (keyset cursor paging),
        so the response never materializes the whole result set in memory.
        jsonl: one ``Event.to_api`` JSON object per line. csv: fixed header
        row + one row per event (columns documented in docs/API.md; list/dict
        cells are JSON-encoded). Attachment filename ``events-<UTC date>.<fmt>``.
        """
        require_component(state.event_store, "event store")
        fmt = (format or "").strip().lower()
        if fmt not in ("jsonl", "csv"):
            return api_error(
                400,
                "validation_failed",
                "format must be 'jsonl' or 'csv'",
                details={"got": format},
            )
        if limit is None:
            limit = _EXPORT_DEFAULT_LIMIT
        if limit < 1:
            return api_error(
                400,
                "validation_failed",
                f"limit must be an integer >= 1 (got {limit})",
            )
        limit = min(limit, _EXPORT_MAX_LIMIT)
        try:
            since_ts = _parse_ts(since)
            until_ts = _parse_ts(until)
        except ValueError:
            return api_error(
                400,
                "validation_failed",
                "since/until must be unix seconds or RFC 3339 timestamps",
                details={"since": since, "until": until},
            )
        query_kwargs: dict[str, Any] = {
            "camera_id": camera_id,
            "rule_id": rule_id,
            "severity": severity,
            "state": event_state,
            "since": since_ts,
            "until": until_ts,
        }
        if fmt == "csv":
            media_type = "text/csv"
            generator = _csv_stream(state, query_kwargs, limit)
        else:
            media_type = "application/x-ndjson"
            generator = _jsonl_stream(state, query_kwargs, limit)
        utc_date = datetime.now(UTC).strftime("%Y-%m-%d")
        return StreamingResponse(
            generator,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="events-{utc_date}.{fmt}"'
            },
        )

    @router.get("/{event_id}")
    async def get_event(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        require_component(state.event_store, "event store")
        event, err = _event_or_error(state, event_id)
        if err is not None:
            return err
        return serialize_event(event)

    @router.post("/{event_id}/ack")
    async def ack_event(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        require_component(state.event_store, "event store")
        event = state.event_store.ack(event_id)
        if event is None:
            return api_error(404, "not_found", f"event {event_id!r} not found")
        await _publish_event_update(state, event)
        return serialize_event(event)

    @router.post("/{event_id}/close")
    async def close_event(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        require_component(state.event_store, "event store")
        event = state.event_store.close(event_id)
        if event is None:
            return api_error(404, "not_found", f"event {event_id!r} not found")
        await _publish_event_update(state, event)
        return serialize_event(event)

    @router.post("/{event_id}/resolve")
    async def resolve_event(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Resolve a single event (no body required).

        Mirrors batch resolve semantics exactly: ``store.resolve`` transitions
        **only from ``open``** — acked/closed/resolved events are returned
        unchanged (idempotent no-op, still 200). ``event.updated`` is
        published only when the state actually changed.

        -> 200 ``{"event": <Event.to_api>}``; unknown id -> 404
        ``event_not_found``.
        """
        require_component(state.event_store, "event store")
        before = state.event_store.get(event_id)
        if before is None:
            return api_error(404, "event_not_found", f"event {event_id!r} not found")
        event = state.event_store.resolve(event_id)
        if event is None:
            return api_error(404, "event_not_found", f"event {event_id!r} not found")
        if event.state != before.state:
            await _publish_event_update(state, event)
        return {"event": serialize_event(event)}

    @router.post("/batch")
    async def batch_events(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        """Bulk ack/close/resolve by explicit ids (SPEC 3).

        Body: ``{"action": "ack"|"close"|"resolve", "ids": ["ev..."],
        "resolve_only_if_auto": false}`` with at most 200 ids. Idempotent
        no-ops (e.g. re-acking an acked event) count as updated; only unknown
        ids land in ``failed``. ``resolve_only_if_auto`` applies to
        ``action="resolve"`` only: events whose rule has
        ``resolve_mode="manual"`` (or an unknown rule) are skipped.

        -> 200 ``{"updated": N, "failed": [{"id", "error"}], "events": [...]}``
        """
        require_component(state.event_store, "event store")
        action, err = _validate_batch_action(body)
        if err is not None:
            return err
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids:
            return api_error(400, "validation_failed", "ids must be a non-empty list of event ids")
        if len(ids) > _BATCH_MAX_IDS:
            return api_error(
                400,
                "validation_failed",
                f"ids supports at most {_BATCH_MAX_IDS} ids per batch (got {len(ids)})",
            )
        cleaned: list[str] = []
        seen: set[str] = set()
        for event_id in ids:
            if not isinstance(event_id, str) or not event_id.strip():
                return api_error(400, "validation_failed", "every id must be a non-empty string")
            if event_id not in seen:  # dedupe, preserve order
                seen.add(event_id)
                cleaned.append(event_id)
        result = await _apply_batch(
            state,
            action,
            cleaned,
            bool(body.get("resolve_only_if_auto", False)),
        )
        return result

    @router.post("/batch_by_filter")
    async def batch_events_by_filter(
        body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]
    ):
        """Bulk ack/close/resolve by filter (SPEC 3).

        Body: ``{"action", "filter": {"camera_id"?, "rule_id"?, "severity"?,
        "state"?, "until"?}, "limit": 200, "resolve_only_if_auto": false}``.

        The filter must carry at least one key (400 otherwise) — an empty
        filter would be a dangerous whole-table bulk op. When ``state`` is not
        given it defaults to ``"open"`` so broad filters can never silently
        rewrite terminal history; pass ``state`` explicitly (comma list
        supported) to widen. ``until`` accepts unix seconds or RFC 3339.
        ``limit`` is hard-capped at 200.

        -> 200 ``{"matched": M, "updated": N, "failed": [{"id", "error"}]}``
        where ``matched`` counts filter hits before ``resolve_only_if_auto``
        skipping.
        """
        require_component(state.event_store, "event store")
        action, err = _validate_batch_action(body)
        if err is not None:
            return err
        filt = body.get("filter")
        if not isinstance(filt, dict) or not filt:
            return api_error(
                400,
                "validation_failed",
                "filter must be an object with at least one of "
                f"{list(_FILTER_KEYS)} (empty filters are rejected to bound blast radius)",
            )
        unknown = sorted(set(filt) - set(_FILTER_KEYS))
        if unknown:
            return api_error(400, "validation_failed", f"unknown filter keys: {', '.join(unknown)}")
        limit = body.get("limit", _BATCH_MAX_IDS)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= _BATCH_MAX_IDS
        ):
            return api_error(
                400,
                "validation_failed",
                f"limit must be an integer between 1 and {_BATCH_MAX_IDS} (hard cap)",
            )
        until = _parse_ts(filt.get("until")) if filt.get("until") is not None else None
        if filt.get("until") is not None and until is None:
            return api_error(
                400, "validation_failed", f"invalid until timestamp: {filt.get('until')!r}"
            )
        for key in ("camera_id", "rule_id", "severity", "state"):
            value = filt.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                return api_error(
                    400, "validation_failed", f"filter.{key} must be a non-empty string"
                )
        # Default state to "open" so a wide filter (camera-only, say) cannot
        # rewrite acked/closed/resolved history by accident.
        state_filter = filt.get("state") or "open"

        events, _cursor = state.event_store.query(
            camera_id=filt.get("camera_id"),
            rule_id=filt.get("rule_id"),
            severity=filt.get("severity"),
            state=state_filter,
            until=until,
            limit=limit,
        )
        matched = len(events)
        result = await _apply_batch(
            state,
            action,
            [event.id for event in events],
            bool(body.get("resolve_only_if_auto", False)),
        )
        return {"matched": matched, "updated": result["updated"], "failed": result["failed"]}

    @router.get("/{event_id}/snapshot.jpg")
    async def event_snapshot(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Evidence JPEG captured when the event raised."""
        require_component(state.event_store, "event store")
        event, err = _event_or_error(state, event_id)
        if err is not None:
            return err
        snapshot_path = getattr(event, "snapshot_path", None)
        if not snapshot_path:
            return api_error(404, "snapshot_missing", "event has no snapshot evidence")
        base = settings.data_dir.resolve()
        full = (base / snapshot_path).resolve()
        try:
            full.relative_to(base)
        except ValueError:
            return api_error(404, "snapshot_missing", "snapshot path is invalid")
        if not full.is_file():
            return api_error(404, "snapshot_missing", f"snapshot file is missing: {snapshot_path}")
        return FileResponse(full, media_type="image/jpeg", filename=full.name)

    @router.get("/{event_id}/clip/status")
    async def event_clip_status(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Event clip job status: ``{"event_id", "state", "path"?}``.

        States: ``pending`` | ``ready`` | ``failed`` | ``unavailable`` (no
        recorder or no clip for this event).
        """
        require_component(state.event_store, "event store")
        event, err = _event_or_error(state, event_id)
        if err is not None:
            return err
        recorder = state.clip_recorder
        if recorder is None or not hasattr(recorder, "status"):
            return {"event_id": event_id, "state": "unavailable"}
        return recorder.status(event_id)

    @router.get("/{event_id}/clip.mp4")
    async def event_clip(event_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Pre/post-event video clip (mp4, or avi fallback with x-msvideo)."""
        require_component(state.event_store, "event store")
        event, err = _event_or_error(state, event_id)
        if err is not None:
            return err
        recorder = state.clip_recorder
        clip_path = None
        if recorder is not None and hasattr(recorder, "status"):
            info = recorder.status(event_id) or {}
            if info.get("state") == "ready":
                clip_path = info.get("path")
        if not clip_path:
            return api_error(404, "clip_missing", "event has no video clip")
        base = settings.data_dir.resolve()
        full = (base / clip_path).resolve()
        try:
            full.relative_to(base)
        except ValueError:
            return api_error(404, "clip_missing", "clip path is invalid")
        if not full.is_file():
            return api_error(404, "clip_missing", f"clip file is missing: {clip_path}")
        media_type = "video/x-msvideo" if full.suffix.lower() == ".avi" else "video/mp4"
        return FileResponse(full, media_type=media_type, filename=full.name)

    return router
