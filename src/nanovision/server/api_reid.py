"""ReID endpoints: search, tracks, crops, status, purge.

Conventions match :mod:`nanovision.server.api_events` (error envelope,
RFC 3339 timestamps, keyset cursors, router-wide bearer auth).

The ReID store and embedder are built lazily on first use and cached on the
app state (``state.reid_store`` / ``state.reid_embedder``) — monkeypatch
:func:`_get_store` / :func:`_get_embedder` / :func:`_get_detector` in tests
to inject fakes. Query-image detection uses a short-lived server default
detector (module-level cache) rather than the analysis-path detector.
Detection needs a loadable model: when the server default cannot be built the
endpoint answers ``503 reid_no_detector``.
"""

from __future__ import annotations

import base64
import binascii
import logging
import threading
from types import SimpleNamespace
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from nanovision.clock import iso, parse_iso
from nanovision.config import Settings
from nanovision.models import datetime_from_unix
from nanovision.reid.embedder import build_embedder, embed_batch, osnet_status
from nanovision.reid.store import DEFAULT_MIN_SCORE, ReidStore

from .auth import require_auth
from .deps import AppState, api_error, app_state

log = logging.getLogger(__name__)

#: Decoded query images larger than this are rejected.
MAX_IMAGE_BYTES = 8 * 1024 * 1024
_MAX_CAMERA_FILTERS = 16
_TOP_K_DEFAULT = 50
_TOP_K_MAX = 200
_MIN_SCORE_DEFAULT = DEFAULT_MIN_SCORE


def _fmt_ts(value: float | None) -> str | None:
    """Unix seconds -> RFC 3339 string (None/0 -> None), matching deps._fmt_ts."""
    if not value:
        return None
    return iso(datetime_from_unix(float(value)))


def _parse_ts(value: Any) -> float | None | ValueError:
    """Accept unix seconds or RFC 3339; returns float, None, or ValueError."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return parse_iso(str(value)).timestamp()
    except Exception:
        return ValueError(f"invalid timestamp: {value!r}")


# ---------------------------------------------------------------------------
# Lazy subsystem access (monkeypatch points for tests)
# ---------------------------------------------------------------------------


def _get_store(state: AppState) -> ReidStore | None:
    """Process-wide ReidStore for this app; built once and cached on state."""
    store = getattr(state, "reid_store", None)
    if store is not None:
        return store
    with threading.Lock():
        store = getattr(state, "reid_store", None)
        if store is None:
            try:
                store = ReidStore(state.db, state.settings)
            except Exception:
                log.exception("reid store could not be built; endpoints degrade")
                store = None
            state.reid_store = store
        return store


def _get_embedder(state: AppState) -> Any:
    """Resolved embedder (may be None); cached on state after first attempt."""
    if hasattr(state, "reid_embedder"):
        return state.reid_embedder
    with threading.Lock():
        if hasattr(state, "reid_embedder"):
            return state.reid_embedder
        embedder, _reason = build_embedder(state.settings)
        state.reid_embedder = embedder
        return embedder


def _get_embedder_reason(state: AppState) -> str:
    """Why the embedder resolved the way it did (for status/search errors)."""
    _, reason = build_embedder(state.settings)
    return reason


_DETECTOR: Any = None
_DETECTOR_MODEL: str | None = None
_DETECTOR_ERROR: str | None = None
_DETECTOR_LOCK = threading.Lock()


def _get_detector(state: AppState):
    """Server default detector for query images, or None with a reason.

    Returns ``(detector, error)``. ``error`` is a user-facing string when
    detection cannot run (missing weights, no torch). The
    detector is built once per model name and cached module-level under a
    lock; inference itself also holds the lock (Ultralytics predict is not
    guaranteed thread-safe).
    """
    global _DETECTOR, _DETECTOR_MODEL, _DETECTOR_ERROR
    model = str(state.settings.model or "")
    with _DETECTOR_LOCK:
        if _DETECTOR is not None and _DETECTOR_MODEL == model:
            return _DETECTOR, None
        if _DETECTOR is None and _DETECTOR_ERROR is not None and _DETECTOR_MODEL == model:
            return None, _DETECTOR_ERROR
        _DETECTOR, _DETECTOR_ERROR = None, None
        _DETECTOR_MODEL = model
        try:
            from nanovision.inference.detector import UltralyticsDetector
            from nanovision.inference.device import resolve_torch_device

            device = resolve_torch_device(state.settings)[1]
            detector = UltralyticsDetector(
                model,
                device,
                state.settings.image_size,
                models_dir=state.settings.models_dir,
            )
        except Exception as exc:
            _DETECTOR_ERROR = f"detector could not be built ({type(exc).__name__}: {exc})"
            return None, _DETECTOR_ERROR
        _DETECTOR = detector
        return _DETECTOR, None


# ---------------------------------------------------------------------------
# Payload decoding
# ---------------------------------------------------------------------------


class _PayloadError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _decode_image_b64(payload: Any) -> Any:
    """Decode a base64 (or data-URI) image into a BGR ndarray; raises _PayloadError."""
    import cv2
    import numpy as np

    if not isinstance(payload, str) or not payload.strip():
        raise _PayloadError("invalid_image", "image payload must be a non-empty base64 string")
    text = payload.strip()
    if text.startswith("data:"):
        _, _, text = text.partition(",")
        if not text:
            raise _PayloadError("invalid_image", "malformed data URI")
    # 4/3 expansion plus slack; reject before decoding to bound memory use.
    if len(text) > (MAX_IMAGE_BYTES * 4) // 3 + 8:
        raise _PayloadError("payload_too_large", "decoded image exceeds 8 MB")
    try:
        raw = base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise _PayloadError("invalid_image", f"invalid base64 payload: {exc}") from exc
    if len(raw) > MAX_IMAGE_BYTES:
        raise _PayloadError("payload_too_large", "decoded image exceeds 8 MB")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise _PayloadError("invalid_image", "payload is not a decodable image")
    return image


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def build_router(settings: Settings) -> APIRouter:
    """Build the /reid router with token auth applied router-wide."""
    router = APIRouter(
        prefix="/reid", tags=["reid"], dependencies=[Depends(require_auth(settings))]
    )

    # -- search ----------------------------------------------------------

    @router.post("/search")
    def reid_search(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        """Search stored tracks by appearance.

        Body: exactly one of ``image_b64`` (run server default person
        detection, ``detect=true`` default; ``detect=false`` embeds the whole
        image), ``crop_b64`` (skip detection), or ``search_id`` (re-run a
        saved query). Optional: ``camera_ids`` (<= 16), ``since``, ``until``,
        ``top_k`` (1..200, default 50, clamped), ``min_score`` (0..1, default
        0.35, clamped). Images are capped at 8 MB after base64 decode.

        -> 200 ``{"items": [{query_index, track_id, camera_id, track_key, ts,
        last_ts, score, crop_url, bbox}], "queries": N, "search_id"}``
        """
        reid_mode = str(settings.reid_enabled or "auto").lower()
        store = _get_store(state)
        if reid_mode == "0":
            return api_error(503, "reid_disabled", "ReID is disabled (NV_REID_ENABLED=0)")
        if store is None:
            return api_error(503, "reid_disabled", "ReID store is unavailable")
        embedder = _get_embedder(state)
        if embedder is None:
            reason = _get_embedder_reason(state)
            return api_error(503, "reid_disabled", f"no embedder available: {reason}")

        sources = [k for k in ("image_b64", "crop_b64", "search_id") if body.get(k)]
        if len(sources) != 1:
            return api_error(
                400,
                "validation_failed",
                "provide exactly one of image_b64, crop_b64, search_id",
                details={"got": sources},
            )
        camera_ids = body.get("camera_ids")
        if camera_ids is not None:
            if (
                not isinstance(camera_ids, list)
                or len(camera_ids) > _MAX_CAMERA_FILTERS
                or not all(isinstance(c, str) and c.strip() for c in camera_ids)
            ):
                return api_error(
                    400,
                    "validation_failed",
                    f"camera_ids must be a list of at most {_MAX_CAMERA_FILTERS} non-empty strings",
                )
            camera_ids = list(dict.fromkeys(camera_ids))  # dedupe, keep order
        since = _parse_ts(body.get("since"))
        if isinstance(since, ValueError):
            return api_error(400, "validation_failed", str(since))
        until = _parse_ts(body.get("until"))
        if isinstance(until, ValueError):
            return api_error(400, "validation_failed", str(until))
        top_k_raw = body.get("top_k", _TOP_K_DEFAULT)
        if isinstance(top_k_raw, bool) or not isinstance(top_k_raw, (int, float)):
            return api_error(400, "validation_failed", "top_k must be a number")
        top_k = max(1, min(_TOP_K_MAX, int(top_k_raw)))  # clamp per contract
        min_score_raw = body.get("min_score", _MIN_SCORE_DEFAULT)
        if isinstance(min_score_raw, bool) or not isinstance(min_score_raw, (int, float)):
            return api_error(400, "validation_failed", "min_score must be a number")
        min_score = max(0.0, min(1.0, float(min_score_raw)))  # clamp per contract
        detect = body.get("detect", True)
        if not isinstance(detect, bool):
            return api_error(400, "validation_failed", "detect must be a boolean")

        kind = embedder.kind
        vectors = None
        query_crop: Any = None
        search_id: str | None = None

        try:
            if "search_id" in sources:
                saved = store.get_search(str(body["search_id"]))
                if saved is None:
                    return api_error(
                        404, "not_found", f"search {str(body['search_id'])!r} not found"
                    )
                vectors = saved["embedding"][None, :]
                kind = saved["embedding_kind"] or kind
                search_id = saved["id"]
            elif "crop_b64" in sources:
                crop = _decode_image_b64(body["crop_b64"])
                vectors = embed_batch(embedder, [crop])
                query_crop = crop
            else:
                image = _decode_image_b64(body["image_b64"])
                if detect:
                    detector, error = _get_detector(state)
                    if detector is None:
                        return api_error(503, "reid_no_detector", error or "no detector")
                    frame = SimpleNamespace(
                        data=image,
                        width=int(image.shape[1]),
                        height=int(image.shape[0]),
                        meta={},
                    )
                    # Lock held by _get_detector also serializes inference.
                    with _DETECTOR_LOCK:
                        detections = detector.detect(frame, float(settings.confidence), ["person"])
                    from nanovision.reid.collector import crop_with_padding

                    crops = []
                    for detection in detections:
                        crop = crop_with_padding(image, getattr(detection, "bbox", None))
                        if crop is not None:
                            crops.append(crop)
                    if not crops:
                        return {"items": [], "queries": 0, "search_id": None}
                    vectors = embed_batch(embedder, crops)
                    query_crop = crops[0]
                else:
                    vectors = embed_batch(embedder, [image])
                    query_crop = image
        except _PayloadError as exc:
            return api_error(400, exc.code, exc.message)

        items: list[dict[str, Any]] = []
        for query_index, vector in enumerate(vectors):
            for match in store.search(
                vector,
                kind=kind,
                top_k=top_k,
                camera_ids=camera_ids,
                since=since,
                until=until,
                min_score=min_score,
            ):
                items.append(
                    {
                        "query_index": query_index,
                        "track_id": match["id"],
                        "camera_id": match["camera_id"],
                        "track_key": match["track_key"],
                        "ts": _fmt_ts(match["ts"]),
                        "last_ts": _fmt_ts(match["last_ts"]),
                        "score": round(float(match["score"]), 6),
                        "crop_url": f"/api/v1/reid/tracks/{match['id']}/crop.jpg",
                        "bbox": match["bbox"],
                    }
                )

        if search_id is None and vectors.shape[0] > 0:
            try:
                search_id = store.add_search(
                    vectors[0],
                    kind,
                    len(items),
                    crop_bgr=query_crop,
                    note=f"queries={vectors.shape[0]};detect={detect}",
                )
            except Exception:
                log.exception("reid search could not be persisted")

        return {"items": items, "queries": int(vectors.shape[0]), "search_id": search_id}

    # -- tracks ----------------------------------------------------------

    @router.get("/tracks")
    def query_tracks(
        state: Annotated[AppState, Depends(app_state)],
        camera_id: Annotated[str | None, Query()] = None,
        since: Annotated[str | None, Query()] = None,
        until: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: Annotated[str | None, Query()] = None,
    ):
        """Page through stored track rows, newest first (keyset cursor)."""
        store = _get_store(state)
        if store is None:
            return api_error(503, "reid_disabled", "ReID store is unavailable")
        since_ts = _parse_ts(since)
        if isinstance(since_ts, ValueError):
            return api_error(400, "validation_failed", str(since_ts))
        until_ts = _parse_ts(until)
        if isinstance(until_ts, ValueError):
            return api_error(400, "validation_failed", str(until_ts))
        try:
            items, next_cursor = store.tracks(
                camera_id=camera_id,
                since=since_ts,
                until=until_ts,
                limit=limit,
                cursor=cursor,
            )
        except ValueError as exc:
            return api_error(400, "validation_failed", str(exc))
        return {
            "items": [_serialize_track(item) for item in items],
            "next_cursor": next_cursor,
        }

    @router.get("/tracks/{track_id}/crop.jpg")
    def track_crop(track_id: str, state: Annotated[AppState, Depends(app_state)]):
        """Stored 96x224 crop JPEG for one track row."""
        store = _get_store(state)
        if store is None:
            return api_error(503, "reid_disabled", "ReID store is unavailable")
        crop_path = store.crop_path_for(track_id)
        if not crop_path:
            return api_error(404, "crop_missing", f"no crop for track {track_id!r}")
        base = settings.data_dir.resolve()
        full = (base / crop_path).resolve()
        try:
            full.relative_to(base)
        except ValueError:
            return api_error(404, "crop_missing", "crop path is invalid")
        if not full.is_file():
            return api_error(404, "crop_missing", f"crop file is missing: {crop_path}")
        return FileResponse(full, media_type="image/jpeg", filename=full.name)

    # -- status ----------------------------------------------------------

    @router.get("/status")
    def reid_status(state: Annotated[AppState, Depends(app_state)]):
        """ReID subsystem status for the Find page status card."""
        store = _get_store(state)
        embedder = _get_embedder(state)
        reid_mode = str(settings.reid_enabled or "auto").lower()
        if reid_mode == "0":
            enabled, reason = False, "disabled (NV_REID_ENABLED=0)"
        elif embedder is None:
            enabled = False
            reason = f"no embedder available: {_get_embedder_reason(state)}"
        else:
            enabled, reason = True, ""
        osnet_available, osnet_reason = osnet_status(settings)
        counts = store.counts() if store is not None else {"total": 0}
        return {
            "enabled": enabled,
            "embedder": _embedder_name(embedder),
            "kind": getattr(embedder, "kind", None),
            "dim": int(getattr(embedder, "dim", 0) or 0),
            "tracks": int(counts.get("total", 0)),
            "osnet_available": osnet_available,
            "reason": reason or None,
            "osnet_reason": None if osnet_available else osnet_reason,
        }

    # -- delete ----------------------------------------------------------

    @router.delete("/tracks")
    def delete_tracks(
        state: Annotated[AppState, Depends(app_state)],
        body: dict[str, Any] | None = None,
    ):
        """Delete stored tracks (``{"camera_id"?, "until"?}``) -> ``{"deleted": N}``.

        ``until`` matches rows whose most recent sighting (``last_ts``) is
        before it. With no filters the whole store is cleared (ReID rows are
        derived data and regenerate from live analysis).
        """
        store = _get_store(state)
        if store is None:
            return api_error(503, "reid_disabled", "ReID store is unavailable")
        body = body or {}
        camera_id = body.get("camera_id")
        if camera_id is not None and (not isinstance(camera_id, str) or not camera_id.strip()):
            return api_error(400, "validation_failed", "camera_id must be a non-empty string")
        until = _parse_ts(body.get("until"))
        if isinstance(until, ValueError):
            return api_error(400, "validation_failed", str(until))
        try:
            deleted = store.delete(camera_id=camera_id, until=until)
        except Exception:
            log.exception("reid delete failed")
            return api_error(500, "internal_error", "reid delete failed")
        return {"deleted": deleted}

    @router.delete("/searches")
    def delete_searches(
        state: Annotated[AppState, Depends(app_state)],
        body: dict[str, Any] | None = None,
    ):
        """Delete saved searches (``{"until"?}``) -> ``{"deleted": N}``.

        ``until`` (unix seconds or RFC 3339) matches searches whose ``ts`` is
        strictly before it; omitted deletes every saved search. Query crop
        files are removed together with their rows.
        """
        store = _get_store(state)
        if store is None:
            return api_error(503, "reid_disabled", "ReID store is unavailable")
        body = body or {}
        if not isinstance(body, dict):
            return api_error(400, "validation_failed", "body must be an object")
        until = _parse_ts(body.get("until"))
        if isinstance(until, ValueError):
            return api_error(400, "validation_failed", str(until))
        try:
            deleted = store.delete_searches(until=until)
        except Exception:
            log.exception("reid searches delete failed")
            return api_error(500, "internal_error", "reid searches delete failed")
        return {"deleted": deleted}

    return router


def _embedder_name(embedder: Any) -> str | None:
    if embedder is None:
        return None
    kind = str(getattr(embedder, "kind", "") or "")
    if kind.startswith("osnet"):
        return "osnet"
    if kind.startswith("colorhist"):
        return "colorhist"
    return kind or None


def _serialize_track(item: dict[str, Any]) -> dict[str, Any]:
    data = dict(item)
    data["ts"] = _fmt_ts(item.get("ts"))
    data["last_ts"] = _fmt_ts(item.get("last_ts"))
    data["crop_url"] = f"/api/v1/reid/tracks/{item['id']}/crop.jpg"
    return data
