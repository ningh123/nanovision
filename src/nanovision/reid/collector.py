"""Pipeline post-tick collector: samples person tracks into the ReID store.

:class:`ReIDCollector` registers against the engine's post-tick hook
(``nanovision.inference.pipeline.AnalysisEngine``)::

    engine.register_post_tick(callback(camera_id, frame_bgr, tracks, ts))
    callback(camera_id: str, frame_bgr: np.ndarray, tracks: list[Track],
             ts: float)

The hook runs on the analysis worker thread after the rule tick; the engine
swallows and throttles callback exceptions. Registration uses a lazy
``getattr`` and raises a clear :class:`RuntimeError` when an engine lacks
the hook, so tests can inject a fake engine object.

Per tick, for each track that is a person (``label == "person"``, getattr-safe)
with ``confidence >= 0.5`` and a bbox at least 24 px tall: crops the frame
with 10% padding (clamped), embeds at most one batch of 8 pending tracks,
throttled to one embedding per ``(camera_id, track_key)`` every 8 s, and
stores a row with ``quality = min(1, height_px / 200) * confidence``.

The collector must never slow the tick: a 10 ms budget guards the embed loop
(the first embed always runs; once the budget is spent, remaining candidates
are deferred to the next tick by leaving their throttle stamp untouched), and
every callback exception is contained and logged.
"""

from __future__ import annotations

import logging
import math
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["ReIDCollector", "crop_with_padding"]

#: Re-embed the same (camera, track) at most once per this many seconds.
REEMBED_SECONDS = 8.0
MIN_CONFIDENCE = 0.5
MIN_BBOX_HEIGHT_PX = 24
#: Extra margin around the detection bbox when cropping (fraction of box size).
PAD_FRACTION = 0.10
MAX_PENDING_PER_TICK = 8
#: Embed-loop budget per tick; overshoot defers the remaining candidates.
TICK_BUDGET_SECONDS = 0.010
#: quality = min(1, height_px / QUALITY_HEIGHT_PX) * confidence
QUALITY_HEIGHT_PX = 200.0
_THROTTLE_PRUNE_AGE = 120.0
_THROTTLE_PRUNE_SIZE = 2048


def crop_with_padding(
    frame_bgr: np.ndarray, bbox, pad_fraction: float = PAD_FRACTION
) -> np.ndarray | None:
    """Crop ``bbox`` (normalized xyxy) with ``pad_fraction`` margin, clamped.

    Returns ``None`` for degenerate boxes that resolve to an empty region.
    """
    arr = np.asarray(frame_bgr)
    if arr.ndim != 2 and arr.ndim != 3:
        return None
    height, width = arr.shape[:2]
    if height < 1 or width < 1:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    box_w, box_h = x2 - x1, y2 - y1
    x1, x2 = x1 - box_w * pad_fraction, x2 + box_w * pad_fraction
    y1, y2 = y1 - box_h * pad_fraction, y2 + box_h * pad_fraction
    x1, x2 = max(0.0, x1), min(1.0, x2)
    y1, y2 = max(0.0, y1), min(1.0, y2)
    px1, px2 = int(x1 * width), int(math.ceil(x2 * width))
    py1, py2 = int(y1 * height), int(math.ceil(y2 * height))
    px2, py2 = min(px2, width), min(py2, height)
    if px2 - px1 < 1 or py2 - py1 < 1:
        return None
    return arr[py1:py2, px1:px2].copy()


class ReIDCollector:
    """Samples person appearances from analysis ticks into a :class:`ReidStore`."""

    def __init__(self, store, embedder, settings) -> None:
        self.store = store
        self.embedder = embedder
        mode = str(getattr(settings, "reid_enabled", "auto") or "auto").strip().lower()
        if mode == "0":
            self._enabled = False
            self._reason = "disabled (NV_REID_ENABLED=0)"
        elif embedder is None:
            self._enabled = False
            self._reason = "no embedder available (build_embedder resolved None)"
        else:
            self._enabled = True
            self._reason = ""
        self._reembed_seconds = float(getattr(settings, "reid_reembed_seconds", REEMBED_SECONDS))
        self._lock = threading.Lock()
        self._throttle: dict[tuple[str, int], float] = {}
        self._engine = None
        self._unregister = None

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def reason(self) -> str:
        return self._reason

    def register(self, engine) -> None:
        """Hook into ``engine.register_post_tick(callback(camera_id, frame, tracks, ts))``."""
        hook = getattr(engine, "register_post_tick", None)
        if not callable(hook):
            raise RuntimeError(
                "engine does not expose register_post_tick(callback(camera_id, frame, "
                "tracks, ts)); the ReID collector requires the engine's "
                "post-tick hook (got "
                f"{type(engine).__name__!r})"
            )
        unregister = hook(self._on_tick)
        with self._lock:
            self._engine = engine
            self._unregister = unregister if callable(unregister) else None

    def unregister(self) -> None:
        """Detach from the engine (idempotent)."""
        with self._lock:
            unregister, self._unregister = self._unregister, None
            engine, self._engine = self._engine, None
        if unregister is not None:
            try:
                unregister()
            except Exception:
                logger.exception("reid collector unregistration failed")
        elif engine is not None:
            hook = getattr(engine, "unregister_post_tick", None)
            if callable(hook):
                try:
                    hook(self._on_tick)
                except Exception:
                    logger.exception("reid collector unregistration failed")

    def close(self) -> None:
        """Alias of :meth:`unregister` for shutdown paths."""
        self.unregister()

    # ------------------------------------------------------------------
    # tick processing
    # ------------------------------------------------------------------

    def _on_tick(self, camera_id, frame, tracks, ts) -> None:
        """Post-tick callback (contract: ``(camera_id, frame, tracks, ts)``)."""
        if not self._enabled or self.embedder is None or self.store is None:
            return
        try:
            self._process(camera_id, frame, tracks, ts)
        except Exception:
            logger.exception("reid collector tick failed for camera %s", camera_id)

    def _process(self, camera_id, frame, tracks, ts) -> None:
        ts = float(ts)
        frame_height = self._frame_height(frame)
        if frame_height <= 0:
            return
        candidates: list[tuple[tuple[str, int], tuple, float, float]] = []
        for track in tracks or []:
            if getattr(track, "label", None) != "person":
                continue
            confidence = float(getattr(track, "confidence", 0.0) or 0.0)
            if confidence < MIN_CONFIDENCE:
                continue
            bbox = getattr(track, "bbox", None)
            if bbox is None or len(bbox) != 4:
                continue
            height_px = (float(bbox[3]) - float(bbox[1])) * frame_height
            # Small epsilon: a box that is exactly 24 px in exact arithmetic
            # can land a hair below in float (e.g. 0.2 * 120 = 23.999...).
            if height_px < MIN_BBOX_HEIGHT_PX - 1e-6:
                continue
            key = (str(camera_id), int(getattr(track, "track_id", -1)))
            if not self._throttle_allows(key, ts):
                continue
            candidates.append((key, tuple(float(v) for v in bbox), height_px, confidence))
            if len(candidates) >= MAX_PENDING_PER_TICK:
                break
        self._prune_throttle(ts)
        if not candidates:
            return

        kind = getattr(self.embedder, "kind", "unknown")
        started = time.perf_counter()
        for i, (key, bbox, height_px, confidence) in enumerate(candidates):
            # Budget guard: the first embed always runs; once the tick budget
            # is spent, defer the rest by not stamping their throttle key.
            if i > 0 and time.perf_counter() - started >= TICK_BUDGET_SECONDS:
                logger.debug(
                    "reid tick budget exceeded after %d embed(s); deferring %d",
                    i,
                    len(candidates) - i,
                )
                return
            frame_data = self._frame_bgr(frame)
            crop = crop_with_padding(frame_data, bbox)
            if crop is None:
                self._throttle_mark(key, ts)  # degenerate crop: don't retry storm
                continue
            vector = self.embedder.embed(crop)
            quality = min(1.0, height_px / QUALITY_HEIGHT_PX) * confidence
            self.store.add(camera_id, key[1], ts, bbox, crop, vector, quality, kind=kind)
            self._throttle_mark(key, ts)

    @staticmethod
    def _frame_bgr(frame) -> np.ndarray | None:
        """Extract the BGR ndarray: the hook passes raw frames, but
        tests / other callers may hand a Frame-like object instead."""
        if isinstance(frame, np.ndarray):
            return frame
        data = getattr(frame, "data", None)
        if isinstance(data, np.ndarray):
            return data
        return None

    @staticmethod
    def _frame_height(frame) -> int:
        if isinstance(frame, np.ndarray):
            return int(frame.shape[0]) if frame.ndim >= 2 else 0
        height = getattr(frame, "height", None)
        if height:
            return int(height)
        data = getattr(frame, "data", None)
        if data is not None and getattr(data, "ndim", 0) >= 2:
            return int(data.shape[0])
        return 0

    # -- throttle map ------------------------------------------------------

    def _throttle_allows(self, key: tuple[str, int], ts: float) -> bool:
        with self._lock:
            last = self._throttle.get(key)
        return last is None or (ts - last) >= self._reembed_seconds

    def _throttle_mark(self, key: tuple[str, int], ts: float) -> None:
        with self._lock:
            self._throttle[key] = ts

    def _prune_throttle(self, ts: float) -> None:
        with self._lock:
            if len(self._throttle) < _THROTTLE_PRUNE_SIZE:
                return
            stale = [key for key, last in self._throttle.items() if ts - last > _THROTTLE_PRUNE_AGE]
            for key in stale:
                self._throttle.pop(key, None)
