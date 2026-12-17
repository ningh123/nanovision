"""Multi-object tracking.

:class:`SupervisionTracker` wraps a BYTETrack-style tracker. The first-choice
backend is ``supervision``'s ``ByteTrack`` (``sv.ByteTrack``); when the
installed supervision version does not ship it (it was removed in some
releases), the wrapper transparently falls back to Ultralytics'
``BYTETracker``. If neither backend is importable the tracker degrades to
per-frame ids (a logged, one-time warning) so the pipeline keeps producing
usable tracks for the rule engine.

:class:`NullTracker` is the explicit "no tracking" fallback: fresh ids every
frame, stable only within a single update.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from nanovision.models import Detection, Track, bbox_center

logger = logging.getLogger(__name__)

# Bookkeeping entries not updated for this long are dropped (seconds).
STALE_TRACK_SECONDS = 5.0
# Exponential moving average factor for velocity smoothing (0..1; higher = newer wins).
VELOCITY_EMA_ALPHA = 0.5
# Frames must exceed this pixel size to be handed to the backend.
MIN_BOX_PIXELS = 1.0

_DEFAULT_NAMES: dict[int, str] = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class Tracker(Protocol):
    """A tracker converts per-frame detections into persistent Tracks."""

    def update(self, detections: list[Detection], ts: float, width: int, height: int) -> list[Track]:
        """Feed one frame's detections; returns the live tracks."""
        ...

    def reset(self) -> None:
        """Forget all tracking state (camera reconfig, stream seek...)."""
        ...


class _TrackState:
    """Per-track bookkeeping for velocity/age computation."""

    __slots__ = ("first_ts", "last_ts", "prev_center", "velocity")

    def __init__(self, first_ts: float, last_ts: float, prev_center: tuple[float, float]):
        self.first_ts = first_ts
        self.last_ts = last_ts
        self.prev_center = prev_center
        self.velocity = (0.0, 0.0)


class _SupervisionBackend:
    """``sv.ByteTrack`` wrapper (supervision releases that still ship it)."""

    def __init__(self, frame_rate: float, activation: float, buffer: int, min_consecutive: int):
        import supervision as sv

        cls = getattr(sv, "ByteTrack", None)
        if cls is None:  # moved/removed in some supervision releases
            from supervision.tracker.byte_tracker import ByteTrack as cls  # type: ignore[no-redef]
        try:
            self._tracker = cls(
                track_activation_threshold=activation,
                lost_track_buffer=buffer,
                minimum_consecutive_frames=min_consecutive,
                frame_rate=int(frame_rate),
            )
        except TypeError:
            # Very old/new signature; try the bare constructor.
            self._tracker = cls()
        self._sv = sv

    def update(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, width: int, height: int):
        dets = self._sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)
        out = self._tracker.update_with_detections(dets)
        if out is None or getattr(out, "tracker_id", None) is None or len(out) == 0:
            return []
        return [
            (int(tid), (float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(c), int(k))
            for tid, b, c, k in zip(out.tracker_id, out.xyxy, out.confidence, out.class_id, strict=False)
        ]


class _UltralyticsBackend:
    """Ultralytics ``BYTETracker`` fed via a lightweight ``Boxes`` shim."""

    def __init__(self, frame_rate: float, activation: float, buffer: int):
        import torch
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._torch = torch
        self._Boxes = Boxes
        args = SimpleNamespace(
            track_high_thresh=max(float(activation), 0.25),
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            track_buffer=int(buffer),
            match_thresh=0.8,
            fuse_score=True,
        )
        self._tracker = BYTETracker(args)

    def update(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, width: int, height: int):
        n = len(xyxy)
        arr = np.zeros((n, 6), dtype=np.float32)
        arr[:, :4] = xyxy
        arr[:, 4] = conf
        arr[:, 5] = cls
        boxes = self._Boxes(self._torch.from_numpy(arr), (int(height), int(width)))
        out = self._tracker.update(boxes)
        rows = np.asarray(out, dtype=np.float64).reshape(-1, 8)  # x1 y1 x2 y2 id score cls idx
        return [(int(r[4]), (float(r[0]), float(r[1]), float(r[2]), float(r[3])), float(r[5]), int(r[6])) for r in rows]


class SupervisionTracker:
    """BYTETrack-style tracker with velocity/age bookkeeping and stale cleanup."""

    def __init__(
        self,
        names: dict[int, str] | None = None,
        frame_rate: float = 10.0,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_consecutive_frames: int = 1,
    ):
        self.names: dict[int, str] = dict(names) if names else dict(_DEFAULT_NAMES)
        self._frame_rate = float(frame_rate)
        self._activation = float(track_activation_threshold)
        self._buffer = int(lost_track_buffer)
        self._min_consecutive = int(minimum_consecutive_frames)
        self._tracks: dict[int, _TrackState] = {}
        self._degraded_warned = False
        self._backend = self._make_backend()

    # -- backend selection ---------------------------------------------------

    def _make_backend(self):
        """Try supervision's ByteTrack, then Ultralytics BYTETracker, else None."""
        try:
            return _SupervisionBackend(self._frame_rate, self._activation, self._buffer, self._min_consecutive)
        except Exception as exc:
            logger.info("supervision ByteTrack unavailable (%s); trying ultralytics BYTETracker", exc)
        try:
            return _UltralyticsBackend(self._frame_rate, self._activation, self._buffer)
        except Exception as exc:
            logger.warning("ultralytics BYTETracker unavailable (%s); tracking degraded to per-frame ids", exc)
            return None

    # -- tracker protocol ----------------------------------------------------

    def update(self, detections: list[Detection], ts: float, width: int, height: int) -> list[Track]:
        """Track ``detections`` (normalized) on a ``width``x``height`` frame at ``ts``."""
        now = float(ts)
        self._drop_stale(now)

        boxes: list[tuple[float, float, float, float]] = []
        confs: list[float] = []
        clss: list[int] = []
        labels: list[str] = []
        for det in detections or []:
            x1, y1, x2, y2 = det.bbox
            px1, py1 = x1 * width, y1 * height
            px2, py2 = x2 * width, y2 * height
            # Zero-size guard: the tracker chokes on degenerate boxes.
            if px2 - px1 < MIN_BOX_PIXELS or py2 - py1 < MIN_BOX_PIXELS:
                continue
            boxes.append((px1, py1, px2, py2))
            confs.append(float(det.confidence))
            labels.append(det.label)
            clss.append(self._class_id_for(det.label))

        if self._backend is None:
            return self._degraded_update(labels, confs, boxes, now)
        # Always call the backend (even with zero boxes) so its internal
        # lost-track bookkeeping ages out while frames keep arriving.
        xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        conf_arr = np.asarray(confs, dtype=np.float32)
        cls_arr = np.asarray(clss, dtype=np.float32)
        rows = self._backend.update(xyxy, conf_arr, cls_arr, width, height)
        if not rows:
            return []

        fw = max(float(width), 1.0)
        fh = max(float(height), 1.0)
        out: list[Track] = []
        for tid, (px1, py1, px2, py2), conf, cls in rows:
            bbox = (
                min(max(px1 / fw, 0.0), 1.0),
                min(max(py1 / fh, 0.0), 1.0),
                min(max(px2 / fw, 0.0), 1.0),
                min(max(py2 / fh, 0.0), 1.0),
            )
            label = self.names.get(int(cls)) or self._label_for_box(labels, clss, int(cls))
            out.append(self._materialize(int(tid), label, float(conf), bbox, now))
        out.sort(key=lambda t: t.track_id)
        return out

    def reset(self) -> None:
        """Drop all bookkeeping and rebuild the underlying tracker backend."""
        self._tracks.clear()
        self._backend = self._make_backend()

    # -- internals -------------------------------------------------------------

    def _drop_stale(self, now: float) -> None:
        stale = [tid for tid, st in self._tracks.items() if now - st.last_ts > STALE_TRACK_SECONDS]
        for tid in stale:
            self._tracks.pop(tid, None)

    def _class_id_for(self, label: str) -> int:
        for cid, name in self.names.items():
            if name == label:
                return cid
        return 0

    @staticmethod
    def _label_for_box(labels: list[str], clss: list[int], cls: int) -> str:
        for label, cid in zip(labels, clss, strict=False):
            if cid == cls:
                return label
        return f"class_{cls}"

    def _materialize(
        self, tid: int, label: str, confidence: float, bbox: tuple[float, float, float, float], now: float
    ) -> Track:
        center = bbox_center(bbox)
        state = self._tracks.get(tid)
        if state is None:
            state = _TrackState(first_ts=now, last_ts=now, prev_center=center)
            self._tracks[tid] = state
        else:
            dt = now - state.last_ts
            if dt > 1e-3:
                instant = ((center[0] - state.prev_center[0]) / dt, (center[1] - state.prev_center[1]) / dt)
                a = VELOCITY_EMA_ALPHA
                state.velocity = (a * state.velocity[0] + (1.0 - a) * instant[0], a * state.velocity[1] + (1.0 - a) * instant[1])
            state.prev_center = center
            state.last_ts = now
        return Track(
            track_id=tid,
            label=label,
            confidence=confidence,
            bbox=bbox,
            age=max(0.0, now - state.first_ts),
            velocity=state.velocity,
        )

    def _degraded_update(
        self, labels: list[str], confs: list[float], boxes: list[tuple[float, float, float, float]], now: float
    ) -> list[Track]:
        if not self._degraded_warned:
            self._degraded_warned = True
            logger.warning("no tracking backend available; assigning per-frame ids")
        # Degraded mode is stateless: normalized in, normalized out.
        self._tracks.clear()
        return [
            Track(track_id=i + 1, label=labels[i], confidence=confs[i], bbox=box, age=0.0, velocity=(0.0, 0.0))
            for i, box in enumerate(boxes)
        ]


class NullTracker:
    """Fallback tracker: fresh ids each frame, zero velocity, no memory."""

    def update(self, detections: list[Detection], ts: float, width: int, height: int) -> list[Track]:
        return [
            Track(track_id=i + 1, label=d.label, confidence=d.confidence, bbox=d.bbox, age=0.0, velocity=(0.0, 0.0))
            for i, d in enumerate(detections or [])
        ]

    def reset(self) -> None:
        """Nothing to reset."""


def build_tracker(kind: str = "bytetrack", names: dict[int, str] | None = None, frame_rate: float = 10.0) -> Tracker:
    """Build a tracker. ``"none"`` returns :class:`NullTracker`."""
    if kind == "none":
        return NullTracker()
    return SupervisionTracker(names=names, frame_rate=frame_rate)
