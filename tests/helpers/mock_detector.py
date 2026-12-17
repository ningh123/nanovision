"""Test-only ground-truth detectors behind ``model: "mock"``.

Moved out of the product together with the synthetic scenes: nothing in
``nanovision`` knows about a ``mock`` model any more. ``tests/conftest.py``
registers :func:`mock_detector_factory` through
``register_detector_factory`` for the whole session, so cameras configured
with ``analysis.model == "mock"`` keep working across the test suite.

- :class:`MockDetector` — primary detector: reads
  ``frame.meta["ground_truth"]`` (``{"label", "confidence", "bbox"}``,
  normalized) and emits jittered :class:`~nanovision.models.Detection` items.
- :class:`MockStageDetector` — analysis-stage detector: a ground-truth box is
  *covered* when the analyzed crop covers >= 60 % of its area, and every
  covered box contributes its ``labels`` intersected with the stage's classes.
"""

from __future__ import annotations

import random

from nanovision.models import Detection

# Curated COCO subset used by the mock detector (true COCO class indices so
# downstream class-id mapping stays compatible with the real model).
MOCK_COCO_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic light",
    15: "cat",
    16: "dog",
    39: "bottle",
    56: "chair",
}

# Max absolute jitter applied per bbox coordinate (normalized units).
MOCK_JITTER = 0.002


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


class MockDetector:
    """Ground-truth driven primary detector; needs no torch.

    Reads ``frame.meta["ground_truth"]`` -- a list of dicts shaped
    ``{"label": str, "confidence": float, "bbox": [x1, y1, x2, y2]}`` with
    normalized coordinates -- and emits :class:`Detection` objects after
    confidence/class filtering. A subtle per-call jitter (±0.002) is added to
    boxes so downstream tracking sees realistic, non-frozen motion.
    """

    names = dict(MOCK_COCO_NAMES)

    def detect(self, frame, confidence: float, classes: list[str]) -> list[Detection]:
        """Return jittered detections for the frame's ground truth."""
        meta = getattr(frame, "meta", None) or {}
        ground_truth = meta.get("ground_truth") or []
        wanted = {c for c in classes or [] if c}
        out: list[Detection] = []
        for item in ground_truth:
            label = str(item.get("label", ""))
            if not label:
                continue
            conf = float(item.get("confidence", 1.0))
            if conf < confidence:
                continue
            if wanted and label not in wanted:
                continue
            bbox = item.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            # Deterministic-ish subtle motion so trackers see changing boxes.
            x1 += random.uniform(-MOCK_JITTER, MOCK_JITTER)
            y1 += random.uniform(-MOCK_JITTER, MOCK_JITTER)
            x2 += random.uniform(-MOCK_JITTER, MOCK_JITTER)
            y2 += random.uniform(-MOCK_JITTER, MOCK_JITTER)
            x1, x2 = sorted((_clamp01(x1), _clamp01(x2)))
            y1, y2 = sorted((_clamp01(y1), _clamp01(y2)))
            out.append(Detection(label=label, confidence=max(0.0, min(1.0, conf)), bbox=(x1, y1, x2, y2)))
        return out

    def close(self) -> None:
        """Nothing to release."""


class MockStageDetector:
    """Ground-truth label detector for analysis stages.

    Primary ``MockDetector`` behavior is unchanged; this class implements the
    stage-time semantics: a ground-truth box is *covered* when the analyzed
    crop covers >= 60% of its area, and every covered box contributes its
    ``labels`` (from the synthetic ground truth) intersected with the stage's
    requested classes. Each hit becomes one :class:`Detection` whose box is
    the covered ground-truth box mapped into crop coordinates — stage results
    are labels-only, so the exact box matters only for full-frame stages,
    where mirroring the source box keeps the IoU-based track attach
    meaningful. Full-frame stages pass a crop bbox of ``(0, 0, 1, 1)``.
    """

    #: Minimum fraction of a ground-truth box the crop must cover.
    COVER_RATIO = 0.6

    names = dict(MOCK_COCO_NAMES)

    def detect(self, frame, confidence: float, classes: list[str]) -> list[Detection]:
        """Return label detections for the frame's crop/full-frame context."""
        meta = getattr(frame, "meta", None) or {}
        ground_truth = meta.get("ground_truth") or []
        crop = meta.get("crop_bbox") or (0.0, 0.0, 1.0, 1.0)
        try:
            cx1, cy1, cx2, cy2 = (float(v) for v in crop)
        except (TypeError, ValueError):
            cx1, cy1, cx2, cy2 = 0.0, 0.0, 1.0, 1.0
        crop_w = max(cx2 - cx1, 1e-6)
        crop_h = max(cy2 - cy1, 1e-6)
        wanted = {c for c in classes or [] if c}
        out: list[Detection] = []
        for item in ground_truth:
            conf = float(item.get("confidence", 1.0))
            if conf < confidence:
                continue
            available = [str(lb) for lb in (item.get("labels") or []) if lb]
            hits = [lb for lb in available if not wanted or lb in wanted]
            if not hits:
                continue  # stage labels come only from the gt labels vocabulary
            bbox = item.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            if self._coverage(crop, (x1, y1, x2, y2)) < self.COVER_RATIO:
                continue
            bx1 = _clamp01((x1 - cx1) / crop_w)
            by1 = _clamp01((y1 - cy1) / crop_h)
            bx2 = _clamp01((x2 - cx1) / crop_w)
            by2 = _clamp01((y2 - cy1) / crop_h)
            for label in hits:
                out.append(Detection(label=label, confidence=max(0.0, min(1.0, conf)), bbox=(bx1, by1, bx2, by2)))
        return out

    def detect_many(self, frames, confidence: float, classes: list[str]) -> list[list[Detection]]:
        """Batched form: one result list per crop frame (single logical call)."""
        return [self.detect(frame, confidence, classes) for frame in frames]

    def close(self) -> None:
        """Nothing to release."""

    @classmethod
    def _coverage(cls, crop: tuple[float, float, float, float], box: tuple[float, float, float, float]) -> float:
        """Intersection(crop, box) / area(box); 0.0 for degenerate boxes."""
        ix1 = max(crop[0], box[0])
        iy1 = max(crop[1], box[1])
        ix2 = min(crop[2], box[2])
        iy2 = min(crop[3], box[3])
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
        if area <= 1e-12:
            return 0.0
        return (iw * ih) / area


def mock_detector_factory(model, device, image_size, models_dir, *, stage: bool = False):
    """``register_detector_factory("mock", ...)`` entry: stage-aware dispatch."""
    return MockStageDetector() if stage else MockDetector()


def register_mock_detector() -> None:
    """Route every ``mock`` build in this process to the ground-truth fakes."""
    from nanovision.inference.detector import register_detector_factory

    register_detector_factory("mock", mock_detector_factory)
