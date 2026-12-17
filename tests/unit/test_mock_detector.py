"""Tests for the ground-truth driven MockDetector."""

from dataclasses import dataclass, field

import numpy as np

from helpers.mock_detector import MOCK_COCO_NAMES, MOCK_JITTER, MockDetector

try:  # the real Frame class
    from nanovision.cameras.source import Frame  # type: ignore[attr-defined]
except ImportError:  # local stub matching the documented contract
    @dataclass
    class Frame:  # type: ignore[no-redef]
        data: np.ndarray
        ts: float
        seq: int
        width: int
        height: int
        meta: dict = field(default_factory=dict)


GROUND_TRUTH = [
    {"label": "person", "confidence": 0.92, "bbox": [0.10, 0.20, 0.30, 0.80]},
    {"label": "car", "confidence": 0.70, "bbox": [0.50, 0.50, 0.90, 0.90]},
    {"label": "dog", "confidence": 0.30, "bbox": [0.05, 0.05, 0.15, 0.15]},
]


def make_frame(meta: dict | None = None) -> Frame:
    data = np.zeros((480, 640, 3), dtype=np.uint8)
    return Frame(data=data, ts=1000.0, seq=1, width=640, height=480, meta=meta or {})


def test_names_coco_subset():
    detector = MockDetector()
    assert detector.names[0] == "person"
    assert detector.names[2] == "car"
    assert set(MOCK_COCO_NAMES.values()) >= {"person", "car"}


def test_confidence_filter():
    out = MockDetector().detect(make_frame({"ground_truth": GROUND_TRUTH}), confidence=0.5, classes=[])
    assert {d.label for d in out} == {"person", "car"}


def test_class_filter():
    out = MockDetector().detect(make_frame({"ground_truth": GROUND_TRUTH}), confidence=0.0, classes=["car"])
    assert [d.label for d in out] == ["car"]
    # Multiple classes keep both.
    out = MockDetector().detect(make_frame({"ground_truth": GROUND_TRUTH}), confidence=0.0, classes=["car", "dog"])
    assert {d.label for d in out} == {"car", "dog"}


def test_unknown_class_filter_yields_nothing():
    out = MockDetector().detect(make_frame({"ground_truth": GROUND_TRUTH}), confidence=0.0, classes=["boat"])
    assert out == []


def test_empty_meta_yields_nothing():
    assert MockDetector().detect(make_frame(), confidence=0.0, classes=[]) == []


def test_boxes_normalized_and_ordered():
    out = MockDetector().detect(make_frame({"ground_truth": GROUND_TRUTH}), confidence=0.0, classes=[])
    assert out, "expected detections"
    for det in out:
        x1, y1, x2, y2 = det.bbox
        assert 0.0 <= x1 < x2 <= 1.0
        assert 0.0 <= y1 < y2 <= 1.0
        assert 0.0 <= det.confidence <= 1.0


def test_jitter_is_bounded_but_present():
    detector = MockDetector()
    frame = make_frame({"ground_truth": GROUND_TRUTH})
    runs = [detector.detect(frame, confidence=0.0, classes=[]) for _ in range(4)]
    base = runs[0]
    for other in runs[1:]:
        assert len(other) == len(base)
        moved = False
        for first, second in zip(base, other, strict=True):
            for a, b in zip(first.bbox, second.bbox, strict=True):
                assert abs(a - b) <= 2 * MOCK_JITTER + 1e-9  # each call jitters by at most +-MOCK_JITTER
                moved = moved or abs(a - b) > 0
        assert moved, "expected the jitter to actually change boxes between calls"
