"""Detector tests: build routing, class-resolution errors, stage detector.

Covers the detector regression cases:

(a) the ``settings.model == "mock"`` global override is gone — a per-camera
    model decides, ``settings.model`` only applies when the camera model is
    None;
(b) ALL requested labels unknown -> DetectionError (camera error channel)
    instead of a silent all-classes fallback; partial unknown still warns
    once and proceeds with the known classes.

Also covers :class:`MockStageDetector` (crop-overlap label semantics used by
multi-stage inference) and ``UltralyticsDetector.detect_many`` batching via a
stubbed ultralytics module (no real weights / torch needed).
"""

import sys
import types

import numpy as np
import pytest

from helpers.mock_detector import MockDetector, MockStageDetector
from nanovision.config import Settings
from nanovision.inference import detector as detector_mod
from nanovision.inference.detector import (
    DetectionError,
    DetectorLoadError,
    UltralyticsDetector,
    build_detector,
)
from nanovision.models import Camera

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Mimics the torch-tensor surface _boxes_to_detections relies on."""

    def __init__(self, array):
        self._array = np.asarray(array)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeBoxes:
    def __init__(self, rows):
        self.xyxy = _FakeTensor([r[0] for r in rows])
        self.conf = _FakeTensor([r[1] for r in rows])
        self.cls = _FakeTensor([r[2] for r in rows])

    def __len__(self):
        return len(self.xyxy.numpy())


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeYOLO:
    """Stub ultralytics.YOLO: records predict calls, returns fixed boxes."""

    names = {0: "person", 2: "car"}

    def __init__(self, path):
        self.path = path
        self.calls: list[dict] = []

    def predict(self, data, **kwargs):
        # Accept single images and lists (batched stage path).
        if isinstance(data, list):
            batch = data
        else:
            batch = [data]
        self.calls.append({"n": len(batch), **kwargs})
        wanted = kwargs.get("classes")
        rows_all = [
            ((0.1, 0.2, 0.3, 0.6), 0.9, 0),  # person
            ((0.5, 0.5, 0.9, 0.9), 0.8, 2),  # car
        ]
        results = []
        for img in batch:
            height, width = img.shape[:2] if hasattr(img, "shape") else (480, 640)
            rows = [
                ((x1 * width, y1 * height, x2 * width, y2 * height), conf, cls)
                for (x1, y1, x2, y2), conf, cls in rows_all
                if wanted is None or cls in list(wanted)
            ]
            results.append(_FakeResult(_FakeBoxes(rows)))
        return results


@pytest.fixture()
def fake_ultralytics(monkeypatch):
    """Install a stub ``ultralytics`` module so the heavy import resolves."""
    module = types.ModuleType("ultralytics")
    module.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    return module


def _camera(model=None, classes=None) -> Camera:
    return Camera(
        name="cam",
        source_kind="synthetic",
        source_url="yard",
        analysis={"model": model, "classes": classes or []},
    )


class _FrameLike:
    def __init__(self, meta=None, width=640, height=480):
        self.data = np.zeros((height, width, 3), dtype=np.uint8)
        self.meta = meta or {}
        self.width = width
        self.height = height
        self.ts = 0.0
        self.seq = 1


# ---------------------------------------------------------------------------
# Bug fix (a): per-camera model wins over the server default
# ---------------------------------------------------------------------------


def test_build_detector_camera_mock_wins_over_real_default():
    settings = Settings(model="yolo11n.pt", device="cpu")
    detector = build_detector(settings, _camera("mock"))
    assert isinstance(detector, MockDetector)


def test_build_detector_camera_model_decides_not_settings(monkeypatch):
    """settings.model='mock' must NOT force the mock path for a real camera model."""
    settings = Settings(model="mock", device="cpu")
    seen = {}

    class _FakeRealDetector:
        names = {0: "person"}

        def __init__(self, model, device, image_size, models_dir=None):
            seen["model"] = model
            seen["device"] = device

        def detect(self, frame, confidence, classes):
            return []

        def close(self):
            pass

    monkeypatch.setattr(detector_mod, "UltralyticsDetector", _FakeRealDetector)
    detector = build_detector(settings, _camera("yolo11n.pt"))
    assert not isinstance(detector, MockDetector)
    assert seen["model"] == "yolo11n.pt", "the camera's own model must reach the real detector"


def test_build_detector_falls_back_to_settings_model(fake_ultralytics):
    settings = Settings(model="yolo11n.pt", device="cpu")
    detector = build_detector(settings, _camera(None))
    assert isinstance(detector, UltralyticsDetector)
    assert detector.names[0] == "person"


def test_build_detector_settings_mock_used_when_camera_unset():
    settings = Settings(model="mock", device="cpu")
    assert isinstance(build_detector(settings, _camera(None)), MockDetector)


def test_build_detector_load_error_surfaces(fake_ultralytics, monkeypatch):
    def _boom(path):
        raise RuntimeError("bad weights")

    monkeypatch.setattr(fake_ultralytics, "YOLO", _boom)
    settings = Settings(model="yolo11n.pt", device="cpu")
    with pytest.raises(DetectorLoadError):
        build_detector(settings, _camera("yolo11n.pt"))


# ---------------------------------------------------------------------------
# Bug fix (b): all-unknown classes are an error, partial unknown warns once
# ---------------------------------------------------------------------------


def _loaded_detector() -> UltralyticsDetector:
    det = UltralyticsDetector.__new__(UltralyticsDetector)
    det.model_name = "fake.pt"
    det.device = "cpu"
    det.image_size = 320
    det._model = _FakeYOLO("fake.pt")
    det.names = dict(_FakeYOLO.names)
    det._label_to_id = {v: k for k, v in det.names.items()}
    det._warned_unknown_labels = set()
    return det


def test_all_unknown_classes_raise_detection_error():
    det = _loaded_detector()
    with pytest.raises(DetectionError):
        det.detect(_FrameLike(), confidence=0.5, classes=["helmet", "no_helmet"])


def test_partial_unknown_classes_warn_once_and_proceed():
    det = _loaded_detector()
    frame = _FrameLike()
    first = det.detect(frame, confidence=0.1, classes=["person", "helmet"])
    second = det.detect(frame, confidence=0.1, classes=["person", "helmet"])
    assert first, "known classes must still be detected"
    assert {d.label for d in first} == {"person"}
    assert [d.label for d in second] == [d.label for d in first]
    assert "helmet" in det._warned_unknown_labels, "unknown label warns once"


def test_empty_classes_keep_all_classes_behavior():
    det = _loaded_detector()
    out = det.detect(_FrameLike(), confidence=0.1, classes=[])
    assert {d.label for d in out} == {"person", "car"}


# ---------------------------------------------------------------------------
# detect_many batching
# ---------------------------------------------------------------------------


def test_detect_many_single_predict_call():
    det = _loaded_detector()
    crops = [_FrameLike() for _ in range(4)]
    results = det.detect_many(crops, confidence=0.1, classes=["person", "car"])
    assert len(results) == 4
    assert all(len(r) == 2 for r in results)
    assert len(det._model.calls) == 1, "all crops must go through ONE predict call"
    assert det._model.calls[0]["n"] == 4


def test_detect_many_empty_input_is_noop():
    det = _loaded_detector()
    assert det.detect_many([], 0.5, ["person"]) == []


# ---------------------------------------------------------------------------
# MockStageDetector: crop-overlap label semantics
# ---------------------------------------------------------------------------


GT = [
    {"label": "person", "confidence": 0.95, "bbox": [0.40, 0.30, 0.60, 0.80], "labels": ["helmet"]},
    {"label": "person", "confidence": 0.93, "bbox": [0.05, 0.30, 0.20, 0.80], "labels": []},
    {"label": "car", "confidence": 0.90, "bbox": [0.65, 0.50, 0.95, 0.90]},
]


def test_stage_detector_full_frame_emits_labels_of_covered_boxes():
    det = MockStageDetector()
    frame = _FrameLike({"ground_truth": GT, "crop_bbox": (0.0, 0.0, 1.0, 1.0)})
    out = det.detect(frame, confidence=0.5, classes=["helmet"])
    assert [d.label for d in out] == ["helmet"]
    x1, y1, x2, y2 = out[0].bbox
    assert 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0


def test_stage_detector_crop_coverage_threshold():
    det = MockStageDetector()
    # Crop tightly around the helmeted person: covers >= 60% of the gt box.
    crop_frame = _FrameLike({"ground_truth": GT, "crop_bbox": (0.40, 0.30, 0.60, 0.80)})
    out = det.detect(crop_frame, confidence=0.5, classes=["helmet"])
    assert [d.label for d in out] == ["helmet"]
    # Crop that barely overlaps (<< 60% of the box area) yields nothing.
    partial = _FrameLike({"ground_truth": GT, "crop_bbox": (0.40, 0.30, 0.45, 0.42)})
    assert det.detect(partial, confidence=0.5, classes=["helmet"]) == []


def test_stage_detector_respects_class_filter_and_confidence():
    det = MockStageDetector()
    frame = _FrameLike({"ground_truth": GT, "crop_bbox": (0.0, 0.0, 1.0, 1.0)})
    assert det.detect(frame, 0.5, ["no_helmet"]) == []
    low_conf = [dict(item, confidence=0.2) for item in GT]
    assert (
        det.detect(
            _FrameLike({"ground_truth": low_conf, "crop_bbox": (0, 0, 1, 1)}), 0.5, ["helmet"]
        )
        == []
    )


def test_stage_detector_detect_many():
    det = MockStageDetector()
    crops = [
        _FrameLike({"ground_truth": GT, "crop_bbox": (0.40, 0.30, 0.60, 0.80)}),
        _FrameLike({"ground_truth": GT, "crop_bbox": (0.05, 0.30, 0.20, 0.80)}),
    ]
    results = det.detect_many(crops, confidence=0.5, classes=["helmet"])
    assert [d.label for d in results[0]] == ["helmet"]
    assert results[1] == []


def test_primary_mock_detector_ignores_labels_key():
    """The primary mock path is unchanged by the labels ground-truth key."""
    det = MockDetector()
    out = det.detect(_FrameLike({"ground_truth": GT}), confidence=0.5, classes=[])
    assert {d.label for d in out} == {"person", "car"}
