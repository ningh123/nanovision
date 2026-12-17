"""Object detectors: the Ultralytics YOLO wrapper and the detector factory.

Heavy imports (``ultralytics``/``torch``) happen lazily inside
:class:`UltralyticsDetector` so this module stays importable on machines
without the vision stack. Model names are dispatched through
:func:`build_detector_for`: an unknown name loads an
:class:`UltralyticsDetector`; a name registered via
:func:`register_detector_factory` (test doubles, alternative backends) goes to
its registered factory instead. Both the primary detector
(:func:`build_detector`) and the analysis stages build through this seam; a
factory learns which path is calling through its ``stage`` keyword.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from nanovision.models import Detection

logger = logging.getLogger(__name__)


class DetectorLoadError(Exception):
    """Raised when a real detector cannot be loaded (missing torch, bad weights...)."""


class DetectionError(Exception):
    """Raised when detection cannot proceed for a loaded detector.

    Currently: every requested class is unknown to the model. Surfaces on the
    camera status channel as ``error`` (the pipeline reports it like a load
    failure instead of silently falling back to all-classes detection).
    """


@runtime_checkable
class Detector(Protocol):
    """A detector maps one capture frame to normalized Detections."""

    names: dict[int, str]

    def detect(self, frame, confidence: float, classes: list[str]) -> list[Detection]:
        """Run detection on a capture Frame (``.data`` BGR, ``.meta`` dict)."""
        ...

    def close(self) -> None:
        """Release model resources."""
        ...


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


def _resolve_weights(model_name: str, models_dir: Path | str | None) -> Path:
    """Resolve a model name to a local weight path.

    Names without a directory separator are looked up in ``models_dir`` first
    and then handed to Ultralytics as-is (it downloads to the CWD when the
    file is missing).
    """
    has_dir = os.sep in model_name or "/" in model_name
    if has_dir:
        return Path(model_name).expanduser()
    if models_dir:
        candidate = Path(models_dir).expanduser() / model_name
        if candidate.exists():
            return candidate
    return Path(model_name)


class UltralyticsDetector:
    """YOLO detector backed by ``ultralytics`` (lazy import, may download weights)."""

    def __init__(self, model_name: str, device: str, image_size: int = 640, models_dir: Path | str | None = None):
        self.model_name = model_name
        self.device = device
        self.image_size = int(image_size)
        try:
            from ultralytics import YOLO  # heavy import deferred on purpose
        except Exception as exc:  # torch missing/broken, bad install...
            raise DetectorLoadError(
                f"ultralytics/torch are not importable ({exc}); install the vision stack"
            ) from exc

        path = _resolve_weights(model_name, models_dir)
        if not path.exists() and not (os.sep in model_name or "/" in model_name):
            logger.info("model %r not found locally; ultralytics will download it", model_name)
        try:
            self._model = YOLO(str(path))
        except Exception as exc:
            raise DetectorLoadError(f"failed to load model {model_name!r}: {exc}") from exc

        raw_names = getattr(self._model, "names", None) or {}
        self.names: dict[int, str] = {int(k): str(v) for k, v in raw_names.items()}
        self._label_to_id = {v: k for k, v in self.names.items()}
        self._warned_unknown_labels: set[str] = set()
        logger.info("loaded model %s (%d classes) on device %s", model_name, len(self.names), device)

    def _resolve_class_ids(self, classes: list[str]) -> list[int]:
        """Map requested labels to model class ids.

        Unknown labels warn once and are ignored individually; when EVERY
        requested label is unknown, raises :class:`DetectionError` instead of
        silently running all-classes detection.
        """
        class_ids: list[int] = []
        for label in classes or []:
            cid = self._label_to_id.get(label)
            if cid is None:
                if label not in self._warned_unknown_labels:
                    self._warned_unknown_labels.add(label)
                    logger.warning("class %r not provided by model %s; ignoring", label, self.model_name)
            else:
                class_ids.append(cid)
        if (classes or []) and not class_ids:
            raise DetectionError(
                f"model {self.model_name!r} provides none of the requested classes: {', '.join(classes)}"
            )
        return class_ids

    def detect(self, frame, confidence: float, classes: list[str]) -> list[Detection]:
        """Run ``model.predict`` on the frame's BGR image and normalize results."""
        data = getattr(frame, "data", None)
        if data is None:
            data = frame  # tolerate a raw ndarray being passed
        class_ids = self._resolve_class_ids(classes)

        results = self._model.predict(
            data,
            conf=float(confidence),
            imgsz=self.image_size,
            device=self.device,
            classes=class_ids or None,
            verbose=False,
        )
        result = results[0] if results else None
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        width = int(getattr(frame, "width", 0) or data.shape[1])
        height = int(getattr(frame, "height", 0) or data.shape[0])
        return self._boxes_to_detections(boxes, width, height)

    def detect_many(self, frames, confidence: float, classes: list[str]) -> list[list[Detection]]:
        """Batched stage inference: ONE ``model.predict`` call for all crops.

        ``frames`` are frame-like objects (``.data`` BGR ndarray); returns one
        Detection list per input, boxes normalized per input image.
        """
        images = [frame.data for frame in frames]
        if not images or any(img is None for img in images):
            return [[] for _ in frames]
        class_ids = self._resolve_class_ids(classes)
        results = self._model.predict(
            images,
            conf=float(confidence),
            imgsz=self.image_size,
            device=self.device,
            classes=class_ids or None,
            verbose=False,
        )
        out: list[list[Detection]] = []
        for frame, result in zip(frames, results, strict=False):
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                out.append([])
                continue
            img = frame.data
            out.append(self._boxes_to_detections(boxes, int(img.shape[1]), int(img.shape[0])))
        return out

    def _boxes_to_detections(self, boxes, width: int, height: int) -> list[Detection]:
        """Normalize one ultralytics ``Boxes`` result to Detections."""
        width = max(int(width), 1)
        height = max(int(height), 1)
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float64)
        confs = boxes.conf.detach().cpu().numpy().astype(np.float64)
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        out: list[Detection] = []
        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss, strict=False):
            label = self.names.get(int(cls), f"class_{int(cls)}")
            out.append(
                Detection(
                    label=label,
                    confidence=float(conf),
                    bbox=(
                        _clamp01(float(x1) / width),
                        _clamp01(float(y1) / height),
                        _clamp01(float(x2) / width),
                        _clamp01(float(y2) / height),
                    ),
                )
            )
        return out

    def close(self) -> None:
        """Drop the model reference (no explicit teardown required)."""
        self._model = None


#: ``(model, device, image_size, models_dir, *, stage: bool) -> Detector`` for a
#: registered name; ``stage`` is True when an analysis stage (not the primary
#: detector) is being built.
DetectorFactory = Callable[..., Detector]

_FACTORIES: dict[str, DetectorFactory] = {}
_FACTORIES_LOCK = threading.Lock()


def register_detector_factory(model: str, factory: DetectorFactory) -> None:
    """Route every detector build for ``model`` through ``factory``.

    The seam is process-wide and intended for test doubles and alternative
    inference backends; it covers both the primary detector
    (:func:`build_detector`) and the analysis stages. Re-registering a name
    replaces its factory.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("detector model name must be a non-empty string")
    with _FACTORIES_LOCK:
        _FACTORIES[model] = factory


def unregister_detector_factory(model: str) -> None:
    """Remove a registered factory (no-op when unknown)."""
    with _FACTORIES_LOCK:
        _FACTORIES.pop(model, None)


def build_detector_for(
    model: str,
    device: str = "cpu",
    image_size: int = 640,
    models_dir: Path | str | None = None,
    *,
    stage: bool = False,
) -> Detector:
    """Build a detector for ``model``: registered factory first, else YOLO.

    ``stage=True`` marks an analysis-stage build (see
    :class:`~nanovision.inference.stages.StageExecutor`); the YOLO path ignores
    it. May raise :class:`DetectorLoadError` when the real model cannot load.
    """
    with _FACTORIES_LOCK:
        factory = _FACTORIES.get(model)
    if factory is not None:
        return factory(model, device, int(image_size), models_dir, stage=stage)
    return UltralyticsDetector(model, device, int(image_size), models_dir=models_dir)


def build_detector(settings, camera, device: str = "cpu") -> Detector:
    """Build the detector for ``camera`` on ``device``.

    The per-camera model decides: ``camera.analysis.model`` wins over the
    server default ``settings.model``; the name is then dispatched through
    :func:`build_detector_for`.
    """
    model = getattr(getattr(camera, "analysis", None), "model", None) or settings.model
    return build_detector_for(model, device, settings.image_size, settings.models_dir)
