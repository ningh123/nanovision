"""Inference stack: device resolution, detectors, tracker, annotator, engine."""

from nanovision.inference.annotator import Annotator
from nanovision.inference.detector import (
    DetectorLoadError,
    UltralyticsDetector,
    build_detector,
    build_detector_for,
    register_detector_factory,
    unregister_detector_factory,
)
from nanovision.inference.device import (
    device_display_name,
    reset_torch_device_cache,
    resolve_torch_device,
)
from nanovision.inference.pipeline import AnalysisEngine
from nanovision.inference.tracker import NullTracker, SupervisionTracker, build_tracker

__all__ = [
    "AnalysisEngine",
    "Annotator",
    "DetectorLoadError",
    "NullTracker",
    "SupervisionTracker",
    "UltralyticsDetector",
    "build_detector",
    "build_detector_for",
    "build_tracker",
    "device_display_name",
    "register_detector_factory",
    "reset_torch_device_cache",
    "resolve_torch_device",
    "unregister_detector_factory",
]
