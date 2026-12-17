"""Camera capture package: frame sources, capture manager, camera registry."""

from .registry import CameraRegistry, RevisionConflict, public_camera_dict
from .source import (
    CaptureManager,
    Frame,
    FrameSource,
    LatestFrame,
    RtspSource,
    SourceError,
    SourceKind,
    build_source,
    register_source_kind,
    source_kinds,
    unregister_source_kind,
)

__all__ = [
    "CameraRegistry",
    "CaptureManager",
    "Frame",
    "FrameSource",
    "LatestFrame",
    "RevisionConflict",
    "RtspSource",
    "SourceError",
    "SourceKind",
    "build_source",
    "public_camera_dict",
    "register_source_kind",
    "source_kinds",
    "unregister_source_kind",
]
