"""Test-only frame sources: synthetic scenes and looped video files.

Both were product source kinds once; the product now ships only ``rtsp`` and
``onvif``. The implementations live here and ``tests/conftest.py`` registers
them for the test session through ``register_source_kind`` so the suite can
create ``synthetic`` / ``file`` cameras through the real registry, API and
capture manager.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from nanovision.cameras.source import Frame, FrameSource, SourceError
from nanovision.clock import now_unix
from nanovision.config import Settings
from nanovision.models import Camera

from .synthetic import SCENES, build_scene

try:  # pragma: no cover - trivial import guard
    import cv2
except ImportError as _exc:  # pragma: no cover
    raise ImportError("test frame sources require opencv-python") from _exc

log = logging.getLogger(__name__)


class FileSource(FrameSource):
    """Looped video-file source paced to the file's FPS (or ``target_fps``).

    The file restarts from the beginning when it ends, forever; ``Frame.seq``
    keeps increasing across loops while ``meta`` records the file index and
    loop count.
    """

    def __init__(self, path: str, target_fps: float = 15.0, name: str = "") -> None:
        self.path = str(path)
        self.target_fps = max(0.5, float(target_fps))
        self.name = name or f"file:{Path(self.path).name}"
        self._cap: cv2.VideoCapture | None = None
        self._fps = self.target_fps
        self._seq = 0
        self._index = 0
        self._loops = 0
        self._next_due = 0.0

    def open(self) -> None:
        if self._cap is not None:
            return
        if not Path(self.path).is_file():
            raise SourceError(f"video file not found: {self.path}")
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"cannot open video file: {self.path}")
        try:
            file_fps = float(cap.get(cv2.CAP_PROP_FPS))
        except (cv2.error, ValueError):  # pragma: no cover - defensive
            file_fps = 0.0
        if not np.isfinite(file_fps) or file_fps <= 0.5:
            file_fps = self.target_fps
        self._cap = cap
        self._fps = file_fps
        self._seq = 0
        self._index = 0
        self._loops = 0
        self._next_due = 0.0
        log.info("opened file source %s (fps=%.2f)", self.name, self._fps)

    def _restart(self):
        """Rewind to the beginning and return the first frame (None on failure).

        The verify-read also serves as the loop's first frame, so the caller
        must not read again after a successful restart. Some codecs cannot
        seek; a fresh open is slower but reliable.
        """
        if self._cap is None:
            return None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._loops += 1
        self._index = 0
        ok, img = self._cap.read()
        if not (ok and img is not None):
            self._cap.release()
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                cap.release()
                self._cap = None
                return None
            self._cap = cap
            self._loops += 1
            self._index = 0
            ok, img = self._cap.read()
            if not (ok and img is not None):
                return None
        return img

    def read(self) -> Frame | None:
        if self._cap is None:
            raise SourceError("file source is not open")
        ok, img = self._cap.read()
        if not (ok and img is not None):
            img = self._restart()
            if img is None:
                raise SourceError(f"video file ended and could not be restarted: {self.path}")
        # Real-time pacing: sleep until this frame is due.
        now = now_unix()
        if self._next_due <= 0.0:
            self._next_due = now
        self._next_due += 1.0 / self._fps
        delay = self._next_due - now
        if delay > 0:
            time.sleep(delay)
        elif delay < -1.0:
            # Fell badly behind (slow disk, debugger pause): resync.
            self._next_due = now + 1.0 / self._fps
        h, w = img.shape[:2]
        frame = Frame(
            data=img,
            ts=now_unix(),
            seq=self._seq,
            width=int(w),
            height=int(h),
            meta={"source": "file", "file_index": self._index, "loops": self._loops},
        )
        self._seq += 1
        self._index += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # pragma: no cover - defensive
                log.debug("error releasing file capture", exc_info=True)
            self._cap = None
            log.info("closed file source %s", self.name)

    def is_open(self) -> bool:
        return self._cap is not None


class SyntheticSource(FrameSource):
    """Wall-clock-paced rendered demo scene with ground-truth metadata.

    Frame ``t`` advances with the wall clock (``slot = elapsed * fps``), so a
    slow consumer simply skips ahead instead of building a backlog — matching
    the latest-frame semantics of the capture pipeline.

    Args:
        scene: one of :data:`SCENES`; unknown names fall back to ``"street"``.
        size: ``(width, height)`` in pixels.
        fps: target frames per second used for pacing and motion speed.
    """

    SCENES = list(SCENES)

    def __init__(self, scene: str = "street", size: tuple[int, int] = (1280, 720), fps: float = 30.0, name: str = "") -> None:
        if scene not in SCENES:
            log.warning("unknown synthetic scene %r, falling back to 'street'", scene)
            scene = "street"
        self.scene = scene
        self.size = (int(size[0]), int(size[1]))
        self.fps = max(1.0, float(fps))
        self.name = name or f"synthetic:{scene}"
        self._scene = build_scene(scene, self.size)
        self._open = False
        self._t0 = 0.0
        self._slot = 0
        self._seq = 0

    def open(self) -> None:
        """Start (or restart) wall-clock pacing. Idempotent."""
        if self._open:
            return
        self._t0 = now_unix()
        self._slot = 0
        self._open = True
        log.info("opened synthetic source %s (%dx%d @ %.1ffps)", self.name, *self.size, self.fps)

    def read(self) -> Frame | None:
        if not self._open:
            raise SourceError("synthetic source is not open")
        now = now_unix()
        late = now - (self._t0 + self._slot / self.fps)
        if late > 1.0:
            # Consumer stalled for a while: resync to the wall clock.
            self._t0 = now
            self._slot = 0
            late = 0.0
        if late < 0:
            time.sleep(min(-late, 2.0))
        t = self._slot / self.fps
        data = self._scene.render(t)
        frame = Frame(
            data=data,
            ts=now_unix(),
            seq=self._seq,
            width=self.size[0],
            height=self.size[1],
            meta={"source": "synthetic", "scene": self.scene, "ground_truth": self._scene.ground_truth(t)},
        )
        self._slot += 1
        self._seq += 1
        return frame

    def close(self) -> None:
        self._open = False

    def is_open(self) -> bool:
        return self._open

    def ground_truth(self, seq: int) -> list[dict]:
        """Ground-truth detections for a given frame ``seq`` (no rendering)."""
        return self._scene.ground_truth(seq / self.fps)


# ---------------------------------------------------------------------------
# Registration with the product's source-kind seam
# ---------------------------------------------------------------------------


def _build_synthetic(camera: Camera, settings: Settings) -> FrameSource:
    """``build_source`` branch for ``synthetic`` cameras (scene in source_url)."""
    width = min(int(camera.stream.max_width), 1920)
    size = (width, max(120, int(width * 9 / 16)))
    # Capture at least as fast as the presentation rate so raw streams
    # stay smooth; synthetic rendering is cheap enough for that.
    fps = max(camera.stream.target_fps, camera.analysis.target_fps)
    return SyntheticSource(scene=camera.source_url or "street", size=size, fps=fps, name=camera.name)


def _validate_synthetic(source_url, onvif_payload) -> str:
    """Registry validation for ``synthetic`` cameras (scene name, default street)."""
    scene = (str(source_url).strip() if source_url else "") or "street"
    if scene not in SCENES:
        raise ValueError(
            f"unknown synthetic scene: {scene!r} (expected one of {', '.join(SCENES)})"
        )
    return scene


def _build_file(camera: Camera, settings: Settings) -> FrameSource:
    """``build_source`` branch for ``file`` cameras (path in source_url)."""
    return FileSource(camera.source_url, target_fps=camera.stream.target_fps, name=camera.name)


def _validate_file(source_url, onvif_payload) -> str:
    """Registry validation for ``file`` cameras (non-empty path)."""
    url = str(source_url).strip() if source_url else ""
    if not url:
        raise ValueError("source_url is required for file cameras")
    return url


def register_test_source_kinds() -> None:
    """Register ``synthetic`` and ``file`` as accepted source kinds (idempotent)."""
    from nanovision.cameras.source import register_source_kind

    register_source_kind("synthetic", _build_synthetic, _validate_synthetic)
    register_source_kind("file", _build_file, _validate_file)
