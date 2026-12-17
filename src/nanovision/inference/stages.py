"""Multi-stage inference.

A *stage* is a second detector layered on top of the primary detection path:

- ``input="full_frame"`` runs a detector over the whole frame; detections of
  the stage's classes attach to the IoU-best track (IoU > 0.3) as labels.
- ``input="crop:<class>"`` crops every matching track's bbox (normalized ->
  pixels, 10% padding, clamped), letterbox-resizes each crop to
  ``image_size``, batches all crops into ONE detector call, and attaches the
  per-crop labels to the corresponding track.

Results land in ``track.labels[stage.name] = [labels...]``
(:attr:`~nanovision.models.Track.labels`). Each stage has its own detector
instance (cached per camera like the primary detector) and its own cadence
(``run_every_ms``); stages run on the analysis worker thread after tracking
and never block the primary detection path. Stage configuration arrives as
loose dicts on ``AnalysisConfig.stages`` (models.py stays minimal) and is
strictly validated here by :func:`normalize_stages`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from nanovision.inference.detector import DetectorLoadError
from nanovision.models import Detection, Track

logger = logging.getLogger(__name__)

#: Hard cap on configured stages per camera.
MAX_STAGES = 3
DEFAULT_IMAGE_SIZE = 224
DEFAULT_RUN_EVERY_MS = 500
DEFAULT_CONFIDENCE = 0.4
FULL_FRAME_INPUT = "full_frame"
#: Padding added around a track bbox before cropping (fraction of box size).
CROP_PAD = 0.10
#: Minimum IoU between a full-frame stage detection and a track to attach.
IOU_ATTACH_THRESHOLD = 0.3
#: Letterbox padding color (YOLO convention gray).
LETTERBOX_GRAY = 114


class StageConfigError(ValueError):
    """Invalid stage configuration; surfaces on the camera error channel."""


@dataclass(frozen=True)
class StageConfig:
    """One validated stage (strict shape; built by :func:`normalize_stage`)."""

    name: str
    model: str
    input: str  # "full_frame" | "crop:<class>"
    classes: tuple[str, ...] = ()
    confidence: float = DEFAULT_CONFIDENCE
    image_size: int = DEFAULT_IMAGE_SIZE
    run_every_ms: int = DEFAULT_RUN_EVERY_MS

    @property
    def crop_class(self) -> str | None:
        """Source track class for crop stages; None for full-frame stages."""
        if self.input.startswith("crop:"):
            return self.input.split(":", 1)[1]
        return None


class CropInput:
    """Frame-like wrapper for one crop handed to a stage detector.

    Mirrors the ``Frame`` surface detectors rely on (``.data``/``.width``/
    ``.height``/``.meta``); ``meta`` copies the source frame's meta and adds
    ``crop_bbox`` — the crop's normalized bbox in full-frame coordinates — so
    a detector can relate a crop back to its frame.
    """

    __slots__ = ("data", "width", "height", "meta")

    def __init__(self, data: np.ndarray, meta: dict) -> None:
        self.data = data
        self.width = int(data.shape[1])
        self.height = int(data.shape[0])
        self.meta = meta


# ---------------------------------------------------------------------------
# Configuration normalization
# ---------------------------------------------------------------------------


def normalize_stage(raw, index: int = 0) -> StageConfig:
    """Validate one raw stage dict; raises StageConfigError with a clear reason."""
    where = f"stages[{index}]"
    if not isinstance(raw, dict):
        raise StageConfigError(f"{where}: expected an object, got {type(raw).__name__}")
    unknown = sorted(
        set(raw) - {"name", "model", "input", "classes", "confidence", "image_size", "run_every_ms"}
    )
    if unknown:
        raise StageConfigError(f"{where}: unknown key(s) {unknown}")

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise StageConfigError(f"{where}: 'name' must be a non-empty string")
    name = name.strip()
    if len(name) > 40:
        raise StageConfigError(f"{where}: 'name' too long (max 40 chars)")

    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        raise StageConfigError(f"{where} ({name}): 'model' must be a non-empty string")

    input_kind = raw.get("input")
    if not isinstance(input_kind, str) or not input_kind.strip():
        raise StageConfigError(f"{where} ({name}): 'input' must be 'full_frame' or 'crop:<class>'")
    input_kind = input_kind.strip()
    if input_kind != FULL_FRAME_INPUT and not input_kind.startswith("crop:"):
        raise StageConfigError(f"{where} ({name}): 'input' must be 'full_frame' or 'crop:<class>'")
    if input_kind.startswith("crop:") and not input_kind.split(":", 1)[1].strip():
        raise StageConfigError(f"{where} ({name}): 'crop:<class>' needs a class name")
    input_kind = input_kind.replace("crop:", "crop:", 1)
    if input_kind.startswith("crop:"):
        input_kind = f"crop:{input_kind.split(':', 1)[1].strip()}"

    classes_raw = raw.get("classes", ())
    if isinstance(classes_raw, str) or not isinstance(classes_raw, (list, tuple)):
        raise StageConfigError(f"{where} ({name}): 'classes' must be a list of strings")
    classes: list[str] = []
    for cls in classes_raw:
        if not isinstance(cls, str) or not cls.strip():
            raise StageConfigError(f"{where} ({name}): 'classes' entries must be non-empty strings")
        cls = cls.strip()
        if cls not in classes:
            classes.append(cls)
    if not classes:
        raise StageConfigError(f"{where} ({name}): 'classes' must list at least one class")

    confidence = raw.get("confidence", DEFAULT_CONFIDENCE)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        raise StageConfigError(f"{where} ({name}): 'confidence' must be a number") from None
    if not 0.05 <= confidence <= 0.99:
        raise StageConfigError(f"{where} ({name}): 'confidence' must be within 0.05..0.99")

    image_size = raw.get("image_size", DEFAULT_IMAGE_SIZE)
    try:
        image_size = int(image_size)
    except (TypeError, ValueError):
        raise StageConfigError(f"{where} ({name}): 'image_size' must be an int") from None
    if not 32 <= image_size <= 1024:
        raise StageConfigError(f"{where} ({name}): 'image_size' must be within 32..1024")

    run_every_ms = raw.get("run_every_ms", DEFAULT_RUN_EVERY_MS)
    try:
        run_every_ms = int(run_every_ms)
    except (TypeError, ValueError):
        raise StageConfigError(f"{where} ({name}): 'run_every_ms' must be an int") from None
    if run_every_ms < 50:
        raise StageConfigError(f"{where} ({name}): 'run_every_ms' must be >= 50")

    return StageConfig(
        name=name,
        model=model.strip(),
        input=input_kind,
        classes=tuple(classes),
        confidence=confidence,
        image_size=image_size,
        run_every_ms=run_every_ms,
    )


def normalize_stages(raw_stages) -> tuple[StageConfig, ...]:
    """Validate the whole ``AnalysisConfig.stages`` value (max 3, unique names)."""
    if raw_stages is None:
        return ()
    if isinstance(raw_stages, dict) or isinstance(raw_stages, str):
        raise StageConfigError("stages must be a list of stage objects")
    try:
        raw_list = list(raw_stages)
    except TypeError:
        raise StageConfigError("stages must be a list of stage objects") from None
    if len(raw_list) > MAX_STAGES:
        raise StageConfigError(f"at most {MAX_STAGES} stages are supported (got {len(raw_list)})")
    stages = tuple(normalize_stage(raw, i) for i, raw in enumerate(raw_list))
    names = [stage.name for stage in stages]
    if len(set(names)) != len(names):
        raise StageConfigError(f"stage names must be unique (got {names})")
    return stages


# ---------------------------------------------------------------------------
# Geometry helpers (pure, unit-tested)
# ---------------------------------------------------------------------------


def crop_box_normalized(
    track_bbox: tuple[float, float, float, float], pad: float = CROP_PAD
) -> tuple[float, float, float, float]:
    """Padded, clamped normalized crop rect for a normalized track bbox."""
    x1, y1, x2, y2 = (float(v) for v in track_bbox)
    px = (x2 - x1) * pad
    py = (y2 - y1) * pad
    return (
        max(0.0, x1 - px),
        max(0.0, y1 - py),
        min(1.0, x2 + px),
        min(1.0, y2 + py),
    )


def crop_rect_px(
    track_bbox: tuple[float, float, float, float], width: int, height: int, pad: float = CROP_PAD
) -> tuple[int, int, int, int]:
    """Pixel crop rect ``(x1, y1, x2, y2)`` for a normalized track bbox."""
    nx1, ny1, nx2, ny2 = crop_box_normalized(track_bbox, pad)
    x1 = max(0, min(width - 1, int(nx1 * width)))
    y1 = max(0, min(height - 1, int(ny1 * height)))
    x2 = max(x1 + 1, min(width, int(round(nx2 * width))))
    y2 = max(y1 + 1, min(height, int(round(ny2 * height))))
    return (x1, y1, x2, y2)


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Letterbox-resize an image to a square ``size``x``size`` canvas."""
    height, width = img.shape[:2]
    scale = min(size / max(width, 1), size / max(height, 1))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(
        img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), LETTERBOX_GRAY, dtype=np.uint8)
    dx = (size - new_w) // 2
    dy = (size - new_h) // 2
    canvas[dy : dy + new_h, dx : dx + new_w] = resized
    return canvas


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU of two normalized xyxy boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 1e-12 else 0.0


def stage_due(stage: StageConfig, last_run: float, now: float) -> bool:
    """Whether ``stage`` is due at monotonic ``now`` given its last run time.

    ``last_run`` of ``-inf`` (never run) is always due; otherwise the stage is
    due once ``run_every_ms`` of monotonic time elapsed.
    """
    if last_run == float("-inf") or last_run is None:
        return True
    return (now - last_run) * 1000.0 >= stage.run_every_ms


# ---------------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------------


class StageRuntime:
    """Per-camera stage state: cadence clocks, cached detectors, failures."""

    __slots__ = ("last_run", "detectors", "detector_keys", "load_errors", "stages", "raw_config")

    def __init__(self) -> None:
        self.last_run: dict[str, float] = {}
        self.detectors: dict[str, object] = {}
        self.detector_keys: dict[str, tuple] = {}
        self.load_errors: dict[str, str] = {}
        self.stages: tuple[StageConfig, ...] = ()
        self.raw_config: tuple[dict, ...] | None = None


def batched_detect(
    detector,
    crops: list[CropInput],
    confidence: float,
    classes: list[str],
    forward_lock=None,
) -> list[list[Detection]]:
    """Run all crops through ``detector`` in ONE logical call.

    Uses ``detect_many`` when the detector provides it (one batched
    ``model.predict`` for real models); otherwise falls back to per-crop
    ``detect`` calls. ``forward_lock`` serializes GPU forward passes when the
    worker pool is active on a non-CPU device.
    """
    if not crops:
        return []
    detect_many = getattr(detector, "detect_many", None)
    if callable(detect_many):
        if forward_lock is not None:
            with forward_lock:
                return list(detect_many(crops, confidence, classes))
        return list(detect_many(crops, confidence, classes))
    results: list[list[Detection]] = []
    for crop in crops:
        if forward_lock is not None:
            with forward_lock:
                dets = detector.detect(crop, confidence, classes)
        else:
            dets = detector.detect(crop, confidence, classes)
        results.append(list(dets))
    return results


class StageExecutor:
    """Runs one camera's stages with per-stage cadence and cached detectors.

    Owned by the engine; all state lives in the camera's :class:`StageRuntime`
    which only the camera's own analysis worker touches (per-camera
    serialization), so no extra locking is needed here.
    """

    def __init__(
        self,
        settings,
        device: str,
        build=None,
        forward_lock=None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._settings = settings
        self._device = device
        self._build = build or _default_stage_detector
        self._forward_lock = forward_lock
        self._clock = clock
        self._warned: dict[str, str] = {}

    # -- configuration --------------------------------------------------------

    def stages_for(self, camera, runtime: StageRuntime) -> tuple[StageConfig, ...]:
        """Validated stages for ``camera``, re-normalized when the config changes.

        Raises :class:`StageConfigError` when the raw config is invalid (the
        caller turns that into a camera error); the last valid stages remain
        cached so a bad edit does not silently enable garbage. Removed or
        renamed stages are pruned from the runtime caches (detectors closed —
        otherwise a removed torch model would stay resident forever and a
        stale load error would pin the camera in ``error`` status).
        """
        raw = tuple(getattr(camera.analysis, "stages", ()) or ())
        if runtime.raw_config == raw:
            return runtime.stages
        stages = normalize_stages(raw)  # raises StageConfigError
        keep = {stage.name for stage in stages}
        for name in [n for n in runtime.detectors if n not in keep]:
            detector = runtime.detectors.pop(name, None)
            runtime.detector_keys.pop(name, None)
            close = getattr(detector, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001 - detector cleanup must not raise
                    logger.exception("stage detector %r close failed", name)
        for name in [n for n in runtime.load_errors if n not in keep]:
            runtime.load_errors.pop(name, None)
        runtime.last_run = {
            name: ts for name, ts in runtime.last_run.items() if name in keep
        }
        runtime.stages = stages
        runtime.raw_config = raw
        return stages

    # -- execution --------------------------------------------------------------

    def run_stages(
        self,
        camera,
        runtime: StageRuntime,
        frame,
        tracks: list[Track],
        frame_meta: dict | None = None,
    ) -> bool:
        """Run every due stage for one camera; attaches labels to ``tracks``.

        Returns True when at least one stage executed (the caller may use that
        to skip redundant work). Raises :class:`StageConfigError` when the
        camera's raw stage config is invalid (the caller maps that onto the
        camera error status). A stage detector that cannot load (unknown
        model file, missing torch) records the error on the runtime and skips
        that stage until its key changes — see :meth:`stage_error`.
        """
        stages = self.stages_for(camera, runtime)
        ran_any = False
        for stage in stages:
            now = self._clock()
            last = runtime.last_run.get(stage.name, float("-inf"))
            if not stage_due(stage, last, now):
                continue
            detector = self._ensure_stage_detector(camera, stage, runtime)
            if detector is None:
                runtime.last_run[stage.name] = now
                continue
            try:
                if stage.crop_class is not None:
                    self._run_crop_stage(stage, detector, frame, tracks, frame_meta)
                else:
                    self._run_full_frame_stage(stage, detector, frame, tracks)
            except Exception:
                logger.exception("stage %r failed for camera %s", stage.name, camera.id)
            runtime.last_run[stage.name] = now
            ran_any = True
        return ran_any

    # -- internals -----------------------------------------------------------

    def _ensure_stage_detector(self, camera, stage: StageConfig, runtime: StageRuntime):
        """Cached per-camera stage detector (like the primary detector)."""
        key = (stage.model, self._device, int(stage.image_size))
        if runtime.detector_keys.get(stage.name) == key and stage.name in runtime.detectors:
            runtime.load_errors.pop(stage.name, None)
            return runtime.detectors[stage.name]
        try:
            detector = self._build(self._settings, stage, self._device)
            runtime.detectors[stage.name] = detector
            runtime.detector_keys[stage.name] = key
            runtime.load_errors.pop(stage.name, None)
            logger.info(
                "stage detector ready for camera %s: %s (%s)", camera.id, stage.name, stage.model
            )
            return detector
        except (DetectorLoadError, StageConfigError, OSError, ValueError) as exc:
            warned_key = f"{camera.id}:{stage.name}:{stage.model}"
            if self._warned.get(warned_key) != str(key):
                self._warned[warned_key] = str(key)
                logger.error(
                    "stage %r detector load failed for camera %s: %s", stage.name, camera.id, exc
                )
            runtime.load_errors[stage.name] = f"stage {stage.name}: {exc}"
            return None

    def stage_error(self, runtime: StageRuntime) -> str | None:
        """First pending stage load error (camera error status detail)."""
        for detail in runtime.load_errors.values():
            return detail
        return None

    def _run_crop_stage(
        self, stage: StageConfig, detector, frame, tracks: list[Track], frame_meta: dict | None
    ) -> None:
        """Crop matching tracks, batch-detect, attach labels per track."""
        cls = stage.crop_class
        targets = [t for t in tracks if t.label == cls]
        if not targets:
            return
        frame_data = frame.data
        width = int(frame.width or frame_data.shape[1])
        height = int(frame.height or frame_data.shape[0])
        meta = dict(frame_meta) if frame_meta is not None else dict(getattr(frame, "meta", None) or {})
        paired: list[tuple[Track, CropInput]] = []
        for track in targets:
            x1, y1, x2, y2 = crop_rect_px(track.bbox, width, height)
            crop_img = frame_data[y1:y2, x1:x2]
            if crop_img.size == 0 or crop_img.ndim != 3:
                continue
            paired.append(
                (
                    track,
                    CropInput(
                        letterbox(crop_img, stage.image_size),
                        {**meta, "crop_bbox": crop_box_normalized(track.bbox)},
                    ),
                )
            )
        if not paired:
            return
        results = batched_detect(
            detector,
            [crop for _t, crop in paired],
            stage.confidence,
            list(stage.classes),
            self._forward_lock,
        )
        for (track, _crop), dets in zip(paired, results, strict=False):
            labels: list[str] = []
            for det in dets:
                if det.label not in labels:
                    labels.append(det.label)
            track.labels[stage.name] = labels
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "stage %r crop run for %d track(s): %s",
                stage.name,
                len(paired),
                {t.track_id: t.labels.get(stage.name) for t, _ in paired},
            )

    def _run_full_frame_stage(
        self, stage: StageConfig, detector, frame, tracks: list[Track]
    ) -> None:
        """Detect over the full frame; attach labels to the IoU-best track."""
        dets = detector.detect(frame, stage.confidence, list(stage.classes))
        if not dets or not tracks:
            return
        by_id = {t.track_id: t for t in tracks}
        for det in dets:
            best_id = None
            best_iou = 0.0
            for track in tracks:
                iou = bbox_iou(det.bbox, track.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_id = track.track_id
            if best_iou <= IOU_ATTACH_THRESHOLD or best_id is None:
                continue  # unmatched stage detections are ignored (documented)
            labels = by_id[best_id].labels.setdefault(stage.name, [])
            if det.label not in labels:
                labels.append(det.label)


def _default_stage_detector(settings, stage: StageConfig, device: str = "cpu"):
    """Build the detector for one stage through the shared factory seam.

    Dispatches like the primary detector
    (:func:`nanovision.inference.detector.build_detector_for`), sized to the
    stage's ``image_size``.
    """
    from nanovision.inference.detector import build_detector_for

    return build_detector_for(
        stage.model, device or "cpu", stage.image_size, settings.models_dir, stage=True
    )
