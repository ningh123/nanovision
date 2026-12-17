"""Multi-stage inference tests.

Covers: StageConfig normalization/validation, crop batching math (padding,
clamping, letterbox), crop-stage label attach, full-frame IoU attach (+miss),
cadence gating via run_every_ms (mock clock), stage detector load failures
(camera error channel), tracker rebuild on model change (bug fix c), the
shared TRAIL_MAX_POINTS constant (bug fix g), and the ``labels`` passthrough
in the WS ``detections`` payload / DetectionFrame tracks.
"""

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.inference import pipeline as pipeline_mod
from nanovision.inference.annotator import TRAIL_MAX_POINTS as ANNOTATOR_TRAIL_MAX
from nanovision.inference.pipeline import TRAIL_MAX_POINTS, detections_payload
from nanovision.inference.stages import (
    MAX_STAGES,
    StageConfig,
    StageConfigError,
    StageExecutor,
    StageRuntime,
    bbox_iou,
    crop_box_normalized,
    crop_rect_px,
    letterbox,
    normalize_stage,
    normalize_stages,
    stage_due,
)
from nanovision.models import Camera, Detection, DetectionFrame, Track

# ---------------------------------------------------------------------------
# Configuration normalization
# ---------------------------------------------------------------------------

VALID = {"name": "ppe", "model": "mock", "input": "crop:person", "classes": ["helmet", "no_helmet"]}


def test_normalize_stage_defaults():
    stage = normalize_stage(dict(VALID))
    assert stage.name == "ppe"
    assert stage.crop_class == "person"
    assert stage.classes == ("helmet", "no_helmet")
    assert stage.confidence == 0.4
    assert stage.image_size == 224
    assert stage.run_every_ms == 500


def test_normalize_stage_full_frame_and_crop_property():
    stage = normalize_stage({"name": "s", "model": "m", "input": "full_frame", "classes": ["x"]})
    assert stage.crop_class is None


@pytest.mark.parametrize(
    "override",
    [
        {"name": " "},
        {"name": 42},
        {"model": ""},
        {"input": "side_window"},
        {"input": "crop:"},
        {"classes": "helmet"},
        {"classes": []},
        {"classes": [""]},
        {"confidence": 1.5},
        {"image_size": 16},
        {"run_every_ms": 10},
        {"bogus_key": 1},
    ],
)
def test_normalize_stage_rejects_invalid(override):
    raw = dict(VALID)
    raw.update(override)
    with pytest.raises(StageConfigError):
        normalize_stage(raw)


def test_normalize_stages_caps_and_uniqueness():
    raw = [
        dict(VALID),
        {"name": "smoke", "model": "mock", "input": "full_frame", "classes": ["cigarette"]},
    ]
    stages = normalize_stages(raw)
    assert len(stages) == 2
    too_many = [dict(VALID, name=f"s{i}") for i in range(MAX_STAGES + 1)]
    with pytest.raises(StageConfigError):
        normalize_stages(too_many)
    with pytest.raises(StageConfigError):
        normalize_stages([dict(VALID), dict(VALID)])


def test_normalize_stages_none_and_empty():
    assert normalize_stages(None) == ()
    assert normalize_stages([]) == ()
    assert normalize_stages(
        [{"name": "a", "model": "mock", "input": "full_frame", "classes": ["x"]}]
    ) == (StageConfig(name="a", model="mock", input="full_frame", classes=("x",)),)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def test_crop_box_normalized_pads_and_clamps():
    # 10% of the box size per side: height 0.4 -> 0.04 vertical padding.
    x1, y1, x2, y2 = crop_box_normalized((0.0, 0.2, 0.2, 0.6))
    assert x1 == 0.0
    assert y1 == pytest.approx(0.16)
    assert x2 == pytest.approx(0.22)
    assert y2 == pytest.approx(0.64)
    # Full coverage clamps within the unit square.
    box = crop_box_normalized((0.05, 0.05, 0.95, 0.95))
    assert box[0] == 0.0 and box[1] == 0.0 and box[2] <= 1.0 and box[3] <= 1.0


def test_crop_rect_px_matches_normalized_box():
    width, height = 960, 540
    x1, y1, x2, y2 = crop_rect_px((0.4, 0.3, 0.6, 0.7), width, height)
    expected = crop_box_normalized((0.4, 0.3, 0.6, 0.7))
    assert x1 == int(expected[0] * width)
    assert y1 == int(expected[1] * height)
    assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def test_letterbox_shape_and_padding_color():
    img = np.zeros((240, 480, 3), dtype=np.uint8)
    out = letterbox(img, 224)
    assert out.shape == (224, 224, 3)
    # 2:1 image letterboxed into a square leaves gray bars top/bottom.
    assert (out[0] == 114).all()
    assert (out[-1] == 114).all()


def test_bbox_iou_known_value_and_disjoint():
    a = (0.0, 0.0, 0.5, 0.5)
    assert bbox_iou(a, a) == pytest.approx(1.0)
    assert bbox_iou(a, (0.6, 0.6, 1.0, 1.0)) == 0.0
    assert bbox_iou(a, (0.25, 0.0, 0.75, 0.5)) == pytest.approx(0.25 / 0.75)


# ---------------------------------------------------------------------------
# Cadence (mock clock)
# ---------------------------------------------------------------------------


def test_stage_due_first_run_and_gating():
    stage = StageConfig(
        name="ppe", model="mock", input="crop:person", classes=("helmet",), run_every_ms=500
    )
    assert stage_due(stage, float("-inf"), 1000.0), "never-run stage is immediately due"
    assert not stage_due(stage, 1000.0, 1000.4)
    assert stage_due(stage, 1000.0, 1000.5)
    assert stage_due(stage, 1000.0, 1001.2)


# ---------------------------------------------------------------------------
# StageExecutor with mock stage detectors
# ---------------------------------------------------------------------------

GT = [
    {"label": "person", "confidence": 0.95, "bbox": [0.40, 0.30, 0.60, 0.80], "labels": ["helmet"]},
    {
        "label": "person",
        "confidence": 0.90,
        "bbox": [0.70, 0.30, 0.90, 0.80],
        "labels": ["cigarette"],
    },
]


class _Frame:
    def __init__(self, meta=None, width=640, height=480):
        self.data = np.zeros((height, width, 3), dtype=np.uint8)
        self.meta = meta if meta is not None else {"ground_truth": GT}
        self.width = width
        self.height = height
        self.ts = 0.0
        self.seq = 1


def _track(tid, label="person", bbox=(0.40, 0.30, 0.60, 0.80)) -> Track:
    return Track(track_id=tid, label=label, confidence=0.9, bbox=bbox)


def _camera(stages) -> Camera:
    return Camera(
        name="cam",
        source_kind="synthetic",
        source_url="yard",
        analysis={"model": "mock", "stages": tuple(stages)},
    )


def _executor(clock=None) -> StageExecutor:
    settings = Settings(model="mock", device="cpu")
    return StageExecutor(settings, "cpu", clock=clock or (lambda: 100.0))


def test_crop_stage_attaches_labels_per_track():
    camera = _camera(
        [{"name": "ppe", "model": "mock", "input": "crop:person", "classes": ["helmet"]}]
    )
    executor = _executor()
    runtime = StageRuntime()
    tracks = [
        _track(1, "person", (0.40, 0.30, 0.60, 0.80)),
        _track(2, "person", (0.70, 0.30, 0.90, 0.80)),
    ]
    executor.run_stages(camera, runtime, _Frame(), tracks)
    assert tracks[0].labels["ppe"] == ["helmet"]
    assert tracks[1].labels["ppe"] == [], "no helmet on the smoker: labels list stays empty"


def test_crop_stage_batches_all_crops_in_one_call():
    calls: list[list[tuple]] = []

    def _spy_detector(settings, stage, device):
        class _Spy:
            names = {0: "person"}

            def detect_many(self, crops, confidence, classes):
                calls.append([(c.width, c.height, c.meta.get("crop_bbox")) for c in crops])
                return [
                    [Detection(label="helmet", confidence=0.9, bbox=(0.1, 0.1, 0.5, 0.5))]
                    for _ in crops
                ]

            def detect(self, frame, confidence, classes):
                return []

        return _Spy()

    settings = Settings(model="mock", device="cpu")
    executor = StageExecutor(settings, "cpu", build=_spy_detector, clock=lambda: 100.0)
    camera = _camera(
        [{"name": "ppe", "model": "mock", "input": "crop:person", "classes": ["helmet"]}]
    )
    runtime = StageRuntime()
    tracks = [_track(i + 1, "person", (0.1 + i * 0.2, 0.3, 0.2 + i * 0.2, 0.7)) for i in range(4)]
    executor.run_stages(camera, runtime, _Frame(), tracks)
    assert len(calls) == 1, "all crops go through one detect_many call"
    assert len(calls[0]) == 4
    sizes = {(w, h) for w, h, _ in calls[0]}
    assert sizes == {(224, 224)}, "crops letterbox-resized to the stage image_size"


def test_full_frame_stage_attaches_to_iou_best_track():
    camera = _camera(
        [{"name": "ppe", "model": "mock", "input": "full_frame", "classes": ["helmet"]}]
    )
    executor = _executor()
    runtime = StageRuntime()
    tracks = [
        _track(1, "person", (0.40, 0.30, 0.60, 0.80)),
        _track(2, "person", (0.70, 0.30, 0.90, 0.80)),
    ]
    frame = _Frame(
        {
            "ground_truth": [
                {
                    "label": "person",
                    "confidence": 0.9,
                    "bbox": [0.42, 0.32, 0.58, 0.78],
                    "labels": ["helmet"],
                }
            ]
        }
    )
    executor.run_stages(camera, runtime, frame, tracks)
    assert tracks[0].labels["ppe"] == ["helmet"]
    assert "ppe" not in tracks[1].labels


def test_full_frame_stage_miss_is_ignored():
    """Stage detections with IoU <= 0.3 against every track attach to nothing."""
    camera = _camera(
        [{"name": "ppe", "model": "mock", "input": "full_frame", "classes": ["helmet"]}]
    )
    executor = _executor()
    runtime = StageRuntime()
    tracks = [_track(1, "person", (0.05, 0.05, 0.15, 0.30))]
    frame = _Frame(
        {
            "ground_truth": [
                {
                    "label": "person",
                    "confidence": 0.9,
                    "bbox": [0.80, 0.60, 0.95, 0.95],
                    "labels": ["helmet"],
                }
            ]
        }
    )
    executor.run_stages(camera, runtime, frame, tracks)
    assert tracks[0].labels == {}


def test_run_every_ms_gating_with_mock_clock():
    clock = {"now": 100.0}
    camera = _camera(
        [
            {
                "name": "ppe",
                "model": "mock",
                "input": "crop:person",
                "classes": ["helmet"],
                "run_every_ms": 1000,
            }
        ]
    )
    executor = StageExecutor(
        Settings(model="mock", device="cpu"), "cpu", clock=lambda: clock["now"]
    )
    runtime = StageRuntime()
    tracks = [_track(1)]
    frame = _Frame()

    assert executor.run_stages(camera, runtime, frame, tracks) is True
    assert tracks[0].labels["ppe"] == ["helmet"]
    tracks[0].labels.clear()

    # 0.4s later: not due -> nothing runs, no label writes.
    clock["now"] = 100.4
    assert executor.run_stages(camera, runtime, frame, tracks) is False
    assert tracks[0].labels == {}

    # 1.0s past the first run: due again.
    clock["now"] = 101.0
    assert executor.run_stages(camera, runtime, frame, tracks) is True
    assert tracks[0].labels["ppe"] == ["helmet"]


def test_stage_unknown_model_sets_camera_error(monkeypatch):
    """A stage model that cannot load surfaces on the camera error channel."""
    camera = _camera(
        [
            {
                "name": "ppe",
                "model": "missing_weights.pt",
                "input": "crop:person",
                "classes": ["helmet"],
            }
        ]
    )
    settings = Settings(model="mock", device="cpu")

    def _failing_build(settings, stage, device):
        from nanovision.inference.detector import DetectorLoadError

        raise DetectorLoadError("no such weights")

    executor = StageExecutor(settings, "cpu", build=_failing_build, clock=lambda: 100.0)
    runtime = StageRuntime()
    executor.run_stages(camera, runtime, _Frame(), [_track(1)])
    detail = executor.stage_error(runtime)
    assert detail is not None and "ppe" in detail, "stage load error must be reported"
    # The pipeline maps this detail onto the camera error status.
    assert "stage ppe" in detail


def test_invalid_stage_config_raises_for_pipeline():
    camera = _camera([{"name": "bad", "model": "mock", "input": "nope", "classes": ["x"]}])
    executor = _executor()
    with pytest.raises(StageConfigError):
        executor.stages_for(camera, StageRuntime())


# ---------------------------------------------------------------------------
# Pipeline-level integration of stage results
# ---------------------------------------------------------------------------


def test_detections_payload_includes_labels_only_when_present():
    labeled = Track(
        track_id=1,
        label="person",
        confidence=0.9,
        bbox=(0.1, 0.1, 0.2, 0.2),
        labels={"ppe": ["helmet"]},
    )
    plain = Track(track_id=2, label="person", confidence=0.8, bbox=(0.3, 0.1, 0.4, 0.2))
    dframe = DetectionFrame(
        camera_id="cam", seq=1, ts=1.0, width=640, height=480, fps=8.0, tracks=[labeled, plain]
    )
    payload = detections_payload(dframe, [labeled, plain])
    assert payload["type"] == "detections"
    assert payload["tracks"][0]["labels"] == {"ppe": ["helmet"]}
    assert "labels" not in payload["tracks"][1], (
        "back-compat: absent when a track has no stage labels"
    )


def test_trail_constant_is_shared_single_source():
    """Bug fix (g): pipeline and annotator share one TRAIL_MAX_POINTS."""
    assert TRAIL_MAX_POINTS is ANNOTATOR_TRAIL_MAX
    engine = pipeline_mod.AnalysisEngine(
        Settings(model="mock", device="cpu"),
        _NullRegistry(),
        _NullStore(),
        object(),
        _NullBus(),
        _NullHub(),
    )
    rt = pipeline_mod._CameraRuntime(Camera(name="c", source_kind="synthetic", source_url="yard"))
    from nanovision.models import Track as _Track

    engine._update_trails(
        rt, [_Track(track_id=7, label="person", confidence=0.9, bbox=(0.1, 0.1, 0.2, 0.2))]
    )
    assert rt.trails[7].maxlen == TRAIL_MAX_POINTS, "trail deque capacity uses the shared constant"


class _NullRegistry:
    def get(self, camera_id):
        return None

    def list(self):
        return []

    def set_status(self, camera_id, state, detail=""):
        return None

    def set_status_stats(self, camera_id, **kwargs):
        return None


class _NullStore:
    def list_for_camera(self, camera_id):
        return []


# ---------------------------------------------------------------------------
# Bug fix (c): tracker rebuilt (not reset) when the detector model changes
# ---------------------------------------------------------------------------


class _StubDetector:
    def __init__(self, names):
        self.names = dict(names)

    def detect(self, frame, confidence, classes):
        return []

    def close(self):
        pass


def test_tracker_rebuilt_on_model_change_with_new_names(monkeypatch):
    """Switching a camera's model gives a FRESH tracker with the new names."""
    settings = Settings(model="mock", device="cpu", analysis_max_fps=15.0)
    engine = pipeline_mod.AnalysisEngine(
        settings, _NullRegistry(), _NullStore(), object(), _NullBus(), _NullHub()
    )
    camera = Camera(
        name="cam",
        source_kind="synthetic",
        source_url="yard",
        analysis={"model": "mock"},
    )
    engine.camera_added(camera)
    rt = engine._runtimes[camera.id]

    detector_v1 = engine._ensure_detector(camera, rt)
    tracker_v1 = rt.tracker
    assert tracker_v1 is not None
    assert dict(tracker_v1.names) == dict(detector_v1.names)

    # Switch the camera to a different model with different class names.
    camera_v2 = camera.model_copy(deep=True)
    camera_v2.analysis.model = "second_model.pt"
    monkeypatch.setattr(
        pipeline_mod,
        "build_detector",
        lambda s, c, d: _StubDetector({0: "person", 3: "motorcycle"}),
    )
    detector_v2 = engine._ensure_detector(camera_v2, rt)
    tracker_v2 = rt.tracker
    assert tracker_v2 is not tracker_v1, "model switch must REBUILD the tracker, not reset it"
    assert dict(tracker_v2.names) == dict(detector_v2.names) == {0: "person", 3: "motorcycle"}

    # And back to mock: names follow the mock detector again.
    camera_v3 = camera.model_copy(deep=True)
    monkeypatch.setattr(
        pipeline_mod, "build_detector", lambda s, c, d: detector_v1.__class__ and detector_v1
    )
    detector_v3 = engine._ensure_detector(camera_v3, rt)
    assert rt.tracker is not tracker_v2
    assert dict(rt.tracker.names) == dict(detector_v3.names)


def test_camera_update_invalidates_detector_and_keeps_stages_config(monkeypatch):
    """camera_updated drops the detector cache; stage config re-normalizes."""
    camera = _camera(
        [{"name": "ppe", "model": "mock", "input": "crop:person", "classes": ["helmet"]}]
    )
    settings = Settings(model="mock", device="cpu", analysis_max_fps=15.0)
    engine = pipeline_mod.AnalysisEngine(
        settings, _NullRegistry(), _NullStore(), object(), _NullBus(), _NullHub()
    )
    try:
        engine.camera_added(camera)
        rt = engine._runtimes[camera.id]
        stages_before = engine._stages.stages_for(camera, rt.stage_runtime)
        engine.camera_updated(camera)
        assert rt.detector is None and rt.detector_key is None
        stages_after = engine._stages.stages_for(camera, rt.stage_runtime)
        assert stages_after == stages_before
    finally:
        engine.stop()


class _NullBus:
    def publish_threadsafe(self, message):
        pass


class _NullHub:
    def update_jpeg(self, camera_id, jpeg, ts):
        pass

    def update_raw(self, camera_id, jpeg, ts):
        pass

    def clients(self, camera_id):
        return 0

    def raw_clients(self, camera_id):
        return 0
