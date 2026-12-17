"""Tests for the Annotator: shapes, immutability, zones, alarm, JPEG, speed."""

import time

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.inference.annotator import Annotator
from nanovision.models import Detection, DetectionFrame, Point, Track, Zone

H, W = 720, 1280


@pytest.fixture
def annotator():
    return Annotator(Settings())


def base_frame() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)


def make_dframe() -> DetectionFrame:
    return DetectionFrame(
        camera_id="cam1",
        seq=42,
        ts=1_700_000_000.0,
        width=W,
        height=H,
        fps=8.4,
        detections=[Detection(label="car", confidence=0.55, bbox=(0.6, 0.55, 0.9, 0.9))],
        tracks=[
            Track(track_id=12, label="person", confidence=0.92, bbox=(0.1, 0.2, 0.25, 0.8), age=3.2, velocity=(0.4, 0.0))
        ],
    )


def make_zones() -> list[Zone]:
    return [
        Zone(
            id="zone-poly",
            name="yard",
            kind="polygon",
            points=[Point(x=0.05, y=0.05), Point(x=0.45, y=0.05), Point(x=0.45, y=0.45), Point(x=0.05, y=0.45)],
        ),
        Zone(id="zone-line", name="gate line", kind="line", points=[Point(x=0.2, y=0.3), Point(x=0.8, y=0.3)]),
        Zone(id="zone-point", name="door", kind="point", points=[Point(x=0.6, y=0.6)], radius=0.05),
    ]


def test_shape_preserved_and_input_not_mutated(annotator):
    img = base_frame()
    before = img.copy()
    out = annotator.annotate(img, make_dframe(), make_zones())
    assert out.shape == img.shape
    assert out.dtype == img.dtype
    assert np.array_equal(img, before), "annotate must not mutate the input frame"


def test_zones_change_pixels(annotator):
    img = base_frame()
    plain = annotator.annotate(img, None, [])
    zoned = annotator.annotate(img, None, make_zones())
    assert np.any(plain != zoned), "zones should visibly change the frame"


def test_alarm_changes_border_pixels(annotator):
    img = base_frame()
    calm = annotator.annotate(img, None, [], alarm=False)
    alarm = annotator.annotate(img, None, [], alarm=True)
    assert np.any(calm != alarm)
    # The top border strip must turn red-dominant (BGR: channel 2 = red).
    top_strip = alarm[2:6, :, :]
    assert top_strip[:, :, 2].mean() > top_strip[:, :, 0].mean() + 50


def test_encode_jpeg_magic_bytes(annotator):
    img = annotator.annotate(base_frame(), make_dframe(), make_zones())
    jpeg = annotator.encode_jpeg(img, quality=70)
    assert jpeg[:3] == b"\xff\xd8\xff"
    assert annotator.encode_jpeg(img) == jpeg  # default quality == settings quality


def test_trails_and_osd_drawn(annotator):
    img = base_frame()
    extra = {"trails": {12: [(0.12, 0.75), (0.14, 0.74), (0.16, 0.73)]}, "osd_text": "Front Gate  12:00:01"}
    with_extra = annotator.annotate(img, make_dframe(), [], extra=extra)
    without = annotator.annotate(img, make_dframe(), [])
    assert np.any(with_extra != without)


def test_annotate_720p_under_100ms(annotator):
    img = base_frame()
    dframe = make_dframe()
    zones = make_zones()
    extra = {"trails": {12: [(0.12, 0.75), (0.14, 0.74)]}, "osd_text": "Front Gate  12:00:01"}
    start = time.perf_counter()
    annotator.annotate(img, dframe, zones, alarm=True, extra=extra)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 100.0, f"720p annotate took {elapsed_ms:.1f}ms"
