"""Annotator stage-label chip tests.

Label chips draw above the id chip with a distinct, stable color per stage,
only when a track actually carries stage labels (zero cost otherwise).
"""

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.inference.annotator import Annotator
from nanovision.models import DetectionFrame, Track

H, W = 720, 1280


def _frame() -> np.ndarray:
    rng = np.random.default_rng(11)
    return rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)


def _dframe(tracks: list[Track]) -> DetectionFrame:
    return DetectionFrame(camera_id="cam", seq=1, ts=1.0, width=W, height=H, fps=8.0, tracks=tracks)


def _track(labels: dict | None = None) -> Track:
    kwargs = dict(track_id=3, label="person", confidence=0.9, bbox=(0.4, 0.35, 0.55, 0.8))
    if labels is not None:
        kwargs["labels"] = labels
    return Track(**kwargs)


@pytest.fixture()
def annotator():
    return Annotator(Settings())


def test_labels_change_the_render(annotator):
    plain = annotator.annotate(_frame(), _dframe([_track()]), [])
    labeled = annotator.annotate(_frame(), _dframe([_track({"ppe": ["helmet"]})]), [])
    assert not np.array_equal(plain, labeled), "stage labels must draw an extra chip"


def test_labels_absent_renders_identical_to_empty_labels(annotator):
    baseline = annotator.annotate(_frame(), _dframe([_track()]), [])
    empty = annotator.annotate(_frame(), _dframe([_track({})]), [])
    assert np.array_equal(baseline, empty), "empty labels dict must be free (no chips)"


def test_stage_chip_color_is_stable_per_stage(annotator):
    from nanovision.inference.annotator import _color_for_key

    ppe_color = _color_for_key("stage:ppe")
    smoke_color = _color_for_key("stage:smoke")
    assert ppe_color != smoke_color, "distinct stages get distinct colors"
    assert _color_for_key("stage:ppe") == ppe_color, "stage color is stable across calls"


def test_multiple_stage_labels_stack_upward_without_clash(annotator):
    track = _track({"ppe": ["helmet"], "smoke": ["cigarette"]})
    out = annotator.annotate(_frame(), _dframe([track]), [])
    assert out.shape == (H, W, 3)
    # The chip stack region above the box must differ from the single-stage
    # render (both chips actually drawn).
    single = annotator.annotate(_frame(), _dframe([_track({"ppe": ["helmet"]})]), [])
    assert not np.array_equal(single, out)
