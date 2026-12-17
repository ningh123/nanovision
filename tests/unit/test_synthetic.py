"""Unit tests for the synthetic scene generator.

Stage labels ride on ground truth as
an optional ``labels`` key (helmet workers, smokers, crates), the new ``yard``
and ``warehouse`` scenes, and per-scene determinism.
"""

import time

import numpy as np
import pytest

from helpers.sources import SyntheticSource
from helpers.synthetic import SCENES, build_scene

REQUIRED_META_KEYS = {"label", "confidence", "bbox"}
VALID_LABELS = {"person", "car", "motorcycle", "backpack"}


def _assert_valid_ground_truth(items: list[dict]) -> None:
    for item in items:
        assert REQUIRED_META_KEYS <= set(item), f"missing keys in {item}"
        assert item["label"] in VALID_LABELS
        assert 0.9 <= item["confidence"] <= 1.0
        x1, y1, x2, y2 = item["bbox"]
        for v in (x1, y1, x2, y2):
            assert 0.0 <= v <= 1.0, f"bbox coordinate {v} outside [0, 1]"
        assert x1 < x2 and y1 < y2, f"degenerate bbox {item['bbox']}"
        labels = item.get("labels")
        if labels is not None:
            assert isinstance(labels, list) and all(isinstance(lb, str) for lb in labels)


@pytest.mark.parametrize("scene", SCENES)
def test_scene_render_shape_and_dtype(scene: str) -> None:
    src = SyntheticSource(scene=scene, size=(640, 360), fps=120.0)
    src.open()
    try:
        frame = src.read()
        assert frame is not None
        assert frame.data.shape == (360, 640, 3)
        assert frame.data.dtype == np.uint8
        assert frame.width == 640 and frame.height == 360
        assert isinstance(frame.meta.get("ground_truth"), list)
        _assert_valid_ground_truth(frame.meta["ground_truth"])
        # seq increases monotonically; peek at the next frame.
        frame2 = src.read()
        assert frame2.seq == frame.seq + 1
    finally:
        src.close()
    assert not src.is_open()


@pytest.mark.parametrize("scene", SCENES)
def test_scene_ground_truth_valid_across_window(scene: str) -> None:
    scene_obj = build_scene(scene, (1280, 720))
    total = 0
    for seq in range(0, 60):
        items = scene_obj.ground_truth(seq / 30.0)
        _assert_valid_ground_truth(items)
        total += len(items)
    # Every scene has at least a few sprites visible during the window.
    assert total >= 3, f"{scene}: only {total} ground-truth entries over 2s"


@pytest.mark.parametrize("scene", SCENES)
def test_scene_motion(scene: str) -> None:
    """Sprites actually move: ground truth and pixels differ over time."""
    scene_obj = build_scene(scene, (640, 360))
    gt0 = scene_obj.ground_truth(0.0)
    gt1 = scene_obj.ground_truth(1.0)
    assert gt0 != gt1, f"{scene}: ground truth identical after 1s"
    img0 = scene_obj.render(0.0)
    img1 = scene_obj.render(1.0)
    assert not np.array_equal(img0, img1), f"{scene}: pixels identical after 1s"


def test_ground_truth_meta_matches_frame_seq() -> None:
    src = SyntheticSource(scene="parking", size=(640, 360), fps=120.0)
    src.open()
    try:
        frame = src.read()
        assert frame is not None
        assert frame.meta["ground_truth"] == src.ground_truth(frame.seq)
    finally:
        src.close()


def test_unknown_scene_falls_back_to_street() -> None:
    src = SyntheticSource(scene="definitely-not-a-scene", size=(320, 180))
    assert src.scene == "street"
    src.open()
    try:
        frame = src.read()
        assert frame is not None
        assert frame.meta["scene"] == "street"
    finally:
        src.close()


def test_scenes_constant() -> None:
    assert SyntheticSource.SCENES == ["street", "parking", "lobby", "gate", "office", "yard", "warehouse"]


def test_per_frame_render_time_720p() -> None:
    """Soft perf check with a generous margin: < 50ms per frame at 720p."""
    src = SyntheticSource(scene="street", size=(1280, 720), fps=1_000_000.0)  # no pacing sleeps
    src.open()
    try:
        src.read()  # warm-up
        start = time.perf_counter()
        n = 30
        for _ in range(n):
            src.read()
        elapsed = time.perf_counter() - start
    finally:
        src.close()
    per_frame_ms = elapsed / n * 1000.0
    assert per_frame_ms < 50.0, f"synthetic render too slow: {per_frame_ms:.1f} ms/frame"


# ---------------------------------------------------------------------------
# Stage labels in ground truth, new scenes, determinism
# ---------------------------------------------------------------------------


def test_legacy_scenes_ground_truth_has_no_labels_key() -> None:
    """Back-compat: pre-existing scenes keep the historical gt format."""
    scene = build_scene("street", (320, 180))
    for seq in range(30):
        for item in scene.ground_truth(seq / 15.0):
            assert "labels" not in item


@pytest.mark.parametrize("scene", ["yard", "warehouse"])
def test_new_scenes_render_120_frames(scene: str) -> None:
    src = SyntheticSource(scene=scene, size=(640, 360), fps=1_000_000.0)
    src.open()
    try:
        for _ in range(120):
            frame = src.read()
            assert frame is not None
            _assert_valid_ground_truth(frame.meta["ground_truth"])
    finally:
        src.close()


def test_scene_determinism_per_seed() -> None:
    a = build_scene("warehouse", (480, 270))
    b = build_scene("warehouse", (480, 270))
    assert np.array_equal(a.render(3.0), b.render(3.0))
    assert a.ground_truth(3.0) == b.ground_truth(3.0)


def test_yard_scene_contents() -> None:
    """Fence scene: parked car, >= 2 helmet workers, 1 smoker, a motorcycle."""
    scene = build_scene("yard", (640, 360))
    seen: dict[str, set] = {}
    for seq in range(150):
        for item in scene.ground_truth(seq / 12.0):
            seen.setdefault(item["label"], set()).add(tuple(item.get("labels") or ()))
    assert "car" in seen
    assert "motorcycle" in seen, "yard includes a passing motorcycle sprite"
    assert ("helmet",) in seen.get("person", set()), "yard workers carry helmet labels"
    assert ("cigarette",) in seen.get("person", set()), "yard has one smoker"


def test_warehouse_scene_contents() -> None:
    """Shelving scene: >= 3 static crates, forklift (car), >= 6 persons (2 helmet, 1 smoker)."""
    scene = build_scene("warehouse", (640, 360))
    crates = 0
    helmet_sightings = 0
    cigarette_sightings = 0
    max_persons = 0
    car_seen = False
    car_positions: list = []
    for seq in range(180):
        items = scene.ground_truth(seq / 12.0)
        persons = [i for i in items if i["label"] == "person"]
        max_persons = max(max_persons, len(persons))
        helmet_sightings += sum(1 for i in persons if "helmet" in (i.get("labels") or []))
        cigarette_sightings += sum(1 for i in persons if "cigarette" in (i.get("labels") or []))
        for item in items:
            if item["label"] == "backpack":
                crates = max(crates, sum(1 for j in items if j["label"] == "backpack"))
            if item["label"] == "car":
                car_seen = True
                car_positions.append(tuple(item["bbox"]))
    assert crates >= 3, f"expected >= 3 static crates, saw {crates}"
    assert car_seen, "forklift proxy (car class) must exist"
    assert len({p[:2] for p in car_positions}) > 1, "forklift must move (slowly)"
    assert max_persons >= 6, f"warehouse crowd needs >= 6 persons, saw {max_persons}"
    assert helmet_sightings > 0, "expected helmeted persons in the warehouse crowd"
    assert cigarette_sightings > 0, "expected a smoker in the warehouse crowd"
