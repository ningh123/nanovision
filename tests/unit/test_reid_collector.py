"""Unit tests for the ReID post-tick collector."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.db import Database
from nanovision.reid.collector import ReIDCollector, crop_with_padding
from nanovision.reid.store import ReidStore

FRAME_SIZE = (120, 90)  # (height, width)


class FakeEngine:
    """Stands in for the engine hook contract."""

    def __init__(self):
        self.callbacks = []

    def register_post_tick(self, callback):
        self.callbacks.append(callback)
        return lambda: self.callbacks.remove(callback)


class EngineWithoutHook:
    """Engine without the post-tick contract."""


class FakeEmbedder:
    kind = "colorhist_v1"
    dim = 8

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0

    def embed(self, crop_bgr):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        mean = float(np.asarray(crop_bgr).mean()) / 255.0
        vector = np.full(self.dim, mean, dtype=np.float32)
        return vector / max(1e-6, float(np.linalg.norm(vector)))


@pytest.fixture()
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture()
def store(settings, tmp_path):
    s = ReidStore(Database(tmp_path / "nanovision.db"), settings, flush_seconds=3600.0)
    yield s
    s.close()


@pytest.fixture()
def frame():
    img = np.random.default_rng(1).integers(0, 255, (*FRAME_SIZE, 3), dtype=np.uint8)
    return SimpleNamespace(data=img, width=FRAME_SIZE[1], height=FRAME_SIZE[0])


def _person(track_id=1, confidence=0.9, bbox=(0.2, 0.2, 0.8, 0.8)):
    return SimpleNamespace(track_id=track_id, label="person", confidence=confidence, bbox=bbox)


def _track(**overrides):
    base = dict(track_id=1, label="person", confidence=0.9, bbox=(0.2, 0.2, 0.8, 0.8))
    base.update(overrides)
    return SimpleNamespace(**base)


class EngineLikeW2B:
    """Mirrors the AnalysisEngine hook API (returns None, has
    ``unregister_post_tick``) so the collector must use its fallback path."""

    def __init__(self):
        self.callbacks = []

    def register_post_tick(self, callback):
        self.callbacks.append(callback)  # returns None, like the real engine

    def unregister_post_tick(self, callback):
        try:
            self.callbacks.remove(callback)
        except ValueError:
            pass


class TestRegistration:
    def test_register_uses_post_tick_hook(self, store, settings, frame):
        engine = FakeEngine()
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        collector.register(engine)
        assert len(engine.callbacks) == 1
        callback = engine.callbacks[0]
        callback("cam1", frame, [_person()], 100.0)
        assert store.counts()["total"] == 1

    def test_register_raises_without_hook(self, store, settings):
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        with pytest.raises(RuntimeError, match="register_post_tick"):
            collector.register(EngineWithoutHook())

    def test_raw_ndarray_frame_contract(self, store, settings):
        """The engine passes a raw BGR ndarray, not a Frame object."""
        engine = EngineLikeW2B()
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        collector.register(engine)
        img = np.random.default_rng(7).integers(0, 255, (120, 90, 3), dtype=np.uint8)
        engine.callbacks[0]("cam1", img, [_person(track_id=9)], 100.0)
        store.flush()  # tracks() reads SQLite; rows flush in batches
        rows = store.tracks(limit=10)[0]
        assert len(rows) == 1
        assert rows[0]["track_key"] == 9

    def test_unregister_falls_back_to_engine_method(self, store, settings):
        engine = EngineLikeW2B()
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        collector.register(engine)
        collector.unregister()
        assert engine.callbacks == []

    def test_unregister_removes_callback(self, store, settings):
        engine = FakeEngine()
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        collector.register(engine)
        collector.unregister()
        assert engine.callbacks == []
        collector.unregister()  # idempotent
        collector.close()  # alias is safe too

    def test_disabled_collector_ignores_ticks(self, tmp_path, store):
        settings = Settings(data_dir=tmp_path / "data", reid_enabled="0")
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        assert collector.enabled is False
        engine = FakeEngine()
        collector.register(engine)
        engine.callbacks[0]("cam1", None, [_person()], 100.0)
        assert store.counts()["total"] == 0

    def test_no_embedder_disables(self, store, settings):
        collector = ReIDCollector(store, None, settings)
        assert collector.enabled is False
        assert "embedder" in collector.reason


class TestTrackFiltering:
    def test_person_conf_height_filters(self, store, settings, frame):
        embedder = FakeEmbedder()
        collector = ReIDCollector(store, embedder, settings)
        collector._process(
            "cam1",
            frame,
            [
                _track(track_id=1, label="person", confidence=0.9),  # kept
                _track(track_id=2, label="person", confidence=0.4),  # conf < 0.5
                _track(track_id=3, label="car", confidence=0.9),  # not a person
                _track(
                    track_id=4, label="person", confidence=0.9, bbox=(0.4, 0.9, 0.6, 1.0)
                ),  # 12 px tall
                _track(
                    track_id=5, label="person", confidence=0.9, bbox=(0.4, 0.8, 0.6, 1.0)
                ),  # 24 px: kept
            ],
            100.0,
        )
        assert embedder.calls == 2
        assert store.counts()["total"] == 2
        keys = {row["track_key"] for row in store.tracks(limit=10)[0]}
        assert keys == {1, 5}

    def test_degenerate_bbox_ignored(self, store, settings, frame):
        collector = ReIDCollector(store, FakeEmbedder(), settings)
        collector._process("cam1", frame, [_track(bbox=(0.8, 0.2, 0.1, 0.9))], 100.0)
        assert store.counts()["total"] == 0


class TestThrottle:
    def test_reembed_not_before_8_seconds(self, store, settings, frame):
        embedder = FakeEmbedder()
        collector = ReIDCollector(store, embedder, settings)
        collector._process("cam1", frame, [_person()], 100.0)
        collector._process("cam1", frame, [_person()], 103.0)  # within 8 s
        collector._process("cam1", frame, [_person()], 104.0)  # still within
        assert embedder.calls == 1
        assert store.counts()["total"] == 1
        collector._process("cam1", frame, [_person()], 108.5)  # >= 8 s later
        assert embedder.calls == 2
        assert store.counts()["total"] == 2

    def test_throttle_is_per_camera_and_track(self, store, settings, frame):
        embedder = FakeEmbedder()
        collector = ReIDCollector(store, embedder, settings)
        collector._process("cam1", frame, [_person(track_id=1), _person(track_id=2)], 100.0)
        collector._process("cam2", frame, [_person(track_id=1)], 100.0)
        assert embedder.calls == 3
        assert store.counts()["total"] == 3


class TestBudgetGuard:
    def test_slow_embedder_defers_remaining_candidates(self, store, settings, frame):
        embedder = FakeEmbedder(delay=0.025)  # 25 ms per embed > 10 ms budget
        collector = ReIDCollector(store, embedder, settings)
        tracks = [_person(track_id=i) for i in range(3)]
        collector._process("cam1", frame, tracks, 100.0)
        # First embed always runs; the budget then defers the rest.
        assert embedder.calls == 1
        assert store.counts()["total"] == 1
        collector._process("cam1", frame, tracks, 100.0)  # same tick time, new tick
        assert embedder.calls == 2  # next candidate, still one per tick
        assert store.counts()["total"] == 2

    def test_fast_embedder_processes_all(self, store, settings, frame):
        embedder = FakeEmbedder(delay=0.0)
        collector = ReIDCollector(store, embedder, settings)
        tracks = [_person(track_id=i) for i in range(5)]
        collector._process("cam1", frame, tracks, 100.0)
        assert embedder.calls == 5
        assert store.counts()["total"] == 5


class TestSafety:
    def test_callback_exception_never_propagates(self, store, settings, frame):
        class BadEmbedder(FakeEmbedder):
            def embed(self, crop_bgr):
                raise RuntimeError("boom")

        collector = ReIDCollector(store, BadEmbedder(), settings)
        # Must not raise even though the embedder explodes mid-tick.
        collector._on_tick("cam1", frame, [_person()], 100.0)
        assert store.counts()["total"] == 0

    def test_max_pending_per_tick(self, store, settings, frame):
        embedder = FakeEmbedder()
        collector = ReIDCollector(store, embedder, settings)
        tracks = [_person(track_id=i) for i in range(20)]
        collector._process("cam1", frame, tracks, 100.0)
        assert embedder.calls == 8  # MAX_PENDING_PER_TICK


class TestCropWithPadding:
    def test_padding_clamped_to_frame(self):
        img = np.zeros((100, 80, 3), dtype=np.uint8)
        # Box already touching the border: 10% padding must clamp, not wrap.
        crop = crop_with_padding(img, (0.0, 0.0, 0.5, 1.0))
        assert crop is not None
        assert crop.shape[0] == 100  # full height (clamped)
        assert 40 <= crop.shape[1] <= 50

    def test_degenerate_boxes_return_none(self):
        img = np.zeros((100, 80, 3), dtype=np.uint8)
        assert crop_with_padding(img, (0.9, 0.9, 0.1, 0.1)) is None
        assert crop_with_padding(img, (1.2, 1.2, 1.5, 1.5)) is None
        assert crop_with_padding(img, None) is None
        assert crop_with_padding(None, (0, 0, 1, 1)) is None

    def test_crop_extracts_region(self):
        img = np.zeros((100, 80, 3), dtype=np.uint8)
        img[50:60, 20:30] = 255
        crop = crop_with_padding(img, (0.25, 0.5, 0.375, 0.6), pad_fraction=0.0)
        assert crop is not None
        assert crop.mean() > 0
