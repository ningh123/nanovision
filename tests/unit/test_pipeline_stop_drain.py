"""Engine stop() drain regression test (teardown race).

Deterministic proof that ``AnalysisEngine.stop()`` waits (bounded) for
in-flight tick futures before shutting the worker pool down. Before the fix,
a tick could still be mid rule-listing against the database when the app
shutdown closed it — logging "rule listing failed" and silently falling back
to ``rules=[]``.
"""

import threading
import time

import pytest

from nanovision.config import Settings
from nanovision.inference.pipeline import AnalysisEngine
from nanovision.models import AnalysisConfig, Camera, StreamConfig

pytest.importorskip("nanovision.cameras.source", reason="capture module not available")


class _Registry:
    def __init__(self):
        self._cameras = {}

    def add(self, camera):
        self._cameras[camera.id] = camera

    def list(self):
        return list(self._cameras.values())

    def get(self, camera_id):
        return self._cameras.get(camera_id)

    def set_status(self, camera_id, state, detail=""):
        return None

    def set_status_stats(self, camera_id, **kwargs):
        return None

    def public_camera_dict(self, camera_id):
        return None


class _Store:
    """Rule/event store stub counting concurrent list_for_camera calls."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False

    def list_for_camera(self, camera_id):
        if self.block:
            self.entered.set()
            self.release.wait(timeout=10)
        return []

    def create(self, event):
        return event

    def get(self, event_id):
        return None

    def update(self, event):
        pass

    def end(self, event_id, ended_at):
        return None


class _Bus:
    def publish_threadsafe(self, message):
        pass


class _StreamHub:
    def update_jpeg(self, camera_id, jpeg, ts):
        pass

    def update_raw(self, camera_id, jpeg, ts):
        pass

    def raw_clients(self, camera_id):
        return 0


def _camera() -> Camera:
    return Camera(
        name="drain-cam",
        source_kind="synthetic",
        source_url="gate",
        analysis=AnalysisConfig(target_fps=8.0, model="mock", confidence=0.4),
        stream=StreamConfig(jpeg_quality=60, max_width=640),
    )


def _engine(tmp_path, store) -> AnalysisEngine:
    settings = Settings(data_dir=tmp_path, model="mock", device="cpu", analysis_workers=1)
    registry = _Registry()
    engine = AnalysisEngine(settings, registry, store, _Store(), _Bus(), _StreamHub())
    camera = _camera()
    registry.add(camera)
    engine.camera_added(camera)
    return engine


def test_stop_waits_for_inflight_tick(tmp_path):
    """stop() must not return while a tick is still listing rules."""
    store = _Store()
    store.block = True
    engine = _engine(tmp_path, store)
    engine.start()
    assert store.entered.wait(timeout=10), "no tick reached the rule listing"
    # A tick is now blocked inside list_for_camera; stop() must block on the
    # drain until it finishes instead of tearing the pool down under it.
    stopper = threading.Thread(target=engine.stop)
    stopper.start()
    time.sleep(0.3)
    assert stopper.is_alive(), "stop() returned while a tick was in flight"
    store.release.set()
    stopper.join(timeout=10)
    assert not stopper.is_alive()
    with engine._lock:
        assert not engine._inflight  # drained: nothing survives stop()


def test_stop_without_inflight_ticks_returns_promptly(tmp_path):
    store = _Store()
    engine = _engine(tmp_path, store)
    engine.start()
    engine._stop.wait(timeout=0)  # no-op sanity; engine loops on its own
    started = time.monotonic()
    engine.stop()
    assert time.monotonic() - started < 5.0  # no hang when nothing in flight
    with engine._lock:
        assert not engine._inflight
