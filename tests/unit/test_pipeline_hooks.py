"""Post-tick hook tests (AnalysisEngine surface).

Contract under test: ``register_post_tick`` / ``unregister_post_tick``;
``callback(camera_id, frame_bgr, tracks, ts)`` invoked on the analysis worker
thread after the rule tick; exceptions logged (WARNING, throttled to one per
callback per 60 s) and swallowed; ``close()`` clears hooks; no hooks ->
zero-overhead guard (the invocation path is never entered).
"""

import threading
import time

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.inference.pipeline import AnalysisEngine
from nanovision.models import AnalysisConfig, Camera, StreamConfig

pytest.importorskip("nanovision.cameras.source", reason="capture module not available")


class FakeRegistry:
    def __init__(self):
        self._cameras = {}

    def add(self, camera):
        self._cameras[camera.id] = camera

    def list(self):
        return list(self._cameras.values())

    def get(self, camera_id):
        return self._cameras.get(camera_id)

    def set_status(self, camera_id, state, detail=""):
        camera = self._cameras.get(camera_id)
        if camera is not None:
            camera.status.state = state
        return None

    def set_status_stats(self, camera_id, **kwargs):
        return None

    def public_camera_dict(self, camera_id):
        return None


class FakeRuleStore:
    def list_for_camera(self, camera_id):
        return []


class FakeEventStore:
    def create(self, event):
        return event

    def get(self, event_id):
        return None

    def update(self, event):
        pass

    def end(self, event_id, ended_at):
        return None


class FakeBus:
    def __init__(self):
        self.messages = []
        self._lock = threading.Lock()

    def publish_threadsafe(self, message):
        with self._lock:
            self.messages.append(dict(message))

    def of_type(self, message_type):
        with self._lock:
            return [m for m in self.messages if m.get("type") == message_type]


class FakeStreamHub:
    def __init__(self):
        self.annotated = {}
        self._lock = threading.Lock()

    def update_jpeg(self, camera_id, jpeg, ts):
        with self._lock:
            self.annotated[camera_id] = (jpeg, ts)

    def update_raw(self, camera_id, jpeg, ts):
        pass

    def clients(self, camera_id):
        return 0

    def raw_clients(self, camera_id):
        return 0


def make_camera(name="hook-cam", scene="yard") -> Camera:
    return Camera(
        name=name,
        source_kind="synthetic",
        source_url=scene,
        analysis=AnalysisConfig(target_fps=8.0, model="mock", confidence=0.4),
        stream=StreamConfig(jpeg_quality=60, max_width=640),
    )


def make_engine(tmp_path, workers=2):
    settings = Settings(data_dir=tmp_path, model="mock", device="cpu", analysis_workers=workers)
    registry = FakeRegistry()
    engine = AnalysisEngine(
        settings, registry, FakeRuleStore(), FakeEventStore(), FakeBus(), FakeStreamHub()
    )
    return engine, registry


def wait_for(predicate, timeout: float, poll: float = 0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(poll)
    return None


# ---------------------------------------------------------------------------
# Registration + invocation contract
# ---------------------------------------------------------------------------


def test_hook_called_with_contract_args_on_worker_thread(tmp_path):
    engine, registry = make_engine(tmp_path, workers=2)
    camera = make_camera()
    registry.add(camera)
    engine.camera_added(camera)
    calls: list[tuple] = []
    thread_ids: set[int] = set()
    done = threading.Event()

    def hook(camera_id, frame, tracks, ts):
        calls.append((camera_id, frame, list(tracks), ts))
        thread_ids.add(threading.get_ident())
        if len(calls) >= 3:
            done.set()

    engine.register_post_tick(hook)
    engine.start()
    try:
        assert done.wait(10.0), "hook was not invoked within 10s"
    finally:
        engine.stop()

    assert len(calls) >= 3
    for camera_id, frame, tracks, ts in calls:
        assert camera_id == camera.id
        assert isinstance(frame, np.ndarray) and frame.ndim == 3, "hook receives the raw BGR frame"
        assert isinstance(tracks, list)
        assert all(hasattr(t, "bbox") for t in tracks)
        assert isinstance(ts, float) and ts > 0
    assert all(tid != threading.get_ident() for tid in thread_ids), (
        "hooks must not run on the main/test thread"
    )


def test_unregister_stops_invocations(tmp_path):
    engine, registry = make_engine(tmp_path)
    camera = make_camera()
    registry.add(camera)
    engine.camera_added(camera)
    calls = []
    gate = threading.Event()

    def hook(camera_id, frame, tracks, ts):
        calls.append(camera_id)
        gate.set()

    engine.register_post_tick(hook)
    engine.start()
    try:
        assert gate.wait(10.0), "hook never ran before unregister"
        engine.unregister_post_tick(hook)
        count_after_unregister = len(calls)
        assert wait_for(lambda: engine.latest_detections(camera.id) is not None, timeout=5.0), (
            "engine should keep ticking after unregister"
        )
        time.sleep(0.5)
        assert len(calls) == count_after_unregister, "unregistered hook must not be called again"
    finally:
        engine.stop()


def test_duplicate_registration_is_single_hook(tmp_path):
    engine, _registry = make_engine(tmp_path)

    def hook(*_args):
        pass

    engine.register_post_tick(hook)
    engine.register_post_tick(hook)
    assert engine._post_ticks.count(hook) == 1
    engine.unregister_post_tick(hook)
    assert engine._post_ticks == []
    engine.unregister_post_tick(hook)  # unknown -> ignored


# ---------------------------------------------------------------------------
# Exception guarding + throttled warning
# ---------------------------------------------------------------------------


def test_hook_exception_swallowed_and_warning_throttled(tmp_path, caplog):
    engine, registry = make_engine(tmp_path)
    camera = make_camera()
    registry.add(camera)
    engine.camera_added(camera)

    def bad_hook(camera_id, frame, tracks, ts):
        raise RuntimeError("reid exploded")

    engine.register_post_tick(bad_hook)
    engine.start()
    try:
        assert wait_for(lambda: engine.latest_detections(camera.id) is not None, timeout=8.0), (
            "a failing hook must not stop analysis ticks"
        )
        # Keep ticking long past the 60s throttle window? No: assert the
        # throttle bookkeeping instead (waiting 60s is not viable in CI).
        assert engine._post_tick_warned_at, "first failure should be recorded for throttling"
        with caplog.at_level("WARNING"):
            before = len([r for r in caplog.records if "post-tick hook" in r.getMessage()])
            engine._run_post_ticks(camera.id, np.zeros((4, 4, 3), np.uint8), [], 1.0)
            engine._run_post_ticks(camera.id, np.zeros((4, 4, 3), np.uint8), [], 1.0)
            logged = [r for r in caplog.records if "post-tick hook" in r.getMessage()]
        assert len(logged) - before <= 1, "repeat failures within 60s must NOT warn again"
    finally:
        engine.stop()


def test_close_clears_hooks(tmp_path):
    engine, _registry = make_engine(tmp_path)
    hook = lambda *args: None  # noqa: E731
    engine.register_post_tick(hook)
    assert engine._post_ticks == [hook]
    engine.close()
    assert engine._post_ticks == []
    engine.close()  # idempotent
    engine.stop()  # stop also clears (already empty)


def test_no_hooks_means_invocation_path_not_entered(tmp_path, monkeypatch):
    """Zero-overhead guard: without hooks, _run_post_ticks is never called."""
    engine, registry = make_engine(tmp_path)
    camera = make_camera()
    registry.add(camera)
    engine.camera_added(camera)
    entered = []
    monkeypatch.setattr(engine, "_run_post_ticks", lambda *a, **k: entered.append(a))
    engine.start()
    try:
        assert wait_for(lambda: engine.latest_detections(camera.id) is not None, timeout=8.0)
        time.sleep(0.4)
    finally:
        engine.stop()
    assert entered == [], "the hook runner must not be entered when no hooks are registered"
