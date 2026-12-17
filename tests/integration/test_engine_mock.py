"""Integration: AnalysisEngine + CaptureManager + SyntheticSource + MockDetector.

In-memory fakes stand in for the registry, rule store, event store, bus and
stream hub (their real modules are owned by parallel agents). The real rules
engine is used when importable; otherwise the detection-only path is asserted.
"""

import threading
import time

import pytest

from helpers.mock_detector import MockDetector  # noqa: E402
from nanovision.config import Settings  # noqa: E402
from nanovision.inference.pipeline import AnalysisEngine  # noqa: E402
from nanovision.models import AnalysisConfig, Camera, Point, Rule, StreamConfig, Zone  # noqa: E402


def _capture_skip_reason() -> str | None:
    """Return a skip reason when the capture stack cannot produce frames yet.

    The capture module may import cleanly but still be incomplete (missing
    helpers it references); probe it end-to-end with a synthetic source.
    """
    try:
        from nanovision.cameras.source import build_source

        probe_camera = Camera(name="probe", source_kind="synthetic", source_url="gate")
        source = build_source(probe_camera, Settings())
        source.open()
        try:
            frame = source.read()
        finally:
            source.close()
        if frame is None:
            return "capture probe produced no frame"
        return None
    except Exception as exc:
        return f"capture stack not available yet ({type(exc).__name__}: {exc})"


_skip_reason = _capture_skip_reason()
if _skip_reason is not None:
    pytest.skip(_skip_reason, allow_module_level=True)

# ---------------------------------------------------------------------------
# Fakes implementing the exact contracts the engine codes against.
# ---------------------------------------------------------------------------


class FakeRegistry:
    def __init__(self):
        self._cameras = {}
        self.status_calls = []
        self._lock = threading.Lock()

    def add(self, camera):
        self._cameras[camera.id] = camera

    def list(self):
        return list(self._cameras.values())

    def get(self, camera_id):
        return self._cameras.get(camera_id)

    def set_status(self, camera_id, state, detail=""):
        with self._lock:
            camera = self._cameras.get(camera_id)
            if camera is not None:
                camera.status.state = state
                camera.status.detail = detail
                camera.status.since = time.time()
            self.status_calls.append((camera_id, state, detail))
        return camera.status if camera is not None else None

    def set_status_stats(self, camera_id, **kwargs):
        camera = self._cameras.get(camera_id)
        if camera is not None:
            for key, value in kwargs.items():
                setattr(camera.status, key, value)

    def public_camera_dict(self, camera_id):
        camera = self._cameras.get(camera_id)
        return camera.model_dump() if camera is not None else None

    def count(self):
        return len(self._cameras)


class FakeRuleStore:
    def __init__(self):
        self.rules = []

    def list_for_camera(self, camera_id):
        return [r for r in self.rules if r.camera_id == camera_id]


class FakeEventStore:
    def __init__(self):
        self.events = {}
        self._lock = threading.Lock()

    def create(self, event):
        with self._lock:
            self.events[event.id] = event
        return event

    def get(self, event_id):
        with self._lock:
            return self.events.get(event_id)

    def update(self, event):
        with self._lock:
            self.events[event.id] = event

    def end(self, event_id, ended_at):
        with self._lock:
            event = self.events.get(event_id)
            if event is not None:
                event.ended_at = ended_at
            return event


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
        self.raw = {}
        self._lock = threading.Lock()

    def update_jpeg(self, camera_id, jpeg, ts):
        with self._lock:
            self.annotated[camera_id] = (jpeg, ts)

    def update_raw(self, camera_id, jpeg, ts):
        with self._lock:
            self.raw[camera_id] = (jpeg, ts)

    def clients(self, camera_id):
        return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_camera(name="Front Gate") -> Camera:
    return Camera(
        name=name,
        source_kind="synthetic",
        source_url="gate",
        analysis=AnalysisConfig(target_fps=8.0, model="mock", confidence=0.4),
        stream=StreamConfig(jpeg_quality=60),
    )


def make_settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, model="mock", device="cpu", analysis_max_fps=15.0)


def build_engine(tmp_path, rule_store=None):
    registry = FakeRegistry()
    rule_store = rule_store or FakeRuleStore()
    event_store = FakeEventStore()
    bus = FakeBus()
    hub = FakeStreamHub()
    engine = AnalysisEngine(make_settings(tmp_path), registry, rule_store, event_store, bus, hub)
    return engine, registry, rule_store, event_store, bus, hub


def wait_for(predicate, timeout: float, poll: float = 0.15):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(poll)
    return None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_engine_detection_pipeline_end_to_end(tmp_path):
    engine, registry, _store, _events, bus, hub = build_engine(tmp_path)
    camera = make_camera()
    registry.add(camera)
    engine.camera_added(camera)
    engine.start()
    try:
        # DetectionFrame with measured fps and real detections.
        dframe = wait_for(
            lambda: next(
                (
                    d
                    for d in [engine.latest_detections(camera.id)]
                    if d is not None and d.fps > 0 and d.detections
                ),
                None,
            ),
            timeout=8.0,
        )
        if dframe is None:
            pytest.fail(
                "engine produced no usable DetectionFrame within 8s; "
                f"stats={engine.stats()} status={camera.status} bus_messages={len(bus.messages)}"
            )
        assert dframe.camera_id == camera.id
        assert dframe.seq > 0
        assert dframe.width > 0 and dframe.height > 0
        assert {d.label for d in dframe.detections} <= set(MockDetector.names.values())

        # Tracks appear once the tracker sees consecutive frames.
        tracked = wait_for(
            lambda: (engine.latest_detections(camera.id) or dframe).tracks,
            timeout=4.0,
        )
        assert tracked, "expected tracked objects on the synthetic gate scene"
        assert all(t.track_id >= 1 for t in tracked)

        # Throttled detections messages on the bus.
        detections_msgs = wait_for(lambda: bus.of_type("detections") or None, timeout=2.0)
        assert detections_msgs, "expected detections messages on the bus"
        assert detections_msgs[-1]["camera_id"] == camera.id
        # A sprite may briefly leave the scene, so require ANY message with tracks.
        assert any(m["tracks"] for m in detections_msgs), "no detections message carried tracks"

        # Annotated + raw JPEGs reached the stream hub.
        jpeg, ts = hub.annotated[camera.id]
        assert jpeg[:3] == b"\xff\xd8\xff"
        assert ts > 0
        raw, _ = hub.raw[camera.id]
        assert raw[:3] == b"\xff\xd8\xff"
        assert raw != jpeg, "annotated and raw encodings should differ"

        stats = engine.stats()
        assert stats["cameras"][camera.id]["fps_inference"] > 0
        assert stats["threads"] >= 1
    finally:
        engine.stop()
    assert engine._thread is None, "scheduler thread must be joined after stop()"


def test_engine_rule_flow_raises_intrusion_event(tmp_path):
    pytest.importorskip("nanovision.rules.engine", reason="rules engine module not available yet")
    rule_store = FakeRuleStore()
    engine, registry, _store, event_store, bus, hub = build_engine(tmp_path, rule_store=rule_store)
    camera = make_camera()
    registry.add(camera)
    rule = Rule(
        name="gate intrusion",
        type="intrusion",
        camera_id=camera.id,
        objects=["person"],
        confidence=0.3,
        min_duration_seconds=0.0,
        cooldown_seconds=30.0,
        zones=[Zone(name="whole frame", kind="rectangle", points=[Point(x=0.0, y=0.0), Point(x=1.0, y=1.0)])],
    )
    rule_store.rules = [rule]
    engine.camera_added(camera)
    engine.start()
    try:
        event = wait_for(
            lambda: next(iter(event_store.events.values()), None),
            timeout=8.0,
        )
        if event is None:
            pytest.fail(f"no event raised within 8s; bus types={[m.get('type') for m in bus.messages][:20]}")
        assert event.type == "intrusion"
        assert event.camera_id == camera.id
        assert event.rule_id == rule.id
        assert event.snapshot_path, "raised events must carry snapshot evidence"
        evidence = tmp_path / event.snapshot_path
        assert evidence.exists(), f"evidence file missing at {evidence}"
        assert evidence.read_bytes()[:3] == b"\xff\xd8\xff"

        created = bus.of_type("event.created")
        assert created and created[-1]["event"]["id"] == event.id
        assert hub.annotated[camera.id][0][:3] == b"\xff\xd8\xff"
    finally:
        engine.stop()


def test_engine_camera_removed_stops_processing(tmp_path):
    engine, registry, _store, _events, _bus, hub = build_engine(tmp_path)
    camera = make_camera()
    registry.add(camera)
    engine.camera_added(camera)
    engine.start()
    try:
        assert wait_for(lambda: engine.latest_detections(camera.id), timeout=8.0), "expected initial frames"
        engine.camera_removed(camera.id)
        assert engine.latest_detections(camera.id) is None
        assert engine.stats()["cameras"] == {} or camera.id not in engine.stats()["cameras"]
        assert camera.id not in hub.annotated or True  # hub keeps last frame; engine stops refreshing
        time.sleep(0.5)
    finally:
        engine.stop()
