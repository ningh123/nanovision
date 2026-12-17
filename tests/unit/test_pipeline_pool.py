"""Worker pool + stream.stats tests.

Covers: workers=4 completes ticks for 4 synthetic cameras; per-camera
serialization (a slow detector never yields overlapping same-camera ticks);
workers=1 produces the same outcomes as the historical inline path (golden
comparison on the same scenario); stream.stats throttling, fields and
worker count.
"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.inference import pipeline as pipeline_mod
from nanovision.inference.pipeline import STREAM_STATS_MIN_INTERVAL, AnalysisEngine
from nanovision.models import AnalysisConfig, Camera, Event, Point, Rule, StreamConfig, Zone

pytest.importorskip("nanovision.cameras.source", reason="capture module not available")


# ---------------------------------------------------------------------------
# Fakes (same contracts as tests/integration/test_engine_mock.py)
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
        return self.events.get(event_id)

    def update(self, event):
        pass

    def end(self, event_id, ended_at):
        with self._lock:
            event = self.events.get(event_id)
            if event is not None:
                event.ended_at = ended_at
            return event

    def resolve(self, event_id, at):
        with self._lock:
            event = self.events.get(event_id)
            if event is not None and event.state == "open":
                event.state = "resolved"
                if event.ended_at is None:
                    event.ended_at = at
                event.closed_at = at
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


def make_camera(name="Front Gate", scene="gate", fps=8.0) -> Camera:
    return Camera(
        name=name,
        source_kind="synthetic",
        source_url=scene,
        analysis=AnalysisConfig(target_fps=fps, model="mock", confidence=0.4),
        stream=StreamConfig(jpeg_quality=60, max_width=640),
    )


def make_engine(tmp_path, workers=1, rule_store=None):
    settings = Settings(
        data_dir=tmp_path,
        model="mock",
        device="cpu",
        analysis_workers=workers,
        analysis_max_fps=15.0,
    )
    registry = FakeRegistry()
    rule_store = rule_store or FakeRuleStore()
    bus = FakeBus()
    engine = AnalysisEngine(settings, registry, rule_store, FakeEventStore(), bus, FakeStreamHub())
    return engine, registry, rule_store, bus


def wait_for(predicate, timeout: float, poll: float = 0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(poll)
    return None


# ---------------------------------------------------------------------------
# Worker pool
# ---------------------------------------------------------------------------


def test_pool_workers4_processes_four_cameras(tmp_path):
    engine, registry, _store, bus = make_engine(tmp_path, workers=4)
    cameras = [
        make_camera(f"cam-{i}", scene=("yard", "warehouse", "gate", "street")[i]) for i in range(4)
    ]
    for cam in cameras:
        registry.add(cam)
        engine.camera_added(cam)
    engine.start()
    try:
        done = wait_for(
            lambda: all(engine.latest_detections(cam.id) is not None for cam in cameras),
            timeout=10.0,
        )
        assert done, "all four cameras must produce DetectionFrames with workers=4"
        assert engine._pool is not None and engine._pool._max_workers == 4
        stream_stats = bus.of_type("stream.stats")
        assert {m["camera_id"] for m in stream_stats} >= {cam.id for cam in cameras}
    finally:
        engine.stop()
    assert engine._pool is None, "pool must be shut down with the engine"


def test_slow_detector_never_yields_concurrent_same_camera_ticks(tmp_path, monkeypatch):
    """Per-camera serialization: overlapping ticks for one camera are impossible."""
    engine, registry, _store, _bus = make_engine(tmp_path, workers=4)
    camera = make_camera("slow-cam")
    registry.add(camera)
    engine.camera_added(camera)

    spans: dict[int, list[tuple[float, float, str]]] = {}
    spans_lock = threading.Lock()

    class _SlowDetector:
        names = {0: "person"}

        def detect(self, frame, confidence, classes):
            tid = threading.get_ident()
            start = time.monotonic()
            time.sleep(0.15)
            with spans_lock:
                spans.setdefault(tid, []).append((start, time.monotonic(), camera.id))
            return []

        def close(self):
            pass

    import nanovision.inference.detector as detector_mod  # noqa: F401  (patch target is pipeline's binding)

    monkeypatch.setattr(pipeline_mod, "build_detector", lambda s, c, d: _SlowDetector())
    engine.start()
    try:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            time.sleep(0.1)
    finally:
        engine.stop()

    # Reconstruct per-camera tick spans from the recorded detect() calls: all
    # calls belong to the same camera, so no two spans may overlap regardless
    # of which worker thread ran them.
    calls = sorted(
        (start, end) for spans_for_thread in spans.values() for start, end, _cid in spans_for_thread
    )
    assert len(calls) >= 3, "expected several serialized ticks"
    for (start_a, end_a), (start_b, end_b) in zip(calls, calls[1:], strict=False):
        assert start_b >= end_a - 1e-3, (
            f"overlapping same-camera ticks: {start_a:.3f}-{end_a:.3f} vs {start_b:.3f}-{end_b:.3f}"
        )


class _InlineExecutor:
    """Duck-typed executor that runs work on the caller thread (the old path)."""

    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)

        class _Done:
            def done(self):
                return True

            def exception(self):
                return None

            def add_done_callback(self, cb):
                pass

        return _Done()

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def test_workers1_golden_matches_inline_old_path(tmp_path):
    """workers=1 through the pool == the historical inline dispatcher path.

    Both engines run the same scenario (gate scene + whole-frame intrusion
    rule); the outcomes must match: exactly one event kind raised, detections
    flowing, annotated JPEGs pushed. The inline executor additionally proves
    the dispatch wrapper adds no behavior change.
    """
    rule = None
    outcomes = []
    for mode in ("pool", "inline"):
        engine, registry, rule_store, bus = make_engine(tmp_path / mode, workers=1)
        if mode == "inline":
            engine._pool = _InlineExecutor()  # run ticks on the dispatcher thread
        camera = make_camera("golden-cam")
        registry.add(camera)
        rule = Rule(
            name="golden intrusion",
            type="intrusion",
            camera_id=camera.id,
            objects=["person"],
            confidence=0.3,
            cooldown_seconds=30.0,
            zones=[
                Zone(
                    name="all", kind="rectangle", points=[Point(x=0.0, y=0.0), Point(x=1.0, y=1.0)]
                )
            ],
        )
        rule_store.rules = [rule]
        engine.camera_added(camera)
        engine.start()
        try:
            events = wait_for(
                lambda engine=engine: list(engine._event_store.events.values()) or None,
                timeout=10.0,
            )
            detections = wait_for(lambda bus=bus: bus.of_type("detections") or None, timeout=4.0)
            assert events, f"{mode}: no event raised"
            assert detections and any(m["tracks"] for m in detections), f"{mode}: no detections"
            outcomes.append(
                {
                    "event_types": sorted({e.type for e in events}),
                    "event_states": sorted({e.state for e in events}),
                    "has_snapshot": all(bool(e.snapshot_path) for e in events),
                    "has_stream_stats": bool(bus.of_type("stream.stats")),
                }
            )
        finally:
            engine.stop()
    assert outcomes[0] == outcomes[1], f"pool and inline outcomes diverged: {outcomes}"
    assert outcomes[0]["event_types"] == ["intrusion"]


# ---------------------------------------------------------------------------
# stream.stats publishing
# ---------------------------------------------------------------------------


def test_stream_stats_fields_and_one_per_second_throttle(tmp_path):
    engine, registry, _store, bus = make_engine(tmp_path, workers=2)
    camera = make_camera("stats-cam", scene="yard")
    registry.add(camera)
    engine.camera_added(camera)
    engine.start()
    try:
        assert wait_for(lambda: len(bus.of_type("stream.stats")) >= 2, timeout=10.0), (
            "expected repeated stream.stats messages"
        )
        time.sleep(0.2)
        messages = bus.of_type("stream.stats")
    finally:
        engine.stop()

    first = messages[0]
    assert first["type"] == "stream.stats"
    assert first["camera_id"] == camera.id
    stats = first["stats"]
    for key in ("fps_capture", "fps_inference", "fps_stream", "encode_ms_ema", "workers"):
        assert key in stats, f"stream.stats missing {key}"
    assert stats["workers"] == 2

    # Throttle: every message for this camera is >= ~1s after the previous one.
    for prev, curr in zip(messages, messages[1:], strict=False):
        gap = curr["ts"] - prev["ts"]
        assert gap >= STREAM_STATS_MIN_INTERVAL - 0.05, (
            f"stream.stats published too often: {gap:.2f}s"
        )


# ---------------------------------------------------------------------------
# camera_offline health tick during outages (found by the external E2E harness)
# ---------------------------------------------------------------------------


class _DeadCapture:
    """Capture-manager stand-in for a camera whose feed died (no frames)."""

    def __init__(self, alive: bool = False):
        self._alive = alive

    def slot(self, camera_id):
        return None  # no frame available at all

    def alive(self, camera_id):
        return self._alive

    def stats(self, camera_id):
        return {
            "state": "offline",
            "detail": "",
            "fps_capture": 0.0,
            "last_frame_at": 0.0,
            "seq": -1,
        }

    def start(self):
        pass

    def stop(self):
        pass

    def remove(self, camera_id):
        pass

    def ensure(self, camera, settings=None):
        pass


def _offline_rule(camera_id: str) -> Rule:
    return Rule(
        name="watchdog",
        type="camera_offline",
        camera_id=camera_id,
        severity="high",
        params={"offline_seconds": 1.0},
        cooldown_seconds=0.0,
    )


def test_camera_offline_fires_when_frames_stop_then_clears_on_recovery(tmp_path, monkeypatch):
    pytest.importorskip("nanovision.rules.families.health", reason="health family unavailable")
    from nanovision.cameras.source import Frame, LatestFrame

    engine, registry, rule_store, bus = make_engine(tmp_path, workers=1)
    camera = make_camera(" outage-cam ".strip(), scene="yard")
    registry.add(camera)
    rule = _offline_rule(camera.id)
    rule_store.rules = [rule]
    engine.camera_added(camera)
    # Load the rule engine, then quiesce the scheduler so the test drives
    # ticks deterministically.
    engine.start()
    engine.stop()
    engine._event_store.events.clear()

    dead = _DeadCapture(alive=False)
    engine._capture = dead
    rt = engine._runtimes[camera.id]

    # Outage: no frames at all -> health ticks with camera_online=False.
    engine._tick(camera, rt)  # first health tick starts the offline timer
    assert not list(engine._event_store.events.values()), "no event after the first offline tick"
    time.sleep(1.1)
    engine._tick(camera, rt)  # offline_seconds elapsed -> event raised
    raised = [e for e in engine._event_store.events.values() if e.type == "camera_offline"]
    assert raised, "camera_offline event must fire during a frame outage"
    event = raised[0]
    assert event.kind == "health" and event.state == "open"
    assert any(m["type"] == "event.created" for m in bus.messages)
    # The status channel went offline as well.
    assert camera.status.state == "offline"

    # Recovery: fresh frames flow again; the sustained-online window clears.
    monkeypatch.setattr("nanovision.rules.families.health.OFFLINE_CLEAR_ONLINE_SECONDS", 0.4)
    slot = LatestFrame()
    seq = 0

    def _fresh_frame():
        nonlocal seq
        seq += 1
        return Frame(
            data=np.zeros((270, 480, 3), dtype=np.uint8),
            ts=time.time(),
            seq=seq,
            width=480,
            height=270,
            meta={"source": "synthetic", "scene": "yard", "ground_truth": []},
        )

    class _RecoveringCapture(_DeadCapture):
        def slot(self, camera_id):
            slot.set(_fresh_frame())
            return slot

        def alive(self, camera_id):
            return True

    engine._capture = _RecoveringCapture(alive=True)
    time.sleep(0.5)
    engine._tick(camera, rt)
    time.sleep(0.5)
    engine._tick(camera, rt)
    assert event.ended_at is not None, "health event must end once frames return"
    ended_msgs = [
        m for m in bus.messages if m["type"] == "event.updated" and m["event"]["id"] == event.id
    ]
    assert ended_msgs, "the recovery must publish event.updated"
    engine.stop()


# ---------------------------------------------------------------------------
# Outcome extensions: escalated +
# runtime_blocked processing
# ---------------------------------------------------------------------------


class _RecordingStore:
    """EventStore double that records update() calls (for escalation checks)."""

    def __init__(self):
        self.events = {}
        self.updates = []

    def create(self, event):
        self.events[event.id] = event
        return event

    def get(self, event_id):
        return self.events.get(event_id)

    def update(self, event):
        self.events[event.id] = event
        self.updates.append(event.id)

    def update_fields(self, event_id, fields):
        event = self.events.get(event_id)
        if event is None:
            return None
        if "severity" in fields:
            event.severity = fields["severity"]
        if "payload" in fields:
            event.payload = fields["payload"]
        if "track_ids" in fields:
            event.track_ids = fields["track_ids"]
        self.updates.append(event_id)
        return event

    def end(self, event_id, ended_at):
        return self.events.get(event_id)


def test_outcome_escalation_upgrades_event_and_publishes(tmp_path):
    engine, _registry, _rule_store, bus = make_engine(tmp_path, workers=1)
    engine._event_store = _RecordingStore()
    event = Event(
        type="intrusion",
        title="escalation test",
        camera_id="cam",
        rule_id="rule-esc",
        severity="medium",
    )
    engine._event_store.create(event)

    outcome = SimpleNamespace(
        raised=[],
        ended=[],
        contributors=[],
        escalated=[
            {
                "event_id": event.id,
                "severity": "critical",
                "camera_id": "cam",
                "rule_id": "rule-esc",
                "ts": 1.0,
            }
        ],
        runtime_blocked=[],
    )
    engine._process_outcome(None, None, outcome, b"")

    stored = engine._event_store.get(event.id)
    assert stored.severity == "critical"
    assert stored.payload["escalated_to"] == "critical"
    assert engine._event_store.updates == [event.id], "exactly one persisted update"
    updated = [m for m in bus.messages if m["type"] == "event.updated"]
    assert len(updated) == 1 and updated[0]["event"]["severity"] == "critical"


def test_auto_resolve_mode_resolves_ended_events(tmp_path):
    """Rule resolve_mode="auto": a condition ending must transition the event
    to the terminal `resolved` state; manual rules stay open for
    a human. Regression: the pipeline only ever called store.end(), so
    auto-resolve rules never cleared and banners spammed until acked."""
    engine, _registry, _rule_store, bus = make_engine(tmp_path)
    camera = make_camera()
    auto_rule = Rule(
        name="auto rule",
        type="presence",
        camera_id=camera.id,
        severity="medium",
        resolve_mode="auto",
        zones=[Zone(name="z", kind="rectangle", points=[Point(x=0, y=0), Point(x=1, y=1)])],
    )
    manual_rule = Rule(
        name="manual rule",
        type="intrusion",
        camera_id=camera.id,
        severity="high",
        resolve_mode="manual",
        zones=[Zone(name="z", kind="rectangle", points=[Point(x=0, y=0), Point(x=1, y=1)])],
    )
    ev_auto = Event(
        id="ev-auto", kind="rule", type="presence", severity="medium", state="open",
        title="auto", camera_id=camera.id, rule_id=auto_rule.id,
        started_at=1.0,
    )
    ev_manual = Event(
        id="ev-manual", kind="rule", type="intrusion", severity="high", state="open",
        title="manual", camera_id=camera.id, rule_id=manual_rule.id,
        started_at=2.0,
    )
    engine._event_store.create(ev_auto)
    engine._event_store.create(ev_manual)
    rt = SimpleNamespace(rules=[auto_rule, manual_rule])
    outcome = SimpleNamespace(
        raised=[],
        ended=[(ev_auto.id, 5.0), (ev_manual.id, 6.0)],
        contributors=[],
        escalated=[],
        runtime_blocked=[],
    )
    engine._process_outcome(camera, rt, outcome, b"")

    resolved = engine._event_store.get(ev_auto.id)
    assert resolved.state == "resolved", "auto rule event must resolve on end"
    assert resolved.ended_at == 5.0 and resolved.closed_at == 5.0
    manual = engine._event_store.get(ev_manual.id)
    assert manual.state == "open", "manual rule event stays open for a human"
    assert manual.ended_at == 6.0 and manual.closed_at is None
    updated = {m["event"]["id"]: m["event"]["state"] for m in bus.of_type("event.updated")}
    assert updated == {"ev-auto": "resolved", "ev-manual": "open"}


def test_auto_resolve_unknown_rule_defaults_to_manual(tmp_path):
    """An ended event whose rule vanished defaults to manual (unsafe path is
    keeping it open for a human, not silently resolving)."""
    engine, _registry, _rule_store, _bus = make_engine(tmp_path)
    camera = make_camera()
    event = Event(
        id="ev-orphan", kind="rule", type="presence", severity="low", state="open",
        title="orphan", camera_id=camera.id, rule_id="rule-gone",
        started_at=1.0,
    )
    engine._event_store.create(event)
    rt = SimpleNamespace(rules=[])
    outcome = SimpleNamespace(
        raised=[], ended=[(event.id, 3.0)], contributors=[], escalated=[], runtime_blocked=[],
    )
    engine._process_outcome(camera, rt, outcome, b"")
    stored = engine._event_store.get(event.id)
    assert stored.state == "open" and stored.ended_at == 3.0


def test_outcome_runtime_blocked_keeps_latest_per_rule(tmp_path):
    engine, _registry, _rule_store, _bus = make_engine(tmp_path, workers=1)
    outcome = SimpleNamespace(
        raised=[],
        ended=[],
        contributors=[],
        escalated=[],
        runtime_blocked=[
            {"camera_id": "cam-1", "rule_id": "rule-a", "type": "label_rule", "reason": "stage_missing"},
            {"camera_id": "cam-1", "rule_id": "rule-b", "type": "label_rule", "reason": "stage_missing"},
        ],
    )
    engine._process_outcome(None, None, outcome, b"")
    blocks = engine.runtime_blocks
    assert set(blocks) == {"rule-a", "rule-b"}
    assert blocks["rule-a"]["reason"] == "stage_missing"

    # A later tick for the same rule replaces the record (latest wins).
    outcome2 = SimpleNamespace(
        raised=[],
        ended=[],
        contributors=[],
        escalated=[],
        runtime_blocked=[
            {"camera_id": "cam-1", "rule_id": "rule-a", "type": "label_rule", "reason": "stage_missing", "ts": 2.0}
        ],
    )
    engine._process_outcome(None, None, outcome2, b"")
    assert engine.runtime_blocks["rule-a"]["ts"] == 2.0

    # Removing the camera prunes that camera's records; others survive.
    engine.camera_removed("cam-1")
    assert "rule-a" not in engine.runtime_blocks
    assert "rule-b" not in engine.runtime_blocks


def test_runtime_block_table_is_bounded(tmp_path):
    engine, _registry, _rule_store, _bus = make_engine(tmp_path, workers=1)
    for i in range(pipeline_mod.RUNTIME_BLOCKS_MAX + 20):
        engine._record_runtime_block(
            {"camera_id": "cam", "rule_id": f"rule-{i}", "type": "label_rule", "reason": "stage_missing"}
        )
    assert len(engine.runtime_blocks) <= pipeline_mod.RUNTIME_BLOCKS_MAX
    assert "rule-0" not in engine.runtime_blocks, "oldest records drop first"
    assert f"rule-{pipeline_mod.RUNTIME_BLOCKS_MAX + 19}" in engine.runtime_blocks


def test_metric_sink_forwarded_to_rule_engine(tmp_path):
    """AnalysisEngine(metric_sink=...) reaches the RuleEngine verbatim."""
    engine, _registry, _rule_store, _bus = make_engine(tmp_path, workers=1)
    sink = lambda *args, **kwargs: None  # noqa: E731
    settings = Settings(data_dir=tmp_path, model="mock", device="cpu")
    engine2 = AnalysisEngine(
        settings, FakeRegistry(), FakeRuleStore(), FakeEventStore(), FakeBus(), FakeStreamHub(), metric_sink=sink
    )
    assert engine2.metric_sink is sink
    engine2.start()
    try:
        assert engine2._rule_engine is not None
        assert engine2._rule_engine._metric_sink is sink, "the sink forwards verbatim to the rule engine"
    finally:
        engine2.stop()
    assert engine.metric_sink is None, "default engines carry no sink"
