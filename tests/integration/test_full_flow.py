"""Integration: every real subsystem wired end to end (no fakes).

CameraRegistry (SQLite) + RuleStore + EventStore + EventBus + StreamHub +
AnalysisEngine (with its real CaptureManager, SyntheticSource and
MockDetector). A synthetic gate camera plus a whole-frame intrusion rule must
produce, within a few seconds:

- ``engine.latest_detections`` for the camera,
- a persisted open event matching the seeded rule,
- snapshot evidence JPEG on disk under ``settings.evidence_dir``,
- an ``event.created`` message on a real bus subscriber,
- annotated + raw JPEG in the StreamHub,
- camera status ``online`` persisted to SQLite (after the stats-coalescing
  flush), demonstrating the registry write-coalescing path in a real flow.

Slow-tolerant: bounded waits keep the whole test well under 15 s.
"""

import asyncio
import threading
import time
from pathlib import Path

import pytest

from nanovision.cameras.registry import CameraRegistry
from nanovision.config import Settings
from nanovision.db import Database
from nanovision.events.bus import EventBus
from nanovision.events.store import EventStore
from nanovision.inference.pipeline import AnalysisEngine
from nanovision.models import Camera
from nanovision.rules.store import RuleStore
from nanovision.server.streaming import StreamHub

JPEG_SOI = b"\xff\xd8\xff"


def _capture_skip_reason() -> str | None:
    """Skip reason when the capture stack cannot produce a frame."""
    try:
        from nanovision.cameras.source import build_source

        probe = Camera(name="probe", source_kind="synthetic", source_url="gate")
        source = build_source(probe, Settings())
        source.open()
        try:
            frame = source.read()
        finally:
            source.close()
        return None if frame is not None else "capture probe produced no frame"
    except Exception as exc:
        return f"capture stack not available ({type(exc).__name__}: {exc})"


_skip_reason = _capture_skip_reason()
if _skip_reason is not None:
    pytest.skip(_skip_reason, allow_module_level=True)


def wait_for(predicate, timeout: float, poll: float = 0.1):
    """Poll ``predicate`` until truthy; returns the value or None on timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(poll)
    return None


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def test_full_flow_registry_rules_events_bus_engine(tmp_path):
    settings = Settings(data_dir=tmp_path, model="mock", device="cpu", analysis_max_fps=15.0)
    settings.ensure_dirs()
    db = Database(settings.db_path)

    registry = CameraRegistry(db, settings)
    registry.load()
    camera = registry.create(
        {
            "name": "Full Flow Gate",
            "source_kind": "synthetic",
            "source_url": "gate",
            "location": "integration",
            "analysis": {"model": "mock", "mode": "always_on", "target_fps": 8.0, "confidence": 0.4},
            "stream": {"jpeg_quality": 60},
        }
    )

    rule_store = RuleStore(db)
    rule = rule_store.create(
        {
            "name": "full flow intrusion",
            "type": "intrusion",
            "camera_id": camera.id,
            "objects": ["person"],
            "confidence": 0.3,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 30.0,
            "armed": True,
            "enabled": True,
            "zones": [
                {
                    "name": "whole frame",
                    "kind": "rectangle",
                    "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
                }
            ],
        }
    )

    event_store = EventStore(db)
    stream_hub = StreamHub()

    # Real bus on a private background loop (the engine publishes from its
    # scheduler thread via publish_threadsafe -> call_soon_threadsafe).
    bus = EventBus()
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, name="nv-test-bus-loop", daemon=True)
    loop_thread.start()
    bus.set_loop(loop)
    sub_id = bus.subscribe()

    engine = AnalysisEngine(settings, registry, rule_store, event_store, bus, stream_hub)
    engine.start()
    try:
        # 1) Latest detections flow through the real capture + mock detector.
        dframe = wait_for(lambda: engine.latest_detections(camera.id), timeout=8.0)
        assert dframe is not None, "engine produced no DetectionFrame within 8s"
        assert dframe.camera_id == camera.id
        assert dframe.seq > 0 and dframe.width > 0 and dframe.height > 0

        # 2) The seeded rule raises a persisted, open event.
        def _raised_event():
            events, _cursor = event_store.query(camera_id=camera.id, rule_id=rule.id)
            return events[0] if events else None

        event = wait_for(_raised_event, timeout=8.0)
        assert event is not None, "no intrusion event raised within 8s"
        assert event.type == "intrusion" and event.state == "open"
        assert event.camera_id == camera.id and event.rule_id == rule.id

        # 3) Snapshot evidence JPEG exists on disk.
        assert event.snapshot_path == f"snapshots/evidence/{event.id}.jpg"
        evidence = Path(settings.evidence_dir) / f"{event.id}.jpg"
        assert evidence.exists(), f"evidence file missing at {evidence}"
        assert evidence.read_bytes()[:3] == JPEG_SOI

        # 4) A real bus subscriber received event.created for this event.
        received: list[dict] = []

        async def _drain(seconds: float) -> None:
            deadline = asyncio.get_running_loop().time() + seconds
            while asyncio.get_running_loop().time() < deadline:
                message = await bus.next(sub_id, timeout=0.2)
                if message is not None:
                    received.append(message)

        drain_future = asyncio.run_coroutine_threadsafe(_drain(1.5), loop)
        drain_future.result(timeout=6.0)
        created = [m for m in received if m.get("type") == "event.created"]
        assert created, f"bus subscriber saw no event.created (types={sorted({m.get('type') for m in received})})"
        assert created[-1]["event"]["id"] == event.id

        # 5) StreamHub carries annotated + raw JPEG for the camera.
        annotated = wait_for(lambda: stream_hub.latest_annotated(camera.id), timeout=4.0)
        assert annotated and annotated[:3] == JPEG_SOI
        assert stream_hub.latest_raw(camera.id) is not None

        # 6) Engine stats report per-model usage (mock camera, server default yolo11n.pt).
        stats = engine.stats()
        assert stats["models_in_use"] == {"mock": 1}
        assert stats["model"]["name"] == "mock"  # settings.model in this test

        # 7) The registry flips to online once the capture worker streams.
        online = wait_for(lambda: registry.get(camera.id).status.state == "online", timeout=8.0)
        assert online, f"camera never went online (state={registry.get(camera.id).status.state!r})"
    finally:
        engine.stop()  # capture workers now emit offline("capture stopped")
        # Persist any stats still inside the coalescing window, then prove the
        # data survived in SQLite (issue: set_status_stats write amplification).
        fps_before_flush = registry.get(camera.id).status.fps_capture
        registry.flush_pending()

        fresh = CameraRegistry(db, settings)
        fresh.load()
        persisted = fresh.get(camera.id)
        assert persisted is not None, "camera row missing after restart"
        # The full in-memory status (state + coalesced stats) reached SQLite.
        assert persisted.status == registry.get(camera.id).status
        assert persisted.status.fps_capture == pytest.approx(fps_before_flush)
        assert persisted.status.state == "offline"  # capture stopped at shutdown
        persisted_events, _ = event_store.query(camera_id=camera.id, rule_id=rule.id)
        assert any(e.id == event.id for e in persisted_events)

        # Stop the private bus loop and close the database.
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2.0)
        loop.close()
        bus.unsubscribe(sub_id)
        db.close()


def test_stage_labels_flow_through_engine_ticks(tmp_path):
    """Regression guard: a camera configured with a
    mock ``crop:person`` stage must expose stage labels on tracks served by
    ``latest_detections`` within seconds of the first ticks. Guards against
    regressions where labels attach in isolated executor tests but never
    reach the engine's per-tick path (raw-dict stage configs, cadence
    mismatch, runtime caching)."""
    skip = _capture_skip_reason()
    if skip:
        pytest.skip(skip)
    settings = Settings(data_dir=tmp_path, model="mock", device="cpu")
    settings.ensure_dirs()
    db = Database(settings.db_path)
    registry = CameraRegistry(db, settings, 4)
    camera = registry.create(
        {
            "name": "Stage Yard",
            "source_kind": "synthetic",
            "source_url": "yard",
            "analysis": {
                "model": "mock",
                "mode": "always_on",
                "target_fps": 10,
                "stages": [
                    {
                        "name": "ppe",
                        "model": "mock",
                        "input": "crop:person",
                        "classes": ["helmet", "cigarette"],
                        "confidence": 0.4,
                        "run_every_ms": 300,
                    }
                ],
            },
        }
    )
    engine = AnalysisEngine(settings, registry, None, None, None, StreamHub(), None)
    engine.camera_added(camera)
    engine.start()
    try:
        labeled = wait_for(
            lambda: (
                lambda frame: (
                    [t for t in frame.tracks if t.labels.get("ppe")]
                    if frame is not None
                    else []
                )
            )(engine.latest_detections(camera.id)),
            timeout=10.0,
            poll=0.2,
        )
        assert labeled, "stage labels never appeared on engine tracks"
        kinds = {lb for t in labeled for lb in t.labels.get("ppe", [])}
        assert "helmet" in kinds, f"helmet label missing: {kinds}"
    finally:
        engine.stop()
        db.close()
