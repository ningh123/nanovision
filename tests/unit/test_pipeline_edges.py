"""Pipeline edge cases: stream.stats numeric sanity
under the worker pool, and resolve_mode honored for a rule that has been
DISABLED after raising (its open events still follow the rule's resolve_mode).
"""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import pytest
from test_pipeline_pool import (  # reuse the established fakes/harness
    make_camera,
    make_engine,
    wait_for,
)

from nanovision.models import Event, Point, Rule, Zone

pytest.importorskip("nanovision.cameras.source", reason="capture module not available")


def test_stream_stats_values_finite_and_non_negative_under_workers4(tmp_path):
    """Every published stream.stats payload carries finite, non-negative
    numbers (no NaN/-inf from EMA warm-up) when 4 cameras run on 4 workers."""
    engine, registry, _store, bus = make_engine(tmp_path, workers=4)
    cameras = [make_camera(f"edge-cam-{i}", scene="yard") for i in range(4)]
    for camera in cameras:
        registry.add(camera)
        engine.camera_added(camera)
    engine.start()
    try:
        assert wait_for(
            lambda: len([m for m in bus.of_type("stream.stats") if m["camera_id"] == cameras[0].id]) >= 2,
            timeout=10.0,
        ), "expected repeated stream.stats for every camera"
        time.sleep(0.3)
        messages = bus.of_type("stream.stats")
    finally:
        engine.stop()

    by_camera = {m["camera_id"] for m in messages}
    assert by_camera >= {c.id for c in cameras}
    for message in messages:
        stats = message["stats"]
        for key in ("fps_capture", "fps_inference", "fps_stream", "encode_ms_ema", "workers"):
            value = stats[key]
            assert isinstance(value, (int, float)), f"{key} must be numeric"
            assert math.isfinite(value), f"{key} must be finite, got {value}"
            assert value >= 0.0, f"{key} must be non-negative, got {value}"
        assert stats["workers"] == 4
        assert isinstance(message["ts"], float) and message["ts"] > 0


def test_auto_resolve_honored_for_disabled_rule(tmp_path):
    """A rule DISABLED after raising still governs its open events:
    resolve_mode=auto resolves on end; disabled manual rules stay open."""
    engine, _registry, _rule_store, bus = make_engine(tmp_path)
    camera = make_camera()
    auto_disabled = Rule(
        name="auto disabled",
        type="presence",
        camera_id=camera.id,
        enabled=False,  # disabled mid-episode
        resolve_mode="auto",
        zones=[Zone(name="z", kind="rectangle", points=[Point(x=0, y=0), Point(x=1, y=1)])],
    )
    manual_disabled = Rule(
        name="manual disabled",
        type="intrusion",
        camera_id=camera.id,
        enabled=False,
        resolve_mode="manual",
        zones=[Zone(name="z", kind="rectangle", points=[Point(x=0, y=0), Point(x=1, y=1)])],
    )
    ev_auto = Event(
        id="ev-dis-auto", kind="rule", type="presence", severity="medium", state="open",
        title="auto disabled", camera_id=camera.id, rule_id=auto_disabled.id,
        started_at=1.0,
    )
    ev_manual = Event(
        id="ev-dis-manual", kind="rule", type="intrusion", severity="low", state="open",
        title="manual disabled", camera_id=camera.id, rule_id=manual_disabled.id,
        started_at=2.0,
    )
    engine._event_store.create(ev_auto)
    engine._event_store.create(ev_manual)
    rt = SimpleNamespace(rules=[auto_disabled, manual_disabled])
    outcome = SimpleNamespace(
        raised=[],
        ended=[(ev_auto.id, 5.0), (ev_manual.id, 6.0)],
        contributors=[],
        escalated=[],
        runtime_blocked=[],
    )
    engine._process_outcome(camera, rt, outcome, b"")

    assert engine._event_store.get(ev_auto.id).state == "resolved"
    assert engine._event_store.get(ev_manual.id).state == "open"
    states = {
        m["event"]["id"]: m["event"]["state"]
        for m in bus.of_type("event.updated")
        if m.get("event")
    }
    assert states == {"ev-dis-auto": "resolved", "ev-dis-manual": "open"}
