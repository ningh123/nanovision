"""External camera E2E tests: NanoVision vs camfarm + onvif-go vcam.

Thin pytest drivers over :mod:`harness` covering the same interop matrix as
``scripts/ext_e2e.sh`` (unicast WS-Discovery -> probe -> ONVIF adoption for
the fleet cameras, live MJPEG + snapshot, PTZ move/stop/preset against the
independent vcam, fault injection, rules/events with the camera_offline
health event, recovery, a >=60s real-detector stability soak on the
fleet-dedicated cam-3, plus light asserts on newer endpoints). Cameras run
the server's real YOLO model (no mock detector ships with the product), so
tests that need live analysed video skip when torch or the weights are
absent. Skipped unless ``NV_EXTERNAL_E2E=1`` is set - the default suite never
boots external processes.

Run with::

    NV_EXTERNAL_E2E=1 .venv/bin/python -m pytest tests/external -q

See docs/EXTERNAL-TESTS.md for the full interop matrix and the known
limitations these tests encode.
"""

from __future__ import annotations

import os
import time

import pytest
from harness import PORTS, YOLO_MODEL, ExternalHarness, HarnessError

pytestmark = [
    pytest.mark.external,
    # Cheap guard so a bare `-m external` run (which ignores the conftest
    # skip in fixtures) also stays green without the env var.
    pytest.mark.skipif(
        not os.environ.get("NV_EXTERNAL_E2E"),
        reason="set NV_EXTERNAL_E2E=1 to boot camfarm/onvif-go/NanoVision",
    ),
]

CF_DISC = (PORTS["camfarm_disc"])
RTSP_URL = f"rtsp://127.0.0.1:{PORTS['camfarm_rtsp']}/cam-1"
RTSP_URL_2 = f"rtsp://127.0.0.1:{PORTS['camfarm_rtsp']}/cam-2"


@pytest.fixture()
def yolo_ready() -> None:
    """Skip unless the server's real detector can load (torch + weights)."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch unavailable - live analysed video needs the real detector")
    if not YOLO_MODEL.is_file():
        pytest.skip(f"yolo11n weights not found at {YOLO_MODEL} (NV_EXTERNAL_YOLO overrides)")


# ---- discovery -----------------------------------------------------------------


def test_wsd_raw_unicast_probe_finds_both_cameras(ext_harness: ExternalHarness) -> None:
    """camfarm's unicast WS-Discovery responder answers our raw probe."""
    xaddrs = ext_harness.wsd_unicast_probe()
    hits = [x for x in xaddrs if f":{PORTS['camfarm_onvif']}/onvif/cam-" in x]
    assert len(hits) >= 2, f"expected ProbeMatches for cam-1 and cam-2, got {xaddrs}"


def test_wsd_onvifgo_client_probe(ext_harness: ExternalHarness) -> None:
    """onvif-go's own discovery client also finds the fleet (second client)."""
    import subprocess

    from harness import EXT_BIN

    probe = EXT_BIN / "wsd-probe"
    if not probe.is_file():
        pytest.skip("wsd-probe not built (ext_setup.sh warn-only step)")
    out = subprocess.run(
        [str(probe), "-probe", f"127.0.0.1:{CF_DISC}", "-timeout", "3s"],
        capture_output=True, text=True, timeout=15,
    )
    hits = [line for line in out.stdout.splitlines() if "/onvif/cam-" in line]
    assert len(hits) >= 2, f"onvif-go client found {hits}"


def test_nv_discovery_unicast_finds_camfarm(ext_harness: ExternalHarness) -> None:
    """Our discovery API finds the fleet via unicast mode + explicit target.

    camfarm on loopback answers unicast probes only (multicast on loopback is
    unreliable and camfarm refuses multicast with a loopback listen host), so
    the discover call targets its responder directly. Every fleet
    item must carry ``via: "unicast"`` (no untagged leaks), and the
    discovery-reported device endpoints are stored for the adoption flow
    below. (The onvif-go vcam cannot appear here: its server ships no
    WS-Discovery responder - documented in docs/EXTERNAL-TESTS.md.)
    """
    items = ext_harness.nv_discover(
        timeout=4.0, mode="unicast", targets=[f"127.0.0.1:{PORTS['camfarm_disc']}"]
    )
    assert isinstance(items, list), "discover endpoint must return an items list"
    for item in items:
        assert "xaddrs" in item, f"malformed discovery item: {item}"
    fleet = [
        i for i in items if f":{PORTS['camfarm_onvif']}/onvif/cam-" in str(i.get("xaddrs", ""))
    ]
    assert len(fleet) >= 2, (
        f"unicast discovery should find cam-1 and cam-2 via the responder target, got {items}"
    )
    untagged = [i for i in fleet if i.get("via") != "unicast"]
    assert not untagged, f"fleet discovery items must all carry via='unicast', got {untagged}"
    # Per-device endpoints for the discovery-driven adoption flow.
    endpoints: dict[int, str] = {}
    for i in fleet:
        for x in str(i.get("xaddrs", "")).split():
            if "/onvif/cam-1/" in x:
                endpoints[1] = x
            elif "/onvif/cam-2/" in x:
                endpoints[2] = x
    assert 1 in endpoints and 2 in endpoints, f"no device endpoint per fleet camera: {items}"
    ext_harness.notes["discovery_found_camfarm"] = True
    ext_harness.notes["camfarm_endpoints"] = endpoints


# ---- probe ---------------------------------------------------------------------


def test_nv_probe_camfarm_ok(ext_harness: ExternalHarness) -> None:
    """Probe of camfarm cam-1: two strictly-checked outcomes.

    - ok:true -> full pass (device_info + profiles + stream uri, working
      endpoint echoed back); the adopt tests then use the real probe->adopt
      flow.
    - ok:false -> the error must be the SOAP envelope namespace mismatch
      (``soap-envelope`` in the message). camfarm serves the custom path
      /onvif/{camera}/device but writes SOAP 1.1 response envelopes while
      ONVIF mandates SOAP 1.2, so zeep rejects the payload: the request
      provably reached camfarm's SOAP handler (our nonstandard-path handling
      works) and the defect is camfarm's, not ours. A 404/connection error
      here would mean OUR path handling regressed -> hard failure.
    """
    result = ext_harness.nv_probe(ext_harness.camfleet_endpoint)
    ext_harness.notes["camfarm_probe"] = result
    if result.get("ok") is True:
        info = result.get("device_info") or {}
        assert info.get("manufacturer"), f"probe ok but no manufacturer: {result}"
        assert result.get("profiles"), f"probe ok but no profiles: {result}"
        assert result.get("stream_uri"), f"probe ok but no stream uri: {result}"
        assert result.get("endpoint") == ext_harness.camfleet_endpoint, (
            f"probe must echo the working endpoint: {result.get('endpoint')!r}"
        )
        return
    error = str(result.get("error") or "")
    assert "soap-envelope" in error, (
        "probe failed with an unexpected error (regression? expected the "
        f"documented SOAP 1.1-vs-1.2 envelope mismatch): {error}"
    )
    ext_harness.notes["camfarm_probe_limited"] = True


def test_nv_probe_camfarm_cam2_ok(ext_harness: ExternalHarness) -> None:
    """Probe of camfarm cam-2: ok:true with its own resolved stream URI.

    Skipped while camfarm's SOAP 1.1 defect blocks the cam-1 probe - the
    single cam-1 cell documents the quirk for the whole fleet.
    """
    if ext_harness.notes.get("camfarm_probe_limited"):
        pytest.skip("camfarm SOAP 1.1 defect (documented, cam-1 probe cell)")
    endpoint = f"http://127.0.0.1:{PORTS['camfarm_onvif']}/onvif/cam-2/device"
    result = ext_harness.nv_probe(endpoint)
    ext_harness.notes["camfarm_probe2"] = result
    assert result.get("ok") is True, f"cam-2 probe failed: {result}"
    assert result.get("stream_uri"), f"cam-2 probe has no stream uri: {result}"
    assert result.get("endpoint") == endpoint, (
        f"cam-2 probe must echo the working endpoint: {result.get('endpoint')!r}"
    )


def test_nv_probe_vcam_with_credentials(ext_harness: ExternalHarness) -> None:
    """Full probe round trip against the independent onvif-go vcam."""
    if not ext_harness.vcam_available:
        pytest.skip("onvif-go vcam binary missing")
    from harness import VCAM_PASS, VCAM_USER

    result = ext_harness.nv_probe(ext_harness.vcam_endpoint, VCAM_USER, VCAM_PASS)
    ext_harness.notes["vcam_probe"] = result
    assert result.get("ok") is True, f"vcam probe failed: {result}"
    model = (result.get("device_info") or {}).get("model", "")
    assert "Virtual" in model or model, f"unexpected vcam model: {result}"
    assert len(result.get("profiles") or []) >= 2, f"expected >=2 profiles: {result}"
    assert result.get("ptz") is True, f"vcam should advertise PTZ: {result}"
    assert result.get("stream_uri"), "no stream uri from vcam probe"
    # Wrong credentials must be rejected (WS-Security digest enforced).
    bad = ext_harness.nv_probe(ext_harness.vcam_endpoint, VCAM_USER, "wrong-password")
    assert bad.get("ok") is False, f"vcam accepted wrong credentials: {bad}"


# ---- adoption + live video -------------------------------------------------------


def _adopt_onvif(
    harness: ExternalHarness, name: str, stream_uri: str, endpoint: str,
    snapshot_uri: str = "",
) -> str:
    """Create an onvif camera (probe-resolved block when available)."""
    return harness.create_camera({
        "name": name,
        "source_kind": "onvif",
        "source_url": stream_uri,
        "analysis": {"mode": "always_on", "target_fps": 8},
        "onvif": {
            "endpoint": endpoint,
            "username": "",
            "password": "",
            "stream_uri": stream_uri,
            "snapshot_uri": snapshot_uri,
        },
    })


def test_adopt_camfarm_cam1(ext_harness: ExternalHarness, yolo_ready: None) -> None:
    """Adopt cam-1 through discovery → probe → adopt and see live MJPEG.

    Discovery -> probe -> adopt: the camera is created as an ONVIF source with
    an onvif block. Preferred: the probe resolves the stream URI. While
    camfarm's SOAP 1.1 defect blocks the probe, the discovery-reported device
    endpoint anchors the block and the fleet-known RTSP URI is embedded as
    stream_uri (the product ingests that URI directly; no auto-reprobe), so
    the fault checks keep their validated real-RTSP shape.
    """
    probe = ext_harness.notes.get("camfarm_probe")
    probe_ok = isinstance(probe, dict) and probe.get("ok") is True
    endpoints = ext_harness.notes.get("camfarm_endpoints") or {}
    disc_ep = str(endpoints.get(1) or ext_harness.camfleet_endpoint)
    if probe_ok:
        cam = _adopt_onvif(
            ext_harness, "PyExtE2E cam-1 ONVIF",
            str(probe["stream_uri"]), str(probe.get("endpoint") or ext_harness.camfleet_endpoint),
            str(probe.get("snapshot_uri") or ""),
        )
    else:
        cam = ext_harness.create_camera({
            "name": "PyExtE2E cam-1 ONVIF",
            "source_kind": "onvif",
            "source_url": RTSP_URL,
            "analysis": {"mode": "always_on", "target_fps": 8},
            "onvif": {
                "endpoint": disc_ep,
                "username": "",
                "password": "",
                "stream_uri": RTSP_URL,
                "snapshot_uri": "",
            },
        })
    ext_harness.notes["cam_main"] = cam
    ext_harness.notes["cam_main_onvif_adopted"] = True
    state = ext_harness.wait_camera_state(cam, {"online"}, 30)
    assert state == "online", f"cam-1 not online within 30s: {ext_harness.camera_state(cam)}"
    frames = ext_harness.mjpeg_frames(cam, 6)
    assert frames >= 5, f"expected >=5 MJPEG frames, got {frames}"


def test_cam1_snapshot_jpg(ext_harness: ExternalHarness, yolo_ready: None) -> None:
    """The adopted ONVIF camera's snapshot endpoint serves a JPEG.

    HTTP 200 + JPEG SOI magic + a plausible (non-trivial) size, i.e. a real
    annotated live frame rather than an error envelope.
    """
    cam = ext_harness.notes.get("cam_main")
    if not cam:
        pytest.skip("main camera not adopted in earlier test")
    code, raw = ext_harness.snapshot(str(cam))
    assert code == 200, f"snapshot.jpg returned HTTP {code}: {raw[:120]!r}"
    assert raw[:3] == b"\xff\xd8\xff", f"snapshot is not a JPEG (no SOI): {raw[:16]!r}"
    assert len(raw) > 500, f"snapshot implausibly small ({len(raw)} bytes)"


def test_adopt_camfarm_cam2_onvif(ext_harness: ExternalHarness, yolo_ready: None) -> None:
    """Adopt cam-2 with an onvif block and see live MJPEG from its stream.

    Uses the probe-resolved block when the camfarm probe works; until then
    the fleet-known RTSP URL is embedded (documented camfarm SOAP 1.1
    defect) - either way the camera object carries the onvif block.
    """
    probe = ext_harness.notes.get("camfarm_probe2")
    probe_ok = isinstance(probe, dict) and probe.get("ok") is True
    stream_uri = str(probe.get("stream_uri")) if probe_ok else RTSP_URL_2
    endpoints = ext_harness.notes.get("camfarm_endpoints") or {}
    endpoint = (
        str(probe.get("endpoint")) if probe_ok
        else str(endpoints.get(2) or f"http://127.0.0.1:{PORTS['camfarm_onvif']}/onvif/cam-2/device")
    )
    cam = _adopt_onvif(
        ext_harness, "PyExtE2E cam-2 ONVIF", stream_uri, endpoint,
        str(probe.get("snapshot_uri") or "") if probe_ok else "",
    )
    ext_harness.notes["cam_onvif"] = cam
    state = ext_harness.wait_camera_state(cam, {"online"}, 30)
    assert state == "online", f"ONVIF camera not online within 30s: {ext_harness.camera_state(cam)}"
    frames = ext_harness.mjpeg_frames(cam, 6)
    assert frames >= 5, f"expected >=5 MJPEG frames, got {frames}"


# ---- PTZ --------------------------------------------------------------------------


def test_ptz_camfarm_unsupported_envelope(ext_harness: ExternalHarness) -> None:
    """camfarm has no PTZ service: our API must answer 501 unsupported_capability."""
    cam = ext_harness.notes.get("cam_main")
    if not cam:
        pytest.skip("main camera not adopted in earlier test")
    code, body = ext_harness.ptz(str(cam), "move", {"pan_speed": 0.5, "tilt_speed": 0, "zoom_speed": 0})
    assert code == 501, f"expected 501, got {code}: {str(body)[:120]}"
    err = body.get("error", {}) if isinstance(body, dict) else {}
    assert err.get("code") == "unsupported_capability", f"wrong error code: {err}"


def test_ptz_vcam_positive(ext_harness: ExternalHarness) -> None:
    """Positive PTZ: ContinuousMove + Stop accepted by the onvif-go vcam.

    The vcam advertises a bogus RTSP uri (port hardcoded in onvif-go), so this
    camera never streams - the check covers ONVIF control, not video.
    """
    probe = ext_harness.notes.get("vcam_probe")
    if not probe:
        pytest.skip("vcam probe unavailable")
    cam = ext_harness.create_camera({
        "name": "PyExtE2E vcam",
        "source_kind": "onvif",
        "source_url": str(probe["stream_uri"]),
        "analysis": {"mode": "always_on", "target_fps": 4},
        "onvif": {
            "endpoint": ext_harness.vcam_endpoint,
            "username": "admin",
            "password": "admin",
            "stream_uri": str(probe["stream_uri"]),
            "snapshot_uri": str(probe.get("snapshot_uri") or ""),
            "ptz": True,
        },
    })
    code, body = ext_harness.ptz(cam, "move", {"pan_speed": 0.3, "tilt_speed": 0.1, "zoom_speed": 0})
    assert code == 200 and isinstance(body, dict) and body.get("ok") is True, f"ptz move: {code} {body}"
    code, body = ext_harness.ptz(cam, "stop", {})
    assert code == 200 and isinstance(body, dict) and body.get("ok") is True, f"ptz stop: {code} {body}"


def test_ptz_vcam_preset(ext_harness: ExternalHarness) -> None:
    """Positive PTZ preset recall via POST /cameras/{id}/ptz/preset.

    The vcam's first profile (the one our client drives) stores presets;
    ``preset_0_0`` is its "Home" preset. GotoPreset must round trip through
    the product route and be accepted (ok:true).
    """
    probe = ext_harness.notes.get("vcam_probe")
    if not probe:
        pytest.skip("vcam probe unavailable")
    cam = ext_harness.create_camera({
        "name": "PyExtE2E vcam preset",
        "source_kind": "onvif",
        "source_url": str(probe["stream_uri"]),
        "analysis": {"mode": "always_on", "target_fps": 4},
        "onvif": {
            "endpoint": ext_harness.vcam_endpoint,
            "username": "admin",
            "password": "admin",
            "stream_uri": str(probe["stream_uri"]),
            "snapshot_uri": str(probe.get("snapshot_uri") or ""),
            "ptz": True,
        },
    })
    code, body = ext_harness.ptz(cam, "preset", {"preset_token": "preset_0_0"})
    assert code == 200 and isinstance(body, dict) and body.get("ok") is True, \
        f"ptz preset: {code} {body}"


# ---- faults + rules + recovery ------------------------------------------------------


def test_camera_offline_rule_created(ext_harness: ExternalHarness) -> None:
    """Arm the health watchdog on the main camera before any fault is injected."""
    cam = ext_harness.notes.get("cam_main")
    if not cam:
        pytest.skip("main camera not adopted in earlier test")
    rule_id = ext_harness.create_rule({
        "name": "PyExtE2E cam-1 offline",
        "type": "camera_offline",
        "camera_id": str(cam),
        "params": {"offline_seconds": 5},
        "severity": "high",
    })
    ext_harness.notes["rule_id"] = rule_id
    assert rule_id


def test_fault_cycle_frame_drop_stream_stop_recovery(ext_harness: ExternalHarness, yolo_ready: None) -> None:
    """The payoff: deterministic faults on the fleet, status transitions, recovery.

    - frame_drop 0.1: degradation, camera stays online and MJPEG keeps flowing.
    - stream-stop (rtsp_error 503 on all requests + teardown): camfarm's
      control-plane faults only hit sessions started after injection (teardown
      arms on PLAY), so the harness bounces the camera to re-arm the client.
      The camera must go offline with a status detail within 60s while the
      server stays healthy, then come back online within 60s of clearing.
    """
    cam = ext_harness.notes.get("cam_main")
    if not cam:
        pytest.skip("main camera not adopted in earlier test")
    cam = str(cam)

    # 1) gentle degradation: stays online
    ext_harness.inject_fault("cam-1", {"kind": "frame_drop", "rate": 0.1})
    try:
        deadline = time.monotonic() + 8
        state = "?"
        while time.monotonic() < deadline:
            state, _detail = ext_harness.camera_state(cam)
            if state == "offline":
                break
            time.sleep(2)
        assert state == "online", f"camera went {state} under frame_drop 0.1 (expected online)"
        frames = ext_harness.mjpeg_frames(cam, 5)
        assert frames >= 5, f"mjpeg stalled under frame_drop: {frames} frames"
        healthy = ext_harness.system_health().get("healthy")
        assert healthy is True, f"server health flagged during frame_drop: {healthy}"
    finally:
        ext_harness.clear_faults("cam-1")
        time.sleep(2)

    # 2) stream-stop: offline <=60s, server healthy throughout
    ext_harness.inject_fault("cam-1", {"kind": "rtsp_error", "on": "all", "status": 503, "rate": 1})
    ext_harness.inject_fault("cam-1", {"kind": "teardown", "afterFrames": 30, "rate": 1, "mode": "close"})
    ext_harness.patch_camera(cam, {"enabled": False})
    time.sleep(1.5)
    ext_harness.patch_camera(cam, {"enabled": True})
    offline_state = ext_harness.wait_camera_state(cam, {"offline", "error"}, 60)
    state, detail = ext_harness.camera_state(cam)
    assert offline_state in {"offline", "error"}, f"camera never went offline within 60s (state={state})"
    ext_harness.notes["outage_detail"] = detail
    healthy = ext_harness.system_health().get("healthy")
    assert healthy is True, f"server unhealthy during outage: {healthy}"
    # give a hypothetically-fixed rule engine the whole outage window
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if ext_harness.health_events(cam):
            break
        time.sleep(2.5)
    ext_harness.notes["health_event_during_outage"] = bool(ext_harness.health_events(cam))

    # 3) recovery: clear -> online <=60s, video flows again
    ext_harness.clear_faults("cam-1")
    assert ext_harness.wait_camera_state(cam, {"online"}, 60) == "online", \
        f"camera did not recover within 60s: {ext_harness.camera_state(cam)}"
    frames = ext_harness.mjpeg_frames(cam, 6)
    assert frames >= 5, f"mjpeg did not resume after recovery: {frames} frames"


def test_camera_offline_rule_health_event(ext_harness: ExternalHarness) -> None:
    """A camera_offline rule must fire a health event during the outage window.

    The pipeline runs a no-frame health tick (~1s cadence) exactly so health
    families evaluate while a camera has no fresh frames; the fault-cycle test
    gave the engine the whole outage window, and events persist in the store,
    so this asserts the outcome directly.
    """
    cam = ext_harness.notes.get("cam_main")
    if not cam:
        pytest.skip("main camera not adopted in earlier test")
    events = ext_harness.health_events(str(cam))
    assert events, (
        "no camera_offline health event after the outage window - the pipeline "
        "no-frame health tick (inference/pipeline.py _run_health_tick) should "
        "drive health rules while the camera is down"
    )
    offline = [e for e in events if e.get("type") == "camera_offline"]
    assert offline, f"health events exist but none is camera_offline: {events[:3]}"
    assert offline[0].get("camera_id") == str(cam)


def test_events_flow_after_recovery(ext_harness: ExternalHarness) -> None:
    """Events subsystem keeps working on the real-RTSP deployment after recovery."""
    rule_id = ext_harness.notes.get("rule_id")
    # Demo content raises events within the first seconds of boot, so by the
    # time the fault cycle has finished there must be some; poll briefly to
    # stay robust against event-store write windows, and capture the last
    # response so a failure is diagnosable.
    events: list[dict] = []
    last: object = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        code, body = ext_harness.http("GET", ext_harness.nv_url("/api/v1/events?limit=100"))
        last = body if code != 200 else None
        items = body.get("items") if isinstance(body, dict) else None
        if code == 200 and isinstance(items, list) and items:
            events = items
            break
        time.sleep(2)
    assert events, f"no events visible within 30s after recovery (last response: {str(last)[:200]})"
    if rule_id:
        code, body = ext_harness.http("GET", ext_harness.nv_url(f"/api/v1/rules/{rule_id}"))
        assert code == 200 and isinstance(body, dict) and body.get("id") == rule_id, \
            f"rule vanished after recovery: {code} {str(body)[:120]}"


def test_light_new_endpoints(ext_harness: ExternalHarness) -> None:
    """Light asserts on newer endpoints (full coverage lives in the unit suite).

    - GET /packs: 200 with >= 4 builtin capability packs.
    - GET /reid/status: 200 JSON status object.
    - POST /events/batch: empty batch rejected with the validation envelope.
    """
    code, body = ext_harness.http("GET", ext_harness.nv_url("/api/v1/packs"))
    assert code == 200 and isinstance(body, dict), f"packs: HTTP {code} {str(body)[:120]}"
    items = body.get("items")
    assert isinstance(items, list) and len(items) >= 4, (
        f"expected >= 4 builtin packs, got {len(items or [])}: {str(body)[:200]}"
    )
    code, body = ext_harness.http("GET", ext_harness.nv_url("/api/v1/reid/status"))
    assert code == 200 and isinstance(body, dict) and "enabled" in body, (
        f"reid/status: HTTP {code} {str(body)[:120]}"
    )
    code, body = ext_harness.http("POST", ext_harness.nv_url("/api/v1/events/batch"), {})
    assert code == 400 and isinstance(body, dict), (
        f"events/batch empty body must 400: HTTP {code} {str(body)[:120]}"
    )
    err = body.get("error") if isinstance(body, dict) else {}
    assert isinstance(err, dict) and err.get("code") == "validation_failed", f"wrong envelope: {body}"


def test_stability_real_detector_60s(ext_harness: ExternalHarness) -> None:
    """Stability soak: cam-3 with the REAL detector for >= 60 s.

    Adopts the fleet-dedicated cam-3 (no fault injections touch it) with
    yolo11n weights and keeps it running through a >= 60 s sampled window,
    asserting capture fps > 0, the camera staying online and server health.
    Time-boxed and skipped gracefully when the weights are absent or torch is
    unavailable, so machines without them still get the rest of the matrix.
    The resolved inference device (auto -> MPS on Apple Silicon) is recorded
    as evidence, not asserted (a CPU fallback is still a valid soak).
    """
    model = YOLO_MODEL
    if not model.is_file():
        pytest.skip(f"yolo11n weights not found at {model} (NV_EXTERNAL_YOLO overrides)")
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch unavailable - real-detector soak cannot run")

    cam = ext_harness.create_camera({
        "name": "PyExtE2E cam-3 yolo stability",
        "source_kind": "rtsp",
        "source_url": f"rtsp://127.0.0.1:{PORTS['camfarm_rtsp']}/cam-3",
        "analysis": {"mode": "always_on", "model": str(model), "target_fps": 8},
    })
    state = ext_harness.wait_camera_state(cam, {"online"}, 40)
    assert state == "online", f"yolo camera not online within 40s: {ext_harness.camera_state(cam)}"

    max_fps = 0.0
    final_state = "?"
    device = "?"  # evidence, resolved after the soak (see below)
    samples = 11  # 11 samples, 6s apart -> soak window >= 60 s
    for i in range(samples):
        body = ext_harness.camera(cam)
        status = body.get("status") or {}
        final_state = str(status.get("state", "?"))
        try:
            max_fps = max(max_fps, float(status.get("fps_capture") or 0.0))
        except (TypeError, ValueError):
            pass
        if i < samples - 1:
            time.sleep(6)
    assert max_fps > 0, (
        f"capture fps never went above 0 during the >=60s yolo soak on device={device} "
        f"(final state={final_state}) - see {ext_harness.logs.get('nanovision')}"
    )
    assert final_state == "online", f"yolo camera ended the soak as {final_state}"
    assert ext_harness.system_health().get("healthy") is True, "server unhealthy after yolo soak"
    # Device evidence is read AFTER the soak: the first real inference warms
    # up the compute backend (MPS compile) and can stall the API briefly, so
    # retry until the settings readout answers. Evidence only - never asserted.
    device = "?"
    for _ in range(3):
        code, settings = ext_harness.http("GET", ext_harness.nv_url("/api/v1/system/settings"))
        if code == 200 and isinstance(settings, dict):
            device = str(((settings.get("analysis") or {}).get("device") or {}).get("resolved") or "?")
            if device != "?":
                break
        time.sleep(2)
    ext_harness.notes["stability_device"] = device
    ext_harness.notes["stability_max_fps"] = max_fps


def test_final_health_all_processes(ext_harness: ExternalHarness) -> None:
    """All three processes healthy at the end - no crash anywhere."""
    assert ext_harness.system_health().get("healthy") is True, "NanoVision unhealthy at end"
    code, body = ext_harness.http("GET", ext_harness.camfarm_url("/api/v1/fleet"))
    assert code == 200 and isinstance(body, dict), f"camfarm dashboard broken: {code}"
    code, _ = ext_harness.http("GET", ext_harness.nv_url("/api/v1/system/ping"))
    assert code == 200, f"NanoVision ping broken: {code}"


# ---- tiny helpers ----------------------------------------------------------------


# HarnessError should never escape a test as an opaque crash - report it as a
# clean failure (with the pointer to the harness logs the message carries).
@pytest.fixture(autouse=True)
def _nice_harness_errors() -> None:
    try:
        yield
    except HarnessError as exc:  # pragma: no cover - failure path only
        pytest.fail(str(exc))
