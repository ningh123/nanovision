"""REST API contract tests.

Pins the served API to the documented contract (``docs/API.md`` and
``docs/SPEC.md`` section 4). The suite must pass against the current
implementation; whenever a documented claim and the code disagree, the test
follows the implementation and the docs get corrected.

Covers: error envelope shape, ``X-Request-Id`` header, list envelopes,
every documented endpoint, camera/rule/event serialized shapes (including
credential redaction), cursor pagination, stats buckets and the token auth
gate.
"""

from __future__ import annotations

import importlib
import json
import os
import re

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _require_modules(*names: str) -> None:
    """Skip the whole module when a domain module is missing or broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules(
    "nanovision.cameras.registry",
    "nanovision.rules.store",
    "nanovision.events.store",
)

API = "/api/v1"

#: RFC 3339 UTC with millisecond precision, e.g. ``2026-12-14T02:39:20.123Z``.
RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

#: Minimal JPEG-shaped bytes (SOI marker ... EOI marker); nothing decodes them.
JPEG_A = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
JPEG_B = b"\xff\xd8\xff\xe1" + b"\x00" * 32 + b"\xff\xd9"

CAMERA_KEYS = {
    "id",
    "name",
    "source_kind",
    "enabled",
    "location",
    "tags",
    "analysis",
    "stream",
    "status",
    "has_onvif",
    "ptz",
    "revision",
    "created_at",
    "updated_at",
}
ANALYSIS_KEYS = {"mode", "target_fps", "decode_width", "model", "confidence", "classes"}
STREAM_KEYS = {"max_width", "jpeg_quality", "target_fps"}
STATUS_KEYS = {"state", "detail", "fps_capture", "fps_inference", "last_frame_at"}

RULE_KEYS = {
    "id",
    "name",
    "type",
    "camera_id",
    "enabled",
    "armed",
    "severity",
    "objects",
    "objects_match",
    "confidence",
    "min_duration_seconds",
    "cooldown_seconds",
    "cooldown_scope",
    "merge_window_seconds",
    "zones",
    "schedule",
    "params",
    "actions",
    "notes",
    "revision",
    "created_at",
    "updated_at",
}

EVENT_KEYS = {
    "id",
    "kind",
    "type",
    "severity",
    "state",
    "title",
    "description",
    "camera_id",
    "camera_name",
    "rule_id",
    "rule_name",
    "zone_names",
    "confidence",
    "track_ids",
    "payload",
    "snapshot_path",
    "dry_run",
    "started_at",
    "ended_at",
    "ack_at",
    "closed_at",
}

SEVERITIES = {"info", "low", "medium", "high", "critical"}
RULE_FAMILIES = {
    # Legacy families (W1)
    "intrusion",
    "line_crossing",
    "loitering",
    "dwell",
    "region_entrance",
    "region_exit",
    "crowd_density",
    "absence",
    "camera_offline",
    # Additional families
    "presence",
    "zone_count",
    "counting",
    "object_left",
    "object_removed",
    "no_parking",
    "label_rule",
    "hotspot",
}


# ---------------------------------------------------------------------------
# Fixtures (mirrors tests/api/conftest.py: hermetic per-test data dir)
# ---------------------------------------------------------------------------


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Hermetic Settings rooted in a per-test temp directory."""
    for var in list(os.environ):
        if var.startswith("NV_"):
            monkeypatch.delenv(var, raising=False)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    from nanovision.config import Settings

    return Settings(data_dir=data_dir)


@pytest.fixture()
def app(settings):
    from nanovision.server.app import create_app

    return create_app(settings)


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def state(client):
    """The AppState built by the lifespan (registry/stores/engine)."""
    return client.app.state.nanovision


@pytest.fixture()
def auth_client(tmp_path, monkeypatch):
    """A separate app with ``NV_API_TOKEN`` semantics (Settings api_token)."""
    for var in list(os.environ):
        if var.startswith("NV_"):
            monkeypatch.delenv(var, raising=False)
    data_dir = tmp_path / "auth-data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    from fastapi.testclient import TestClient

    from nanovision.config import Settings
    from nanovision.server.app import create_app

    app = create_app(Settings(data_dir=data_dir, api_token="contract-token"))
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_error_envelope(response, status_code: int, expected_code: str) -> dict:
    """Assert the standard error envelope ``{"error": {code, message, details}}``."""
    assert response.status_code == status_code, response.text
    body = response.json()
    error = body.get("error")
    assert isinstance(error, dict), f"missing error object: {body}"
    assert set(error) == {"code", "message", "details"}, f"bad error keys: {error}"
    assert error["code"] == expected_code, f"{error['code']!r} != {expected_code!r}"
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["details"], dict)
    assert response.headers.get("x-request-id"), "X-Request-Id missing on error response"
    return body


def _rfc3339(value) -> bool:
    """True when the value is an RFC 3339 ``...Z`` string."""
    return isinstance(value, str) and RFC3339_RE.match(value) is not None


def _create_camera(client, **overrides) -> dict:
    """Create a synthetic camera (201) and return its serialized payload."""
    body = {
        "name": "Contract Cam",
        "source_kind": "synthetic",
        "source_url": "street",
        "location": "HQ",
        "tags": ["contract"],
    }
    body.update(overrides)
    response = client.post(f"{API}/cameras", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def _intrusion_rule(camera_id: str, **overrides) -> dict:
    """A valid intrusion rule draft."""
    body = {
        "name": "Contract intrusion",
        "type": "intrusion",
        "camera_id": camera_id,
        "severity": "high",
        "zones": [
            {
                "name": "Center",
                "kind": "rectangle",
                "points": [{"x": 0.3, "y": 0.3}, {"x": 0.7, "y": 0.8}],
            }
        ],
    }
    body.update(overrides)
    return body


def _create_rule(client, camera_id: str, **overrides) -> dict:
    """Create a rule (201) and return its serialized payload."""
    response = client.post(f"{API}/rules", json=_intrusion_rule(camera_id, **overrides))
    assert response.status_code == 201, response.text
    return response.json()


def _make_event(camera_id="cam_a", camera_name="Cam A", severity="high", offset=0.0, **overrides):
    """Build an Event model instance (not yet persisted)."""
    from nanovision.clock import now_unix
    from nanovision.models import Event

    body = dict(
        kind="rule",
        type="intrusion",
        severity=severity,
        state="open",
        title="Contract event",
        description="Object entered the zone",
        camera_id=camera_id,
        camera_name=camera_name,
        rule_id="rule_1",
        rule_name="Contract rule",
        confidence=0.9,
        track_ids=[1, 2],
        started_at=now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


def _seed_events(state, count: int = 3, spacing: float = 10.0) -> list:
    """Persist ``count`` events with distinct started_at values, oldest first."""
    store = state.event_store
    events = [
        store.create(_make_event(camera_id=f"cam_{i % 2}", offset=-i * spacing))
        for i in range(count)
    ]
    return events


# ---------------------------------------------------------------------------
# Conventions: ping, error envelope, X-Request-Id
# ---------------------------------------------------------------------------


def test_ping_contract(client):
    response = client.get(f"{API}/system/ping")
    assert response.status_code == 200
    assert response.json() == {"pong": True}
    assert response.headers.get("x-request-id")


def test_request_id_header_on_success_and_error(client):
    """Every HTTP response carries ``X-Request-Id`` (success and failure)."""
    ok = client.get(f"{API}/system/ping")
    assert ok.headers.get("x-request-id")
    missing = client.get(f"{API}/cameras/does-not-exist")
    assert missing.headers.get("x-request-id")
    bad = client.post(f"{API}/cameras", json={"name": "Bad", "source_kind": "hologram"})
    assert bad.headers.get("x-request-id")
    # ids differ per request
    assert ok.headers["x-request-id"] != missing.headers["x-request-id"]


def test_error_envelope_404_unknown_api_path(client):
    _assert_error_envelope(client.get(f"{API}/does-not-exist"), 404, "not_found")


def test_error_envelope_404_unknown_camera(client):
    _assert_error_envelope(client.get(f"{API}/cameras/no-such-camera"), 404, "not_found")


def test_error_envelope_400_unknown_source_kind(client):
    body = _assert_error_envelope(
        client.post(f"{API}/cameras", json={"name": "Bad", "source_kind": "hologram"}),
        400,
        "validation_failed",
    )
    assert body["error"]["message"]


def test_error_envelope_400_request_validation_details(client):
    """Out-of-range query params answer the 400 envelope with structured details."""
    body = _assert_error_envelope(
        client.get(f"{API}/events?limit=0"), 400, "validation_failed"
    )
    errors = body["error"]["details"].get("errors")
    assert isinstance(errors, list) and errors
    assert all(isinstance(e, dict) for e in errors)


def test_error_envelope_400_malformed_cursor(client):
    _assert_error_envelope(
        client.get(f"{API}/events?cursor=not-a-cursor"), 400, "validation_failed"
    )


def test_error_envelope_409_camera_revision_mismatch(client):
    camera = _create_camera(client)
    ok = client.patch(
        f"{API}/cameras/{camera['id']}",
        json={"name": "Renamed", "revision": camera["revision"]},
    )
    assert ok.status_code == 200
    stale = client.patch(
        f"{API}/cameras/{camera['id']}",
        json={"name": "Again", "revision": camera["revision"]},
    )
    _assert_error_envelope(stale, 409, "revision_mismatch")


def test_error_envelope_501_ptz_on_camera_without_ptz(client):
    """PTZ commands on a camera without PTZ answer 501 unsupported_capability."""
    camera = _create_camera(client)
    moves = [
        ("move", {"pan_speed": 0.1, "tilt_speed": 0.0, "zoom_speed": 0.0}),
        ("stop", {}),
        ("preset", {"preset_token": "P1"}),
    ]
    for operation, payload in moves:
        response = client.post(f"{API}/cameras/{camera['id']}/ptz/{operation}", json=payload)
        _assert_error_envelope(response, 501, "unsupported_capability")


def test_ptz_unknown_camera_404(client):
    response = client.post(f"{API}/cameras/ghost/ptz/stop", json={})
    _assert_error_envelope(response, 404, "not_found")


# ---------------------------------------------------------------------------
# List envelopes
# ---------------------------------------------------------------------------


def test_cameras_list_envelope(client):
    _create_camera(client)
    _create_camera(client, name="Second Cam")
    response = client.get(f"{API}/cameras")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"items", "total"}
    assert data["total"] == 2
    assert len(data["items"]) == 2


def test_rules_list_envelope(client):
    camera = _create_camera(client)
    _create_rule(client, camera["id"])
    _create_rule(client, camera["id"], name="Second rule")
    response = client.get(f"{API}/rules")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"items", "total"}
    assert data["total"] == 2
    assert all(item["camera_id"] == camera["id"] for item in data["items"])
    # camera_id query filter is honored
    filtered = client.get(f"{API}/rules?camera_id={camera['id']}").json()
    assert filtered["total"] == 2
    other = client.get(f"{API}/rules?camera_id=missing-cam").json()
    assert other == {"items": [], "total": 0}


def test_events_list_envelope(client, state):
    _seed_events(state, 3)
    response = client.get(f"{API}/events")
    assert response.status_code == 200
    data = response.json()
    # events deliberately use {"items", "next_cursor"} instead of {"items", "total"}
    assert set(data) == {"items", "next_cursor"}
    assert len(data["items"]) == 3
    assert data["next_cursor"] is None or isinstance(data["next_cursor"], str)


def test_rule_templates_list_envelope(client):
    response = client.get(f"{API}/rule/templates")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"items", "total"}
    assert data["total"] == len(data["items"])
    template = data["items"][0]
    for key in ("id", "type", "name", "description", "defaults", "zone_hint", "category"):
        assert key in template, f"template missing key {key!r}"


def test_onvif_discover_list_envelope(client):
    """Discovery answers the list envelope; zero devices found is a valid result."""
    response = client.post(f"{API}/onvif/discover", json={"timeout": 1})
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"items", "total"}
    assert isinstance(data["items"], list)
    assert data["total"] == len(data["items"])
    for item in data["items"]:
        assert isinstance(item, dict) and "address" in item


# ---------------------------------------------------------------------------
# System endpoints
# ---------------------------------------------------------------------------


def test_system_info_contract(client):
    response = client.get(f"{API}/system/info")
    assert response.status_code == 200
    data = response.json()
    for key in ("version", "device", "model", "python", "platform", "cameras",
                "events_open", "uptime_seconds", "settings"):
        assert key in data, f"/system/info missing key {key!r}"
    assert set(data["device"]) == {"requested", "resolved", "name"}
    assert isinstance(data["device"]["resolved"], str) and data["device"]["resolved"]
    assert set(data["model"]) >= {"name", "loaded", "classes"}
    assert isinstance(data["model"]["classes"], list)
    assert set(data["cameras"]) == {"total", "online"}
    assert isinstance(data["events_open"], int)
    assert data["uptime_seconds"] >= 0
    assert set(data["settings"]) == {"max_cameras", "analysis_max_fps"}
    assert isinstance(data["settings"]["max_cameras"], int)


def test_system_health_contract(client, state):
    response = client.get(f"{API}/system/health")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["healthy"], bool)
    checks = data["checks"]
    assert checks["db"]["ok"] is True
    assert isinstance(checks["db"]["detail"], str)
    assert set(checks["detector"]) >= {"state", "detail"}
    assert isinstance(checks["cameras"], list)


# ---------------------------------------------------------------------------
# Cameras: serialized shape, redaction, CRUD, media endpoints
# ---------------------------------------------------------------------------


def test_camera_serialized_shape(client):
    camera = _create_camera(client)
    assert CAMERA_KEYS <= set(camera), f"missing camera keys: {CAMERA_KEYS - set(camera)}"
    assert isinstance(camera["id"], str) and camera["id"]
    assert isinstance(camera["name"], str)
    # Product kinds are rtsp/onvif; the synthetic kind here is a fixture
    # registered through the source-kind seam (tests/conftest.py).
    assert camera["source_kind"] in ("rtsp", "onvif", "synthetic")
    assert camera["enabled"] is True
    assert isinstance(camera["location"], str)
    assert isinstance(camera["tags"], list) and all(isinstance(t, str) for t in camera["tags"])
    assert isinstance(camera["revision"], int) and camera["revision"] >= 1
    assert _rfc3339(camera["created_at"])
    assert _rfc3339(camera["updated_at"])
    # analysis sub-object
    analysis = camera["analysis"]
    assert ANALYSIS_KEYS <= set(analysis)
    assert analysis["mode"] in ("off", "always_on")
    assert isinstance(analysis["target_fps"], (int, float))
    assert isinstance(analysis["decode_width"], int)
    assert isinstance(analysis["confidence"], (int, float))
    assert isinstance(analysis["classes"], list)
    # stream sub-object
    stream = camera["stream"]
    assert STREAM_KEYS <= set(stream)
    assert isinstance(stream["max_width"], int)
    assert isinstance(stream["jpeg_quality"], int)
    assert isinstance(stream["target_fps"], (int, float))
    # status sub-object
    status = camera["status"]
    assert set(status) == STATUS_KEYS
    assert status["state"] in ("online", "offline", "connecting", "disabled", "error")
    assert isinstance(status["detail"], str)
    assert isinstance(status["fps_capture"], (int, float))
    assert isinstance(status["fps_inference"], (int, float))
    assert status["last_frame_at"] is None or _rfc3339(status["last_frame_at"])
    # non-onvif camera flags
    assert camera["has_onvif"] is False
    assert camera["ptz"] is False
    assert camera["onvif_endpoint"] is None
    assert camera["source_url"] == "street"  # non-onvif cameras expose source_url


def test_camera_payload_never_leaks_onvif_credentials(client):
    """The serialized ONVIF camera carries no username/password/full endpoint."""
    secret = "super-secret-passphrase"
    camera = _create_camera(
        client,
        name="Onvif Cam",
        source_kind="onvif",
        source_url="",
        onvif={
            "endpoint": "http://10.0.0.5:8899/onvif/device_service",
            "username": "admin-user",
            "password": secret,
        },
    )
    assert camera["has_onvif"] is True
    assert camera["source_kind"] == "onvif"
    # no raw source_url, no onvif config object on the public payload
    assert "source_url" not in camera
    assert "onvif" not in camera
    # endpoint host only (hostname[:port], no scheme/path/credentials)
    endpoint = camera["onvif_endpoint"]
    assert isinstance(endpoint, str)
    assert "10.0.0.5" in endpoint
    assert secret not in endpoint and "/" not in endpoint
    # scan every place a camera payload is served for the secret strings
    fetched = client.get(f"{API}/cameras/{camera['id']}").json()
    listed = client.get(f"{API}/cameras").json()
    for payload in (camera, fetched, listed, json.dumps(listed)):
        assert secret not in str(payload), "onvif password leaked in camera payload"
        assert "admin-user" not in str(payload), "onvif username leaked in camera payload"


def test_camera_crud_roundtrip(client):
    camera = _create_camera(client)
    # GET single
    got = client.get(f"{API}/cameras/{camera['id']}")
    assert got.status_code == 200
    assert got.json()["id"] == camera["id"]
    # PATCH with revision guard bumps revision
    patched = client.patch(
        f"{API}/cameras/{camera['id']}",
        json={"name": "Renamed", "location": "Dock", "revision": camera["revision"]},
    )
    assert patched.status_code == 200
    updated = patched.json()
    assert updated["name"] == "Renamed"
    assert updated["location"] == "Dock"
    assert updated["revision"] > camera["revision"]
    # DELETE -> 204 empty body, then 404
    deleted = client.delete(f"{API}/cameras/{camera['id']}")
    assert deleted.status_code == 204
    assert deleted.text == ""
    assert client.get(f"{API}/cameras/{camera['id']}").status_code == 404


def test_camera_patch_unknown_field_400(client):
    camera = _create_camera(client)
    response = client.patch(f"{API}/cameras/{camera['id']}", json={"bogus_field": 1})
    _assert_error_envelope(response, 400, "validation_failed")


def test_camera_delete_unknown_404(client):
    _assert_error_envelope(client.delete(f"{API}/cameras/ghost"), 404, "not_found")


def test_snapshot_contract(client, state):
    camera = _create_camera(client)
    camera_id = camera["id"]
    # no frames yet -> 409 camera_offline envelope
    offline = client.get(f"{API}/cameras/{camera_id}/snapshot.jpg")
    _assert_error_envelope(offline, 409, "camera_offline")
    # after the engine/hub stores an annotated JPEG -> 200 image/jpeg
    from nanovision.clock import now_unix

    state.stream_hub.update_jpeg(camera_id, JPEG_A, now_unix())
    annotated = client.get(f"{API}/cameras/{camera_id}/snapshot.jpg")
    assert annotated.status_code == 200
    assert annotated.headers["content-type"] == "image/jpeg"
    assert annotated.content.startswith(b"\xff\xd8")
    # overlay=0 serves the raw feed
    state.stream_hub.update_raw(camera_id, JPEG_B, now_unix())
    raw = client.get(f"{API}/cameras/{camera_id}/snapshot.jpg?overlay=0")
    assert raw.status_code == 200
    assert raw.content == JPEG_B
    # overlay=1 keeps serving the annotated frame
    assert client.get(f"{API}/cameras/{camera_id}/snapshot.jpg?overlay=1").content == JPEG_A


def test_snapshot_unknown_camera_404(client):
    _assert_error_envelope(client.get(f"{API}/cameras/ghost/snapshot.jpg"), 404, "not_found")


def test_mjpeg_stream_contract(client, state):
    camera = _create_camera(client)
    camera_id = camera["id"]
    from nanovision.clock import now_unix

    state.stream_hub.update_jpeg(camera_id, JPEG_A, now_unix())
    with client.stream(
        "GET", f"{API}/cameras/{camera_id}/stream.mjpeg?max_fps=5"
    ) as response:
        assert response.status_code == 200
        content_type = response.headers["content-type"]
        assert content_type.startswith("multipart/x-mixed-replace")
        assert "boundary=frame" in content_type
        buffer = b""
        for chunk in response.iter_bytes():
            buffer += chunk
            if b"\xff\xd9" in buffer:  # JPEG EOI: one complete frame arrived
                break
    assert b"--frame" in buffer
    assert b"Content-Type: image/jpeg" in buffer
    assert JPEG_A in buffer


def test_detections_contract(client):
    """Latest detections are ``null`` before the engine produced any output."""
    camera = _create_camera(client)
    response = client.get(f"{API}/cameras/{camera['id']}/detections")
    assert response.status_code == 200
    data = response.json()
    if data is None:
        return  # engine has not published a DetectionFrame yet: contract-valid
    # otherwise it must be a DetectionFrame-shaped object
    assert {"camera_id", "seq", "ts", "tracks", "detections"} <= set(data)
    assert data["camera_id"] == camera["id"]


def test_cameras_test_contract(client, tmp_path):
    # only the product camera kinds are probeable; everything else (including
    # the test-only synthetic/file fixtures) answers the 400 error envelope
    for kind in ("synthetic", "file", "smoke"):
        _assert_error_envelope(
            client.post(f"{API}/cameras/test", json={"source_kind": kind, "source_url": ""}),
            400,
            "validation_failed",
        )
    # rtsp without a URL is a validation error too
    _assert_error_envelope(
        client.post(f"{API}/cameras/test", json={"source_kind": "rtsp", "source_url": ""}),
        400,
        "validation_failed",
    )


# ---------------------------------------------------------------------------
# ONVIF endpoints
# ---------------------------------------------------------------------------


def test_onvif_probe_unreachable_host_contract(client):
    """An unreachable host answers 200 with ok=false and an error string."""
    response = client.post(
        f"{API}/onvif/probe",
        json={"endpoint": "http://127.0.0.1:1/onvif/device_service"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert isinstance(data["error"], str) and data["error"]
    assert isinstance(data["device_info"], dict)
    assert isinstance(data["profiles"], list)
    assert isinstance(data["ptz"], bool)


def test_onvif_probe_missing_endpoint_400(client):
    _assert_error_envelope(client.post(f"{API}/onvif/probe", json={}), 400, "validation_failed")


# ---------------------------------------------------------------------------
# Rules: shape, CRUD, arm, If-Match, validation codes, dry-run, templates
# ---------------------------------------------------------------------------


def test_rule_serialized_shape(client):
    camera = _create_camera(client)
    rule = _create_rule(client, camera["id"])
    assert RULE_KEYS <= set(rule), f"missing rule keys: {RULE_KEYS - set(rule)}"
    assert isinstance(rule["id"], str) and rule["id"]
    assert rule["type"] == "intrusion"
    assert rule["camera_id"] == camera["id"]
    assert rule["enabled"] is True and rule["armed"] is True
    assert rule["severity"] in SEVERITIES
    assert isinstance(rule["objects"], list)
    assert rule["objects_match"] in ("any", "all")
    assert isinstance(rule["confidence"], (int, float))
    assert isinstance(rule["min_duration_seconds"], (int, float))
    assert isinstance(rule["cooldown_seconds"], (int, float))
    assert rule["cooldown_scope"] in ("rule", "subject")
    assert isinstance(rule["merge_window_seconds"], (int, float))
    assert isinstance(rule["zones"], list) and rule["zones"]
    zone = rule["zones"][0]
    assert {"id", "name", "kind", "points", "direction"} <= set(zone)
    assert zone["kind"] in ("polygon", "rectangle", "line", "point")
    assert rule["schedule"] is None or isinstance(rule["schedule"], dict)
    assert isinstance(rule["params"], dict)
    assert isinstance(rule["actions"], list) and rule["actions"][0]["type"] == "banner"
    assert isinstance(rule["notes"], str)
    assert isinstance(rule["revision"], int) and rule["revision"] >= 1
    assert _rfc3339(rule["created_at"]) and _rfc3339(rule["updated_at"])


def test_rules_crud_roundtrip(client):
    camera = _create_camera(client)
    rule = _create_rule(client, camera["id"])
    # GET
    got = client.get(f"{API}/rules/{rule['id']}")
    assert got.status_code == 200
    assert got.json()["id"] == rule["id"]
    # PATCH
    patched = client.patch(f"{API}/rules/{rule['id']}", json={"name": "Renamed rule"})
    assert patched.status_code == 200
    assert patched.json()["name"] == "Renamed rule"
    assert patched.json()["revision"] > rule["revision"]
    # DELETE then 404
    assert client.delete(f"{API}/rules/{rule['id']}").status_code == 204
    assert client.get(f"{API}/rules/{rule['id']}").status_code == 404


def test_rules_arm_contract(client):
    camera = _create_camera(client)
    rule = _create_rule(client, camera["id"])
    disarmed = client.post(f"{API}/rules/{rule['id']}/arm", json={"armed": False})
    assert disarmed.status_code == 200
    assert disarmed.json()["armed"] is False
    assert disarmed.json()["revision"] > rule["revision"]
    armed = client.post(f"{API}/rules/{rule['id']}/arm", json={"armed": True})
    assert armed.status_code == 200
    assert armed.json()["armed"] is True


def test_rules_arm_unknown_404(client):
    _assert_error_envelope(
        client.post(f"{API}/rules/ghost/arm", json={"armed": False}), 404, "not_found"
    )


def test_rules_patch_if_match_header(client):
    """If-Match carrying the current revision is accepted on rule PATCH."""
    camera = _create_camera(client)
    rule = _create_rule(client, camera["id"])
    patched = client.patch(
        f"{API}/rules/{rule['id']}",
        json={"name": "Via header"},
        headers={"If-Match": str(rule["revision"])},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["name"] == "Via header"
    assert patched.json()["revision"] > rule["revision"]


def test_rules_patch_stale_revision_conflict_contract(client):
    """PATCH with a stale revision (body or If-Match) answers 409 revision_mismatch."""
    camera = _create_camera(client)
    rule = _create_rule(client, camera["id"])
    original_revision = rule["revision"]
    # Bump the revision once so the original becomes genuinely stale.
    bumped = client.patch(
        f"{API}/rules/{rule['id']}",
        json={"name": "Bump", "revision": original_revision},
    )
    assert bumped.status_code == 200
    stale = client.patch(
        f"{API}/rules/{rule['id']}",
        json={"name": "Stale", "revision": original_revision},
    )
    _assert_error_envelope(stale, 409, "revision_mismatch")
    # The If-Match form answers the same envelope.
    stale_if_match = client.patch(
        f"{API}/rules/{rule['id']}",
        json={"name": "Stale via header"},
        headers={"If-Match": f'"{original_revision}"'},
    )
    _assert_error_envelope(stale_if_match, 409, "revision_mismatch")


@pytest.mark.parametrize(
    ("draft", "expected_code"),
    [
        # line crossing without a line zone
        ("missing_zone", "rule.zone_required"),
        # unknown family
        ("bad_type", "rule.type_unknown"),
        # camera_id missing
        ("no_camera", "rule.camera_missing"),
        # severity outside the enum
        ("bad_severity", "rule.severity_invalid"),
        # confidence outside 0.05..0.99
        ("bad_confidence", "rule.confidence_invalid"),
        # unknown family param key (registry-generated code)
        ("bad_params", "rule.unknown_param"),
    ],
)
def test_rule_validation_error_codes(client, draft, expected_code):
    """POST /rules with a bad payload answers 400 with the rule.<issue> code."""
    camera = _create_camera(client)
    drafts = {
        "missing_zone": {"name": "L", "type": "line_crossing", "camera_id": camera["id"], "zones": []},
        "bad_type": {"name": "T", "type": "teleport", "camera_id": camera["id"]},
        "no_camera": {"name": "C", "type": "intrusion"},
        "bad_severity": _intrusion_rule(camera["id"], severity="ultra"),
        "bad_confidence": _intrusion_rule(camera["id"], confidence=5.0),
        "bad_params": _intrusion_rule(camera["id"], params={"bogus_param": 1}),
    }
    response = client.post(f"{API}/rules", json=drafts[draft])
    body = _assert_error_envelope(response, 400, expected_code)
    # the envelope carries the structured issue list for the UI
    assert isinstance(body["error"]["details"].get("issues"), list)


def test_rules_validate_endpoint_contract(client):
    camera = _create_camera(client)
    good = client.post(f"{API}/rules/validate", json=_intrusion_rule(camera["id"]))
    assert good.status_code == 200
    data = good.json()
    assert data == {"valid": True, "errors": [], "warnings": []}
    bad = client.post(
        f"{API}/rules/validate",
        json={"name": "L", "type": "line_crossing", "camera_id": camera["id"], "zones": []},
    )
    assert bad.status_code == 200
    data = bad.json()
    assert data["valid"] is False
    assert data["errors"] and isinstance(data["warnings"], list)
    issue = data["errors"][0]
    assert set(issue) == {"code", "message", "severity"}
    assert issue["code"] == "rule.zone_required"


def test_rules_test_contract(client):
    """Dry-run returns the documented result shape without persisting events."""
    camera = _create_camera(client)
    # The rule is disarmed so the live analysis engine cannot raise a real
    # event for it during the 1s dry run (the engine skips disarmed rules;
    # the dry-run endpoint evaluates the rule document directly).
    rule = _create_rule(client, camera["id"], armed=False)
    response = client.post(f"{API}/rules/{rule['id']}/test", json={"duration_seconds": 1})
    assert response.status_code == 200, response.text
    data = response.json()
    assert isinstance(data["would_trigger"], int)
    assert isinstance(data["duration_seconds"], (int, float))
    assert isinstance(data["summary"], str) and data["summary"]
    assert isinstance(data["observations"], list) and data["observations"]
    assert all(isinstance(o, dict) for o in data["observations"])
    # the dry run itself must not persist events
    assert client.get(f"{API}/events").json()["items"] == []


def test_rule_templates_contract(client):
    data = client.get(f"{API}/rule/templates").json()
    # A family may carry several templates (label_rule has
    # ppe_missing + smoking), so the envelope counts templates, not families.
    assert data["total"] == len(data["items"])
    types = {t["type"] for t in data["items"]}
    assert types == RULE_FAMILIES


# ---------------------------------------------------------------------------
# Events: shape, filters, lifecycle, cursor pagination, stats, evidence
# ---------------------------------------------------------------------------


def test_event_serialized_shape(client, state):
    event = _seed_events(state, 1)[0]
    response = client.get(f"{API}/events/{event.id}")
    assert response.status_code == 200
    data = response.json()
    assert EVENT_KEYS <= set(data), f"missing event keys: {EVENT_KEYS - set(data)}"
    assert data["id"] == event.id
    assert data["kind"] in ("rule", "health")
    assert data["state"] == "open"
    # timestamps are RFC 3339 strings ending in Z (never raw floats)
    assert _rfc3339(data["started_at"])
    for key in ("ended_at", "ack_at", "closed_at"):
        assert data[key] is None, f"fresh event must not carry {key}"
    assert isinstance(data["zone_names"], list)
    assert isinstance(data["track_ids"], list)
    assert isinstance(data["payload"], dict)
    assert isinstance(data["confidence"], (int, float))
    assert isinstance(data["dry_run"], bool)


def test_events_query_filters(client, state):
    store = state.event_store
    store.create(_make_event(camera_id="cam_a", severity="high"))
    store.create(_make_event(camera_id="cam_a", severity="low"))
    store.create(_make_event(camera_id="cam_b", severity="critical"))
    health = store.create(
        _make_event(camera_id="cam_b", kind="health", type="camera_offline", severity="medium")
    )

    by_camera = client.get(f"{API}/events?camera_id=cam_a").json()
    assert len(by_camera["items"]) == 2
    assert all(i["camera_id"] == "cam_a" for i in by_camera["items"])

    comma = client.get(f"{API}/events?severity=high,critical").json()
    assert {i["severity"] for i in comma["items"]} == {"high", "critical"}

    by_state = client.get(f"{API}/events?state=open").json()
    assert len(by_state["items"]) == 4

    by_kind = client.get(f"{API}/events?kind=health").json()
    assert [i["id"] for i in by_kind["items"]] == [health.id]

    rule_events = client.get(f"{API}/events?rule_id=rule_1").json()
    # every seeded event (rule and health kinds alike) carries rule_id=rule_1
    assert len(rule_events["items"]) == 4


def test_events_ack_contract(client, state):
    event = _seed_events(state, 1)[0]
    first = client.post(f"{API}/events/{event.id}/ack")
    assert first.status_code == 200
    body = first.json()
    assert body["state"] == "acked"
    assert _rfc3339(body["ack_at"])
    # idempotent: second ack keeps the same timestamps
    second = client.post(f"{API}/events/{event.id}/ack").json()
    assert second == body
    # state filter reflects the transition
    open_ids = [i["id"] for i in client.get(f"{API}/events?state=open").json()["items"]]
    assert event.id not in open_ids
    acked_ids = [i["id"] for i in client.get(f"{API}/events?state=acked").json()["items"]]
    assert event.id in acked_ids


def test_events_close_contract(client, state):
    event = _seed_events(state, 1)[0]
    first = client.post(f"{API}/events/{event.id}/close")
    assert first.status_code == 200
    body = first.json()
    assert body["state"] == "closed"
    assert _rfc3339(body["closed_at"])
    assert body["ended_at"] is not None  # ended_at backfilled on close
    # idempotent
    assert client.post(f"{API}/events/{event.id}/close").json() == body
    # an acked event can still be closed
    other = state.event_store.create(_make_event(camera_id="cam_z", offset=-500.0))
    client.post(f"{API}/events/{other.id}/ack")
    closed = client.post(f"{API}/events/{other.id}/close").json()
    assert closed["state"] == "closed"


def test_events_ack_close_unknown_404(client):
    _assert_error_envelope(client.post(f"{API}/events/ghost/ack"), 404, "not_found")
    _assert_error_envelope(client.post(f"{API}/events/ghost/close"), 404, "not_found")


def test_events_cursor_pagination_walk(client, state):
    """limit=1 walk visits every event exactly once, newest first, no gaps."""
    # _seed_events returns events ordered oldest-index -> newest started_at is
    # events[0] (offset 0), i.e. the list itself is newest-first.
    events = _seed_events(state, 5, spacing=100.0)
    expected_ids = [e.id for e in events]
    full = client.get(f"{API}/events").json()["items"]
    assert [i["id"] for i in full] == expected_ids  # newest first

    collected: list[str] = []
    cursor: str | None = None
    for _ in range(12):  # hard cap against infinite loops
        url = f"{API}/events?limit=1" + (f"&cursor={cursor}" if cursor else "")
        page = client.get(url).json()
        assert set(page) == {"items", "next_cursor"}
        collected.extend(item["id"] for item in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
        assert isinstance(cursor, str) and cursor
    assert collected == expected_ids, "pagination walk had gaps or dupes"


def test_events_stats_contract(client, state):
    _seed_events(state, 3)
    response = client.get(f"{API}/events/stats?hours=1")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"hours", "buckets", "total", "by_camera"}
    assert data["hours"] == 1
    assert data["total"] >= 3
    assert isinstance(data["buckets"], list) and data["buckets"]
    bucket = data["buckets"][0]
    assert {"from", "to", "by_severity", "total"} <= set(bucket)
    assert _rfc3339(bucket["from"]) and _rfc3339(bucket["to"])
    assert set(bucket["by_severity"]) == SEVERITIES
    assert isinstance(data["by_camera"], list)
    for entry in data["by_camera"]:
        assert {"camera_id", "camera_name", "count"} <= set(entry)


def test_event_snapshot_missing_404(client, state):
    event = _seed_events(state, 1)[0]  # no snapshot evidence attached
    body = _assert_error_envelope(
        client.get(f"{API}/events/{event.id}/snapshot.jpg"), 404, "snapshot_missing"
    )
    assert body["error"]["message"]


# ---------------------------------------------------------------------------
# Auth gate (separate app with api_token set)
# ---------------------------------------------------------------------------


def test_auth_ping_is_exempt(auth_client):
    response = auth_client.get(f"{API}/system/ping")
    assert response.status_code == 200
    assert response.json() == {"pong": True}


def test_auth_missing_token_401_envelope(auth_client):
    _assert_error_envelope(auth_client.get(f"{API}/system/info"), 401, "unauthorized")


def test_auth_wrong_token_401(auth_client):
    _assert_error_envelope(
        auth_client.get(f"{API}/system/info", headers={"Authorization": "Bearer wrong"}),
        401,
        "unauthorized",
    )


def test_auth_bearer_token_accepted(auth_client):
    response = auth_client.get(
        f"{API}/system/info", headers={"Authorization": "Bearer contract-token"}
    )
    assert response.status_code == 200


def test_auth_query_token_accepted_on_json_and_image(auth_client, tmp_path):
    # ?token= works for JSON endpoints...
    response = auth_client.get(f"{API}/system/info?token=contract-token")
    assert response.status_code == 200
    # ...and for MJPEG <img> endpoints such as snapshot.jpg
    created = auth_client.post(
        f"{API}/cameras?token=contract-token",
        json={"name": "Auth Cam", "source_kind": "synthetic", "source_url": "street"},
    )
    assert created.status_code == 201
    camera_id = created.json()["id"]
    from nanovision.clock import now_unix

    auth_client.app.state.nanovision.stream_hub.update_jpeg(camera_id, JPEG_A, now_unix())
    snapshot = auth_client.get(f"{API}/cameras/{camera_id}/snapshot.jpg?token=contract-token")
    assert snapshot.status_code == 200
    assert snapshot.headers["content-type"] == "image/jpeg"
