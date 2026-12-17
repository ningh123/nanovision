"""ONVIF API tests: discovery validation + per-camera re-probe route.

The discovery network and the ONVIF probe are monkeypatched at the module
boundary; no real network is touched.
"""

from __future__ import annotations

import importlib

import pytest

from nanovision.cameras.onvif_client import OnvifProbeResult


def _require_modules(*names: str) -> None:
    """Skip the whole module when optional domain modules are missing/broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.cameras.registry", "nanovision.cameras.onvif_discovery")

DISCOVER = "/api/v1/onvif/discover"
PROBE = "/api/v1/onvif/probe"
CAMERAS = "/api/v1/cameras"

ONVIF_CAM = {
    "name": "Onvif Gate",
    "source_kind": "onvif",
    "source_url": "",
    "onvif": {
        "endpoint": "http://192.168.1.64/onvif/device_service",
        "username": "admin",
        "password": "sekret",
    },
}


def _create_onvif_camera(client, **overrides) -> dict:
    body = dict(ONVIF_CAM)
    body.update(overrides)
    response = client.post(CAMERAS, json=body)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture()
def fake_discover(monkeypatch):
    """Replace the discovery loop; records the kwargs it was called with."""
    calls: list[dict] = []

    def _discover(timeout=3.0, mode="multicast", unicast_targets=None):
        calls.append({"timeout": timeout, "mode": mode, "targets": unicast_targets})
        _ = unicast_targets
        return [
            {
                "address": "urn:uuid:device-1",
                "xaddrs": "http://192.168.1.64:2020/onvif/device_service",
                "scopes": "onvif://www.onvif.org/name/CamA",
                "endpoint": "http://192.168.1.64:2020/onvif/device_service",
                "via": mode if mode != "both" else "multicast",
            }
        ]

    monkeypatch.setattr("nanovision.cameras.onvif_discovery.discover_onvif", _discover)
    return calls


# ---------------------------------------------------------------------------
# POST /onvif/discover: body validation + threading of mode/targets
# ---------------------------------------------------------------------------


def test_discover_defaults_to_multicast(client, fake_discover):
    response = client.post(DISCOVER, json={"timeout": 2})

    assert response.status_code == 200
    items = response.json()["items"]
    assert response.json()["total"] == 1
    assert items[0]["via"] == "multicast"
    assert fake_discover[0]["mode"] == "multicast"
    assert fake_discover[0]["targets"] is None
    assert fake_discover[0]["timeout"] == 2.0


def test_discover_unicast_targets_threaded_through(client, fake_discover):
    body = {"mode": "unicast", "targets": ["127.0.0.1:8899", "[::1]:3702"], "timeout": 2}
    response = client.post(DISCOVER, json=body)

    assert response.status_code == 200, response.text
    assert response.json()["items"][0]["via"] == "unicast"
    assert fake_discover[0]["mode"] == "unicast"
    # The route passes pre-parsed (host, port) tuples.
    assert fake_discover[0]["targets"] == [("127.0.0.1", 8899), ("::1", 3702)]


def test_discover_targets_without_mode_defaults_to_unicast(client, fake_discover):
    response = client.post(DISCOVER, json={"targets": ["10.0.0.5:3702"]})

    assert response.status_code == 200
    assert fake_discover[0]["mode"] == "unicast"
    assert fake_discover[0]["targets"] == [("10.0.0.5", 3702)]


def test_discover_both_mode_passes_targets(client, fake_discover):
    response = client.post(DISCOVER, json={"mode": "both", "targets": ["10.0.0.5:3702"]})

    assert response.status_code == 200
    assert fake_discover[0]["mode"] == "both"


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "sideways"},
        {"mode": 12},
        {"mode": "unicast"},  # no targets
        {"mode": "multicast", "targets": ["127.0.0.1:3702"]},  # targets need unicast/both
        {"targets": "127.0.0.1:3702"},  # not a list
        {"targets": [123]},  # non-string entry
        {"targets": [f"10.0.0.{i}:3702" for i in range(17)]},  # 17 > max 16
        {"mode": "unicast", "targets": ["no-port"]},
        {"mode": "unicast", "targets": ["host:notaport"]},
        {"mode": "unicast", "targets": ["host:0"]},
        {"mode": "unicast", "targets": ["host:70000"]},
        {"mode": "unicast", "targets": [""]},
    ],
)
def test_discover_invalid_bodies_are_400(client, fake_discover, body):
    response = client.post(DISCOVER, json=body)

    assert response.status_code == 400, body
    assert response.json()["error"]["code"] == "validation_failed"
    assert fake_discover == [], "discovery must not run for invalid bodies"


def test_discover_empty_body_ok(client, fake_discover):
    response = client.post(DISCOVER, json=None)

    assert response.status_code == 200
    assert fake_discover[0]["mode"] == "multicast"


# ---------------------------------------------------------------------------
# POST /api/v1/cameras/{id}/probe
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_probe_ok(monkeypatch):
    calls: list[dict] = []

    async def _probe(endpoint, username="", password="", timeout=8.0):
        calls.append({"endpoint": endpoint, "username": username, "password": password})
        return OnvifProbeResult(
            ok=True,
            device_info={"manufacturer": "Acme", "model": "CamX"},
            profiles=[
                {
                    "token": "Profile_1",
                    "name": "Main",
                    "width": 1920,
                    "height": 1080,
                    "encoder": "H264",
                }
            ],
            stream_uri="rtsp://192.168.1.64:554/live",
            snapshot_uri="http://192.168.1.64/snapshot",
            ptz=True,
            endpoint=endpoint,
        )

    monkeypatch.setattr("nanovision.cameras.onvif_client.probe_onvif", _probe)
    return calls


def test_camera_probe_route_updates_onvif_block(client, fake_probe_ok):
    camera = _create_onvif_camera(client)
    assert camera["revision"] == 1
    assert camera["ptz"] is False

    response = client.post(f"{CAMERAS}/{camera['id']}/probe")

    assert response.status_code == 200, response.text
    updated = response.json()
    assert updated["ptz"] is True
    assert updated["revision"] == 2  # revision bumped exactly once
    assert updated["onvif_endpoint"] == "192.168.1.64"
    # public shape never carries credentials or resolved URIs
    blob = str(updated)
    assert "sekret" not in blob
    assert "admin" not in blob
    assert "rtsp://" not in blob

    # stored credentials were reused for the probe
    assert fake_probe_ok == [
        {
            "endpoint": "http://192.168.1.64/onvif/device_service",
            "username": "admin",
            "password": "sekret",
        }
    ]

    # persisted: GET /cameras reflects the refresh; revision is stable
    listed = client.get(CAMERAS).json()["items"]
    gate = next(c for c in listed if c["id"] == camera["id"])
    assert gate["ptz"] is True
    assert gate["revision"] == 2


def test_camera_probe_route_backfills_empty_source_url(client, fake_probe_ok):
    camera = _create_onvif_camera(client, source_url="")

    response = client.post(f"{CAMERAS}/{camera['id']}/probe")
    assert response.status_code == 200

    state = client.app.state.nanovision
    stored = state.registry.get(camera["id"])
    assert stored.source_url == "rtsp://192.168.1.64:554/live"
    # profiles ride along inside device_info (public dict hides them)
    assert stored.onvif.device_info["profiles"][0]["token"] == "Profile_1"
    assert stored.onvif.stream_uri == "rtsp://192.168.1.64:554/live"
    assert stored.onvif.snapshot_uri == "http://192.168.1.64/snapshot"


def test_camera_probe_route_reports_working_endpoint(client, monkeypatch):
    """When the probe succeeds via a different endpoint, the camera stores it."""
    camera = _create_onvif_camera(client)

    async def _probe(endpoint, username="", password="", timeout=8.0):
        return OnvifProbeResult(
            ok=True,
            endpoint="http://192.168.1.64/onvif/device_service",  # fallback path worked
            stream_uri="rtsp://192.168.1.64:554/live",
        )

    monkeypatch.setattr("nanovision.cameras.onvif_client.probe_onvif", _probe)

    response = client.post(f"{CAMERAS}/{camera['id']}/probe")
    assert response.status_code == 200

    state = client.app.state.nanovision
    stored = state.registry.get(camera["id"])
    assert stored.onvif.endpoint == "http://192.168.1.64/onvif/device_service"


def test_camera_probe_route_get_alias(client, fake_probe_ok):
    camera = _create_onvif_camera(client)

    response = client.get(f"{CAMERAS}/{camera['id']}/probe")

    assert response.status_code == 200, response.text
    assert response.json()["ptz"] is True


def test_camera_probe_not_onvif_camera_is_400(client, fake_probe_ok):
    camera = _create_camera = client.post(
        CAMERAS,
        json={"name": "Synthetic", "source_kind": "synthetic", "source_url": "street"},
    ).json()

    response = client.post(f"{CAMERAS}/{camera['id']}/probe")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "not_onvif"


def test_camera_probe_unknown_camera_is_404(client, fake_probe_ok):
    response = client.post(f"{CAMERAS}/missing/probe")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_camera_probe_failure_is_502_with_error(client, monkeypatch):
    camera = _create_onvif_camera(client)

    async def _probe(endpoint, username="", password="", timeout=8.0):
        return OnvifProbeResult(ok=False, error="probe timed out after 8.0s", endpoint=endpoint)

    monkeypatch.setattr("nanovision.cameras.onvif_client.probe_onvif", _probe)

    response = client.post(f"{CAMERAS}/{camera['id']}/probe")

    assert response.status_code == 502
    body = response.json()["error"]
    assert body["code"] == "onvif_probe_failed"
    assert "timed out" in body["message"]
    # nothing was mutated
    state = client.app.state.nanovision
    assert state.registry.get(camera["id"]).revision == 1
    assert state.registry.get(camera["id"]).onvif.ptz is False


def test_camera_probe_does_not_touch_non_onvif_fields(client, fake_probe_ok):
    camera = _create_onvif_camera(client, name="Renamed Later", tags=["gate"])

    response = client.post(f"{CAMERAS}/{camera['id']}/probe")
    assert response.status_code == 200
    updated = response.json()
    assert updated["name"] == "Renamed Later"
    assert updated["tags"] == ["gate"]


# ---------------------------------------------------------------------------
# POST /onvif/probe still works (contract unchanged)
# ---------------------------------------------------------------------------


def test_onvif_probe_endpoint_validates_body(client):
    response = client.post(PROBE, json={})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_failed"


def test_onvif_probe_reports_failure_as_payload_not_error(client, monkeypatch):
    async def _probe(endpoint, username="", password="", timeout=6.0):
        return OnvifProbeResult(ok=False, error="connection refused", endpoint=endpoint)

    monkeypatch.setattr("nanovision.cameras.onvif_client.probe_onvif", _probe)
    response = client.post(PROBE, json={"endpoint": "http://10.9.9.9/onvif/device_service"})

    assert response.status_code == 200  # probe result is the payload
    assert response.json()["ok"] is False
    assert response.json()["error"] == "connection refused"
