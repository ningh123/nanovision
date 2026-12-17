"""Cameras CRUD + snapshot/PTZ envelopes (needs cameras.registry to exist)."""

from __future__ import annotations

import importlib

import pytest


def _require_modules(*names: str) -> None:
    """Skip the whole module when optional domain modules are missing/broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.cameras.registry")

API = "/api/v1/cameras"

SYNTHETIC_CAM = {
    "name": "Test Cam",
    "source_kind": "synthetic",
    "source_url": "street",
    "location": "HQ",
    "tags": ["test"],
}


def _create_camera(client, **overrides):
    body = dict(SYNTHETIC_CAM)
    body.update(overrides)
    response = client.post(API, json=body)
    assert response.status_code == 201, response.text
    return response.json()


def test_create_camera(client):
    camera = _create_camera(client)
    assert camera["id"]
    assert camera["name"] == "Test Cam"
    assert camera["source_kind"] == "synthetic"
    assert camera["enabled"] is True
    assert "revision" in camera and camera["revision"] >= 1
    assert "created_at" in camera and "updated_at" in camera
    # never leaks credentials
    assert "password" not in camera


def test_create_onvif_camera_does_not_leak_password(client):
    camera = _create_camera(
        client,
        name="Onvif Cam",
        source_kind="onvif",
        source_url="",
        onvif={
            "endpoint": "http://10.0.0.5:80/onvif/device_service",
            "username": "admin",
            "password": "super-secret",
        },
    )
    assert camera["source_kind"] == "onvif"
    assert "super-secret" not in camera.get("onvif_endpoint", "")
    assert "super-secret" not in str(camera)


def test_list_cameras(client):
    _create_camera(client)
    _create_camera(client, name="Second Cam")
    response = client.get(API)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert len(data["items"]) == 2
    names = {item["name"] for item in data["items"]}
    assert names == {"Test Cam", "Second Cam"}


def test_get_single_camera(client):
    camera = _create_camera(client)
    response = client.get(f"{API}/{camera['id']}")
    assert response.status_code == 200
    assert response.json()["id"] == camera["id"]


def test_get_unknown_camera_404(client):
    response = client.get(f"{API}/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"


def test_patch_bumps_revision(client):
    camera = _create_camera(client)
    response = client.patch(
        f"{API}/{camera['id']}", json={"name": "Renamed", "revision": camera["revision"]}
    )
    assert response.status_code == 200
    updated = response.json()
    assert updated["name"] == "Renamed"
    assert updated["revision"] > camera["revision"]


def test_patch_stale_revision_conflict(client):
    camera = _create_camera(client)
    # First patch with the current revision succeeds...
    ok = client.patch(
        f"{API}/{camera['id']}", json={"name": "Renamed", "revision": camera["revision"]}
    )
    assert ok.status_code == 200
    # ...replaying the old revision must conflict.
    stale = client.patch(
        f"{API}/{camera['id']}", json={"name": "Again", "revision": camera["revision"]}
    )
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "revision_mismatch"


def test_delete_camera(client):
    camera = _create_camera(client)
    response = client.delete(f"{API}/{camera['id']}")
    assert response.status_code == 204
    after = client.get(f"{API}/{camera['id']}")
    assert after.status_code == 404


def test_create_unknown_source_kind_400(client):
    response = client.post(API, json={"name": "Bad", "source_kind": "hologram", "source_url": "x"})
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "validation_failed"


def test_snapshot_offline_409_envelope(client):
    """No frames pushed yet: the endpoint must answer 409 camera_offline."""
    camera = _create_camera(client)
    response = client.get(f"{API}/{camera['id']}/snapshot.jpg")
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "camera_offline"


def test_snapshot_unknown_camera_404(client):
    response = client.get(f"{API}/nope/snapshot.jpg")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_ptz_on_synthetic_camera_501(client):
    camera = _create_camera(client)
    response = client.post(
        f"{API}/{camera['id']}/ptz/move",
        json={"pan_speed": 0.1, "tilt_speed": 0.0, "zoom_speed": 0.0},
    )
    assert response.status_code == 501
    body = response.json()
    assert body["error"]["code"] == "unsupported_capability"


def test_ptz_stop_501_envelope(client):
    camera = _create_camera(client)
    response = client.post(f"{API}/{camera['id']}/ptz/stop")
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "unsupported_capability"


def test_detections_null_when_no_engine_output(client):
    camera = _create_camera(client)
    response = client.get(f"{API}/{camera['id']}/detections")
    assert response.status_code == 200
    assert response.json() is None


def test_test_source_unknown_kind_400(client):
    response = client.post(f"{API}/test", json={"source_kind": "smoke", "source_url": ""})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_failed"


def test_test_source_only_probes_camera_kinds(client):
    """Only ``onvif`` and ``rtsp`` are probeable; anything else is a 400.

    The synthetic/file kinds registered for the test session are capture
    fixtures, not product sources, so the probe endpoint does not know them.
    """
    for kind in ("synthetic", "file"):
        response = client.post(f"{API}/test", json={"source_kind": kind, "source_url": "x"})
        assert response.status_code == 400, kind
        assert response.json()["error"]["code"] == "validation_failed"
