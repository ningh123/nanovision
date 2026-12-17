"""API tests for ``GET /cameras/{id}/ptz/presets`` (real ONVIF preset list).

Error-contract matrix plus the happy path. The device side is faked at the
``OnvifClient.ptz_get_presets`` boundary — no real PTZ device is needed; the
device-level mapping is covered offline in ``tests/unit/test_onvif_presets.py``.
"""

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
    "name": "Synthetic Cam",
    "source_kind": "synthetic",
    "source_url": "street",
}

ONVIF_CAM = {
    "name": "Onvif Cam",
    "source_kind": "onvif",
    "source_url": "",
    "onvif": {
        "endpoint": "http://192.168.1.64/onvif/device_service",
        "username": "admin",
        "password": "sekret",
        "ptz": True,
    },
}


def _create_camera(client, body):
    response = client.post(API, json=body)
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture()
def onvif_ptz_camera(client):
    return _create_camera(client, ONVIF_CAM)


def test_ptz_presets_unknown_camera_404(client):
    response = client.get(f"{API}/missing/ptz/presets")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_ptz_presets_synthetic_camera_400_not_onvif(client):
    camera = _create_camera(client, SYNTHETIC_CAM)
    response = client.get(f"{API}/{camera['id']}/ptz/presets")
    assert response.status_code == 400
    body = response.json()["error"]
    assert body["code"] == "not_onvif"
    assert "not an ONVIF camera" in body["message"]


def test_ptz_presets_without_ptz_capability_501(client):
    body = dict(ONVIF_CAM)
    body["onvif"] = {**ONVIF_CAM["onvif"], "ptz": False}
    camera = _create_camera(client, body)
    response = client.get(f"{API}/{camera['id']}/ptz/presets")
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "unsupported_capability"


def test_ptz_presets_onvif_failure_502(client, onvif_ptz_camera, monkeypatch):
    async def _fail(self):
        raise RuntimeError("device did not answer")

    monkeypatch.setattr("nanovision.cameras.onvif_client.OnvifClient.ptz_get_presets", _fail)
    response = client.get(f"{API}/{onvif_ptz_camera['id']}/ptz/presets")
    assert response.status_code == 502
    body = response.json()["error"]
    assert body["code"] == "onvif_error"
    assert "device did not answer" in body["message"]


def test_ptz_presets_happy_path(client, onvif_ptz_camera, monkeypatch):
    seen: dict = {}

    async def _presets(self):
        seen["cfg_endpoint"] = self._cfg.endpoint
        return [{"token": "1", "name": "Home"}, {"token": "2", "name": "Gate"}]

    closed: list[bool] = []

    def _close(self):
        closed.append(True)

    monkeypatch.setattr("nanovision.cameras.onvif_client.OnvifClient.ptz_get_presets", _presets)
    monkeypatch.setattr("nanovision.cameras.onvif_client.OnvifClient.close", _close)

    response = client.get(f"{API}/{onvif_ptz_camera['id']}/ptz/presets")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data == {"items": [{"token": "1", "name": "Home"}, {"token": "2", "name": "Gate"}], "total": 2}
    # The client was built from the camera's stored ONVIF config and released.
    assert seen["cfg_endpoint"] == ONVIF_CAM["onvif"]["endpoint"]
    assert closed == [True]


def test_ptz_presets_empty_list_is_valid(client, onvif_ptz_camera, monkeypatch):
    async def _presets(self):
        return []

    monkeypatch.setattr("nanovision.cameras.onvif_client.OnvifClient.ptz_get_presets", _presets)
    response = client.get(f"{API}/{onvif_ptz_camera['id']}/ptz/presets")
    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0}


def test_ptz_presets_never_leaks_credentials(client, onvif_ptz_camera, monkeypatch):
    async def _presets(self):
        return [{"token": "1", "name": "Front door"}]

    monkeypatch.setattr("nanovision.cameras.onvif_client.OnvifClient.ptz_get_presets", _presets)
    response = client.get(f"{API}/{onvif_ptz_camera['id']}/ptz/presets")
    assert response.status_code == 200
    assert "sekret" not in response.text
