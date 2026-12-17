"""ONVIF profile selection API tests.

Covers: ``POST /onvif/probe`` profile_token threading, ``POST /cameras/{id}/probe``
profile switching (stored profile_token + stream/snapshot URIs + source_url),
``GET /cameras/{id}/onvif/profiles``, and manual ``source_url`` PATCH for
RTSP/file cameras.
"""

from __future__ import annotations

import importlib

import pytest

from nanovision.cameras.onvif_client import OnvifProbeResult


def _require_modules(*names: str) -> None:
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.cameras.registry", "nanovision.cameras.onvif_client")

CAMERAS = "/api/v1/cameras"
PROBE = "/api/v1/onvif/probe"

DUAL_PROFILES = [
    {"token": "MainH265", "name": "Main", "width": 3840, "height": 2160, "encoder": "H265"},
    {"token": "SubH264", "name": "Sub", "width": 640, "height": 360, "encoder": "H264"},
]


def _create_onvif_camera(client, **onvif_extra) -> dict:
    onvif = {
        "endpoint": "http://192.168.1.64/onvif/device_service",
        "username": "admin",
        "password": "sekret",
    }
    onvif.update(onvif_extra)
    response = client.post(
        CAMERAS,
        json={
            "name": "Dual Stream Cam",
            "source_kind": "onvif",
            "source_url": "",
            # Disabled: no capture worker tries to reach the fake RTSP host.
            "enabled": False,
            "onvif": onvif,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _install_probe(monkeypatch, calls: list[dict], result_factory) -> None:
    async def _probe(endpoint, username="", password="", timeout=6.0, **kwargs):
        calls.append({"endpoint": endpoint, "kwargs": dict(kwargs)})
        return result_factory(endpoint, kwargs.get("profile_token"))

    monkeypatch.setattr("nanovision.cameras.onvif_client.probe_onvif", _probe)


def _result_for(endpoint: str, requested: str | None) -> OnvifProbeResult:
    token = requested if requested in ("MainH265", "SubH264") else "MainH265"
    return OnvifProbeResult(
        ok=True,
        endpoint=endpoint,
        device_info={"manufacturer": "Acme", "model": "Dual"},
        profiles=list(DUAL_PROFILES),
        profile_token=token,
        stream_uri=f"rtsp://192.168.1.64:554/{token}/live",
        snapshot_uri=f"http://192.168.1.64/snapshot/{token}.jpg",
        ptz=False,
    )


def test_onvif_probe_endpoint_forwards_profile_token(client, monkeypatch):
    calls: list[dict] = []
    _install_probe(monkeypatch, calls, _result_for)

    response = client.post(
        PROBE,
        json={
            "endpoint": "http://192.168.1.64/onvif/device_service",
            "username": "admin",
            "password": "sekret",
            "profile_token": "SubH264",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ok"] is True
    assert body["profile_token"] == "SubH264"
    assert body["stream_uri"].endswith("/SubH264/live")
    assert calls == [
        {
            "endpoint": "http://192.168.1.64/onvif/device_service",
            "kwargs": {"profile_token": "SubH264"},
        }
    ]


def test_onvif_probe_endpoint_rejects_non_string_profile_token(client):
    response = client.post(PROBE, json={"endpoint": "http://x/onvif/device_service", "profile_token": 5})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_failed"


def test_camera_reprobe_with_profile_token_switches_profile(client, monkeypatch):
    calls: list[dict] = []
    _install_probe(monkeypatch, calls, _result_for)
    camera = _create_onvif_camera(
        client,
        profile_token="MainH265",
        stream_uri="rtsp://admin:sekret@192.168.1.64:554/MainH265/live",
        snapshot_uri="http://admin:sekret@192.168.1.64/snapshot/MainH265.jpg",
    )

    response = client.post(f"{CAMERAS}/{camera['id']}/probe", json={"profile_token": "SubH264"})

    assert response.status_code == 200, response.text
    updated = response.json()
    assert updated["revision"] == 2
    assert "sekret" not in str(updated)
    assert "rtsp://" not in str(updated)
    assert calls[-1]["kwargs"].get("profile_token") == "SubH264"

    state = client.app.state.nanovision
    stored = state.registry.get(camera["id"])
    assert stored.onvif.profile_token == "SubH264"
    assert stored.onvif.stream_uri == "rtsp://192.168.1.64:554/SubH264/live"
    assert stored.onvif.snapshot_uri == "http://192.168.1.64/snapshot/SubH264.jpg"
    # source_url tracks the resolved stream URI so capture restarts on the new profile
    assert stored.source_url == "rtsp://192.168.1.64:554/SubH264/live"
    assert [p["token"] for p in stored.onvif.device_info["profiles"]] == ["MainH265", "SubH264"]


def test_camera_reprobe_get_uses_stored_profile_token(client, monkeypatch):
    calls: list[dict] = []
    _install_probe(monkeypatch, calls, _result_for)
    camera = _create_onvif_camera(
        client,
        profile_token="SubH264",
        stream_uri="rtsp://192.168.1.64:554/SubH264/live",
    )

    response = client.get(f"{CAMERAS}/{camera['id']}/probe")

    assert response.status_code == 200, response.text
    assert calls[-1]["kwargs"].get("profile_token") == "SubH264"
    stored = client.app.state.nanovision.registry.get(camera["id"])
    assert stored.onvif.profile_token == "SubH264"


def test_onvif_profiles_endpoint_lists_profiles_and_active_encoder(client, monkeypatch):
    calls: list[dict] = []
    _install_probe(monkeypatch, calls, _result_for)
    camera = _create_onvif_camera(client, profile_token="MainH265")
    client.post(f"{CAMERAS}/{camera['id']}/probe", json={"profile_token": "MainH265"})

    response = client.get(f"{CAMERAS}/{camera['id']}/onvif/profiles")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 2
    assert body["profile_token"] == "MainH265"
    assert body["encoder"] == "H265"
    assert body["items"][0] == {
        "token": "MainH265",
        "name": "Main",
        "width": 3840,
        "height": 2160,
        "encoder": "H265",
    }
    assert "sekret" not in str(body)
    assert "rtsp://" not in str(body)


def test_onvif_profiles_endpoint_errors(client):
    camera = client.post(
        CAMERAS, json={"name": "Synthetic", "source_kind": "synthetic", "source_url": "street"}
    ).json()
    assert client.get(f"{CAMERAS}/{camera['id']}/onvif/profiles").status_code == 400
    assert client.get(f"{CAMERAS}/ghost/onvif/profiles").status_code == 404


def test_patch_source_url_for_rtsp_and_file_cameras(client):
    camera = client.post(
        CAMERAS,
        json={
            "name": "Manual RTSP",
            "source_kind": "rtsp",
            "source_url": "rtsp://old/stream",
            "analysis": {"mode": "off"},
        },
    ).json()

    response = client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={"source_url": "rtsp://user:pass@192.168.1.50:554/Streaming/Channels/102"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_url"] == "rtsp://user:pass@192.168.1.50:554/Streaming/Channels/102"
    assert body["revision"] == camera["revision"] + 1

    empty = client.patch(f"{CAMERAS}/{camera['id']}", json={"source_url": "   "})
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "validation_failed"


def test_patch_source_url_rejected_for_onvif_and_synthetic(client):
    onvif = _create_onvif_camera(client)
    bad_onvif = client.patch(f"{CAMERAS}/{onvif['id']}", json={"source_url": "rtsp://x/stream"})
    assert bad_onvif.status_code == 400
    synthetic = client.post(
        CAMERAS, json={"name": "Syn", "source_kind": "synthetic", "source_url": "street"}
    ).json()
    bad_syn = client.patch(f"{CAMERAS}/{synthetic['id']}", json={"source_url": "lobby"})
    assert bad_syn.status_code == 400
