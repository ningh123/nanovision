"""Manual RTSP source tests + source probe codec detection (H.264 / H.265)."""

from __future__ import annotations

import importlib

import pytest

from nanovision.server.api_cameras import _codec_label, _redact_target

CAMERAS = "/api/v1/cameras"


def _require_modules(*names: str) -> None:
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.cameras.registry")


def test_cameras_test_rtsp_reports_codec(client, monkeypatch):
    def fake_probe(target):
        assert target == "rtsp://192.168.1.10:554/Streaming/Channels/101"
        return {"opened": True, "width": 1920, "height": 1080, "fps": 25.0, "codec": "H.265"}

    monkeypatch.setattr("nanovision.server.api_cameras._probe_capture", fake_probe)

    response = client.post(
        f"{CAMERAS}/test",
        json={
            "source_kind": "rtsp",
            "source_url": "rtsp://192.168.1.10:554/Streaming/Channels/101",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "detail": {"opened": True, "width": 1920, "height": 1080, "fps": 25.0, "codec": "H.265"},
    }


def test_cameras_test_error_never_leaks_rtsp_credentials(client, monkeypatch):
    url = "rtsp://viewer:super-secret-pw@192.168.1.10:554/stream"

    def fake_probe(target):
        raise RuntimeError(f"could not open source: {target}")

    monkeypatch.setattr("nanovision.server.api_cameras._probe_capture", fake_probe)

    response = client.post(f"{CAMERAS}/test", json={"source_kind": "rtsp", "source_url": url})

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    message = body["error"]["message"]
    assert "super-secret-pw" not in message
    assert "viewer" not in message
    assert "rtsp://192.168.1.10:554/stream" in message


def test_create_manual_rtsp_camera(client):
    response = client.post(
        CAMERAS,
        json={
            "name": "Gate RTSP",
            "source_kind": "rtsp",
            "source_url": "rtsp://viewer:pass@192.168.1.10:554/Streaming/Channels/102",
            "location": "Gate",
            # Analysis off: creating the camera must not dial the fake RTSP host.
            "analysis": {"mode": "off"},
        },
    )

    assert response.status_code == 201, response.text
    camera = response.json()
    assert camera["source_kind"] == "rtsp"
    assert camera["name"] == "Gate RTSP"
    assert camera["source_url"] == "rtsp://viewer:pass@192.168.1.10:554/Streaming/Channels/102"

    fetched = client.get(f"{CAMERAS}/{camera['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["source_kind"] == "rtsp"


def test_codec_label_and_redaction_helpers():
    assert _codec_label("h264") == "H.264"
    assert _codec_label("avc1") == "H.264"
    assert _codec_label("hevc") == "H.265"
    assert _codec_label("hvc1") == "H.265"
    assert _codec_label("") == ""
    assert _redact_target("rtsp://user:pw@10.0.0.5:554/live") == "rtsp://10.0.0.5:554/live"
    assert _redact_target("/var/videos/a.mp4") == "/var/videos/a.mp4"
    assert _redact_target("rtsp://10.0.0.5/live") == "rtsp://10.0.0.5/live"
