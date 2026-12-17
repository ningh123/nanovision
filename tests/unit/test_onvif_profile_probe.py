"""ONVIF profile selection: probe resolves stream/snapshot URIs for the chosen profile.

Dual-stream cameras (e.g. H.265 main stream + H.264 sub stream) expose several
media profiles; the probe must resolve GetStreamUri / GetSnapshotUri for the
requested profile instead of always the first one, and report which profile
the resolved URIs belong to.
"""

from __future__ import annotations

import pytest

from nanovision.cameras.onvif_client import OnvifProbeResult, probe_onvif

pytest.importorskip("onvif")

service_calls: dict[str, list] = {}


class _FakeService:
    def __init__(self, responses: dict):
        self._responses = responses

    def __getattr__(self, name):
        async def call(params=None):
            service_calls.setdefault(name, []).append(params)
            response = self._responses.get(name)
            if callable(response):
                return response(params or {})
            return response

        return call


class _FakeCamera:
    profiles_payload: list = []

    def __init__(self, host, port, user, passwd, no_cache=False, **kwargs):
        self.host = host
        self.port = port
        self.user = user
        self.passwd = passwd

    async def update_xaddrs(self):
        return None

    async def create_devicemgmt_service(self):
        return _FakeService({"GetDeviceInformation": {"Manufacturer": "Acme", "Model": "Dual"}})

    async def create_media_service(self):
        def _uri_for_profile(params):
            token = params.get("ProfileToken")
            return {"Uri": f"rtsp://192.168.1.64:554/{token}/stream"}

        def _snapshot_for_profile(params):
            token = params.get("ProfileToken")
            return {"Uri": f"http://192.168.1.64/snapshot/{token}.jpg"}

        return _FakeService(
            {
                "GetProfiles": _FakeCamera.profiles_payload,
                "GetStreamUri": _uri_for_profile,
                "GetSnapshotUri": _snapshot_for_profile,
            }
        )

    async def create_ptz_service(self):
        raise RuntimeError("no ptz")

    async def close(self):
        return None


DUAL_PROFILES = [
    {
        "Token": "MainH265",
        "Name": "Main",
        "VideoEncoderConfiguration": {
            "Resolution": {"Width": 3840, "Height": 2160},
            "Encoding": 6,  # H265
        },
    },
    {
        "Token": "SubH264",
        "Name": "Sub",
        "VideoEncoderConfiguration": {
            "Resolution": {"Width": 640, "Height": 360},
            "Encoding": 2,  # H264
        },
    },
]


@pytest.fixture()
def fake_camera(monkeypatch):
    service_calls.clear()
    _FakeCamera.profiles_payload = list(DUAL_PROFILES)
    monkeypatch.setattr("onvif.ONVIFCamera", _FakeCamera)
    return _FakeCamera


async def test_probe_resolves_first_profile_by_default(fake_camera):
    result = await probe_onvif("http://192.168.1.64/onvif/device_service", "admin", "secret")

    assert result.ok is True
    assert result.profile_token == "MainH265"
    assert result.stream_uri == "rtsp://admin:secret@192.168.1.64:554/MainH265/stream"
    assert result.snapshot_uri == "http://admin:secret@192.168.1.64/snapshot/MainH265.jpg"
    assert service_calls["GetStreamUri"][-1]["ProfileToken"] == "MainH265"
    assert service_calls["GetSnapshotUri"][-1]["ProfileToken"] == "MainH265"
    assert [p["encoder"] for p in result.profiles] == ["H265", "H264"]


async def test_probe_resolves_requested_profile_token(fake_camera):
    result = await probe_onvif(
        "http://192.168.1.64/onvif/device_service",
        "admin",
        "secret",
        profile_token="SubH264",
    )

    assert result.ok is True
    assert result.profile_token == "SubH264"
    assert result.stream_uri == "rtsp://admin:secret@192.168.1.64:554/SubH264/stream"
    assert result.snapshot_uri == "http://admin:secret@192.168.1.64/snapshot/SubH264.jpg"
    assert service_calls["GetStreamUri"][-1]["ProfileToken"] == "SubH264"
    assert service_calls["GetSnapshotUri"][-1]["ProfileToken"] == "SubH264"


async def test_probe_unknown_profile_token_falls_back_to_first(fake_camera):
    result = await probe_onvif(
        "http://192.168.1.64/onvif/device_service",
        "admin",
        "secret",
        profile_token="NoSuchProfile",
    )

    assert result.ok is True
    assert result.profile_token == "MainH265"
    assert result.stream_uri == "rtsp://admin:secret@192.168.1.64:554/MainH265/stream"


async def test_probe_without_profiles_leaves_profile_token_none(fake_camera):
    _FakeCamera.profiles_payload = []
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")

    assert result.ok is True
    assert result.profile_token is None
    assert result.stream_uri is None


def test_probe_result_profile_token_defaults_none():
    assert OnvifProbeResult().profile_token is None
    assert OnvifProbeResult(profile_token="Sub").profile_token == "Sub"
