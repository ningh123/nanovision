"""Unit tests for onvif_client: URL helpers, probe robustness, fake devices.

Three layers, all offline:

- pure parsing/model helpers (no camera),
- a monkeypatched ``onvif.ONVIFCamera`` double (incl. per-service failure
  injection for the probe-robustness matrix),
- a minimal SOAP server on localhost HTTP (real onvif library) serving a
  nonstandard device-service path, for the custom-path end-to-end tests.

The connection-refused probe test is allowed to attempt a real TCP connect to
``127.0.0.1:1``; the probe's own ``asyncio.wait_for`` guard keeps it fast.
"""

from __future__ import annotations

import asyncio
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nanovision.cameras.onvif_client import (
    OnvifProbeResult,
    apply_credentials_to_uri,
    parse_device_service_url,
    probe_onvif,
)

# ---------------------------------------------------------------------------
# parse_device_service_url
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://1.2.3.4/onvif/device_service", ("1.2.3.4", 80, "/onvif/device_service")),
        ("https://cam.local/onvif/device_service", ("cam.local", 443, "/onvif/device_service")),
        ("http://1.2.3.4:8080/onvif/device_service", ("1.2.3.4", 8080, "/onvif/device_service")),
        ("https://1.2.3.4:8443/onvif/device_service", ("1.2.3.4", 8443, "/onvif/device_service")),
        # Missing / bare-root path -> default device service path.
        ("http://1.2.3.4", ("1.2.3.4", 80, "/onvif/device_service")),
        ("http://1.2.3.4/", ("1.2.3.4", 80, "/onvif/device_service")),
        ("https://1.2.3.4:443", ("1.2.3.4", 443, "/onvif/device_service")),
        # Whitespace tolerance + custom service path preserved.
        (
            "  http://cam.local:8080/onvif/services  ",
            ("cam.local", 8080, "/onvif/services"),
        ),
    ],
)
def test_parse_device_service_url_matrix(endpoint, expected):
    assert parse_device_service_url(endpoint) == expected


@pytest.mark.parametrize(
    "endpoint",
    [
        "",
        "   ",
        "1.2.3.4",
        "1.2.3.4/onvif/device_service",
        "ftp://1.2.3.4/onvif/device_service",
        "http:///onvif/device_service",
        "http://1.2.3.4:not_a_port/onvif/device_service",
        "not a url at all",
        None,
    ],
)
def test_parse_device_service_url_invalid_raises(endpoint):
    with pytest.raises(ValueError):
        parse_device_service_url(endpoint)


# ---------------------------------------------------------------------------
# apply_credentials_to_uri
# ---------------------------------------------------------------------------


def test_apply_credentials_inserts_into_rtsp_authority():
    assert (
        apply_credentials_to_uri(
            "rtsp://192.168.1.64:554/Streaming/Channels/101", "admin", "secret"
        )
        == "rtsp://admin:secret@192.168.1.64:554/Streaming/Channels/101"
    )


def test_apply_credentials_quotes_special_characters():
    assert (
        apply_credentials_to_uri("rtsp://192.168.1.64:554/stream1", "ad min", "p@ss:word")
        == "rtsp://ad%20min:p%40ss%3Aword@192.168.1.64:554/stream1"
    )
    assert (
        apply_credentials_to_uri("http://cam/snapshot.jpg", "admin", "p/w&d=x")
        == "http://admin:p%2Fw%26d%3Dx@cam/snapshot.jpg"
    )


def test_apply_credentials_keeps_existing_credentials():
    assert (
        apply_credentials_to_uri("rtsp://user:pw@192.168.1.64:554/stream1", "admin", "secret")
        == "rtsp://user:pw@192.168.1.64:554/stream1"
    )
    # Only-username or only-password URIs also count as "already has creds".
    assert (
        apply_credentials_to_uri("rtsp://user@192.168.1.64/stream1", "admin", "secret")
        == "rtsp://user@192.168.1.64/stream1"
    )


def test_apply_credentials_no_username_is_noop():
    uri = "rtsp://192.168.1.64:554/stream1"
    assert apply_credentials_to_uri(uri, "", "") == uri


def test_apply_credentials_missing_host_is_noop():
    assert apply_credentials_to_uri("", "admin", "secret") == ""
    assert apply_credentials_to_uri("/relative/path.jpg", "admin", "secret") == "/relative/path.jpg"


def test_apply_credentials_preserves_query_and_port():
    assert (
        apply_credentials_to_uri("http://1.2.3.4:8080/onvif-http/snapshot?Profile=1", "u", "p")
        == "http://u:p@1.2.3.4:8080/onvif-http/snapshot?Profile=1"
    )


# ---------------------------------------------------------------------------
# OnvifProbeResult model defaults
# ---------------------------------------------------------------------------


def test_probe_result_defaults():
    result = OnvifProbeResult()
    assert result.ok is False
    assert result.error == ""
    assert result.device_info == {}
    assert result.profiles == []
    assert result.snapshot_uri is None
    assert result.stream_uri is None
    assert result.ptz is False
    assert result.endpoint == ""


def test_probe_result_json_round_trip():
    result = OnvifProbeResult(
        ok=True,
        device_info={"manufacturer": "Acme", "model": "CamX"},
        profiles=[
            {"token": "Profile_1", "name": "Main", "width": 1920, "height": 1080, "encoder": "H264"}
        ],
        snapshot_uri="http://cam/snapshot.jpg",
        stream_uri="rtsp://cam/stream1",
        ptz=True,
        endpoint="http://cam/onvif/device_service",
    )
    data = result.model_dump()
    assert OnvifProbeResult.model_validate(data) == result


# ---------------------------------------------------------------------------
# zeep-object mapping helpers (plain dicts stand in for serialized zeep objects)
# ---------------------------------------------------------------------------


def test_profile_to_dict_maps_encoding_and_resolution():
    from nanovision.cameras.onvif_client import _profile_to_dict

    profile = {
        "Token": "Profile_1",
        "Name": "Main Stream",
        "VideoEncoderConfiguration": {
            "Resolution": {"Width": 1920, "Height": 1080},
            "Encoding": 2,  # tt:VideoEncoding H264
        },
    }
    assert _profile_to_dict(profile) == {
        "token": "Profile_1",
        "name": "Main Stream",
        "width": 1920,
        "height": 1080,
        "encoder": "H264",
    }


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [(0, "JPEG"), (1, "MPEG4"), (2, "H264"), (6, "H265"), ("H265", "H265"), (None, ""), (99, "99")],
)
def test_profile_to_dict_encoding_variants(encoding, expected):
    from nanovision.cameras.onvif_client import _profile_to_dict

    profile = {"Token": "t", "Name": "n", "VideoEncoderConfiguration": {"Encoding": encoding}}
    assert _profile_to_dict(profile)["encoder"] == expected


def test_profile_to_dict_survives_missing_fields():
    from nanovision.cameras.onvif_client import _profile_to_dict

    assert _profile_to_dict({}) == {"token": "", "name": "", "width": 0, "height": 0, "encoder": ""}


def test_extract_uri():
    from nanovision.cameras.onvif_client import _extract_uri

    assert _extract_uri({"Uri": "rtsp://cam/stream1"}) == "rtsp://cam/stream1"
    assert _extract_uri({}) is None
    assert _extract_uri({"Uri": ""}) is None


# ---------------------------------------------------------------------------
# probe_onvif happy path with a mocked ONVIFCamera (no network)
# ---------------------------------------------------------------------------

# Shared sink recording every (op -> list of params) service call.
service_calls: dict = {}


class _FakeService:
    """Stands in for onvif.client.ONVIFService; answers with canned payloads.

    A canned ``Exception`` instance raises instead (per-service failure
    injection for the probe-robustness tests).
    """

    def __init__(self, responses: dict):
        self._responses = responses

    def __getattr__(self, name):
        async def call(params=None):
            service_calls.setdefault(name, []).append(params)
            response = self._responses.get(name)
            if isinstance(response, BaseException):
                raise response
            return response  # ops without canned data return None

        return call


class _FakeCamera:
    instances: list[_FakeCamera] = []
    ptz_error: Exception | None = None
    profiles_payload: list | dict | None = None

    def __init__(self, host, port, user, passwd, no_cache=False, **kwargs):
        self.host = host
        self.port = port
        self.user = user
        self.passwd = passwd
        self.closed = False
        _FakeCamera.instances.append(self)

    async def update_xaddrs(self):
        return None

    async def create_devicemgmt_service(self):
        return _FakeService(
            {
                "GetDeviceInformation": {
                    "Manufacturer": "Acme",
                    "Model": "CamX",
                    "FirmwareVersion": "1.2.3",
                    "SerialNumber": "SN-001",
                    "HardwareId": "HW-9",
                }
            }
        )

    async def create_media_service(self):
        profiles = _FakeCamera.profiles_payload
        if profiles is None:
            profiles = [
                {
                    "Token": "Profile_1",
                    "Name": "Main",
                    "VideoEncoderConfiguration": {
                        "Resolution": {"Width": 1920, "Height": 1080},
                        "Encoding": 2,
                    },
                }
            ]
        return _FakeService(
            {
                "GetProfiles": profiles,
                "GetStreamUri": {"Uri": "rtsp://192.168.1.64:554/Streaming/Channels/101"},
                "GetSnapshotUri": {"Uri": "http://192.168.1.64/onvif-http/snapshot?Profile=1"},
            }
        )

    async def create_ptz_service(self):
        if _FakeCamera.ptz_error is not None:
            raise _FakeCamera.ptz_error
        return _FakeService({})

    async def close(self):
        self.closed = True


@pytest.fixture()
def fake_camera(monkeypatch):
    """Replace ``onvif.ONVIFCamera`` with the fake (probe/OnvifClient import lazily)."""
    service_calls.clear()
    _FakeCamera.instances = []
    _FakeCamera.ptz_error = None
    _FakeCamera.profiles_payload = None
    monkeypatch.setattr("onvif.ONVIFCamera", _FakeCamera)
    return _FakeCamera


async def test_probe_onvif_happy_path_maps_everything(fake_camera):
    result = await probe_onvif("http://192.168.1.64/onvif/device_service", "admin", "secret")

    assert result.ok is True
    assert result.error == ""
    assert result.device_info == {
        "manufacturer": "Acme",
        "model": "CamX",
        "firmware_version": "1.2.3",
        "serial_number": "SN-001",
        "hardware_id": "HW-9",
    }
    assert result.profiles == [
        {"token": "Profile_1", "name": "Main", "width": 1920, "height": 1080, "encoder": "H264"}
    ]
    # Credentials are embedded into the camera-provided URIs.
    assert result.stream_uri == "rtsp://admin:secret@192.168.1.64:554/Streaming/Channels/101"
    assert result.snapshot_uri == "http://admin:secret@192.168.1.64/onvif-http/snapshot?Profile=1"
    assert result.ptz is True
    assert result.endpoint == "http://192.168.1.64/onvif/device_service"
    # The camera client was torn down afterwards.
    assert _FakeCamera.instances and _FakeCamera.instances[0].closed
    assert _FakeCamera.instances[0].user == "admin"


async def test_probe_onvif_without_ptz_service_still_succeeds(fake_camera):
    _FakeCamera.ptz_error = RuntimeError("no ptz xaddr")
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")
    assert result.ok is True
    assert result.ptz is False


async def test_probe_onvif_handles_single_profile_object(fake_camera):
    _FakeCamera.profiles_payload = {
        "Token": "Profile_9",
        "Name": "Only",
        "VideoEncoderConfiguration": {"Resolution": {"Width": 640, "Height": 480}, "Encoding": 0},
    }
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")
    assert result.ok is True
    assert [p["token"] for p in result.profiles] == ["Profile_9"]
    assert result.profiles[0]["encoder"] == "JPEG"


async def test_probe_onvif_missing_uri_fields_tolerated(fake_camera):
    _FakeCamera.profiles_payload = []  # no profiles -> no stream/snapshot calls
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")
    assert result.ok is True
    assert result.profiles == []
    assert result.stream_uri is None
    assert result.snapshot_uri is None
    # Anonymous access must reach the library as "" — None crashes its wsse token.
    assert _FakeCamera.instances[0].user == ""
    assert _FakeCamera.instances[0].passwd == ""


# ---------------------------------------------------------------------------
# OnvifClient with mocked ONVIFCamera
# ---------------------------------------------------------------------------


async def test_onvif_client_stream_and_snapshot_uris(fake_camera):
    from nanovision.cameras.onvif_client import OnvifClient
    from nanovision.models import OnvifConfig

    cfg = OnvifConfig(
        endpoint="http://192.168.1.64/onvif/device_service", username="u", password="p"
    )
    client = OnvifClient(cfg)

    stream_uri = await client.get_stream_uri()
    assert stream_uri == "rtsp://u:p@192.168.1.64:554/Streaming/Channels/101"

    snapshot_uri = await client.get_snapshot_uri()
    assert snapshot_uri == "http://u:p@192.168.1.64/onvif-http/snapshot?Profile=1"

    client.close()
    await asyncio.sleep(0)  # let the scheduled close task run
    assert _FakeCamera.instances[0].closed


async def test_onvif_client_ptz_calls_and_speed_clamping(fake_camera):
    from nanovision.cameras.onvif_client import OnvifClient
    from nanovision.models import OnvifConfig

    cfg = OnvifConfig(endpoint="http://192.168.1.64/onvif/device_service")
    client = OnvifClient(cfg)

    await client.ptz_continuous(2.0, -2.0, 0.25)
    await client.ptz_stop()
    await client.ptz_goto_preset("3")

    assert [p["ProfileToken"] for p in service_calls["ContinuousMove"]] == ["Profile_1"]
    velocity = service_calls["ContinuousMove"][0]["Velocity"]
    assert velocity == {"PanTilt": {"x": 1.0, "y": -1.0}, "Zoom": {"x": 0.25}}
    assert "Duration" not in service_calls["ContinuousMove"][0]  # stop is explicit
    assert service_calls["Stop"] == [{"ProfileToken": "Profile_1"}]
    assert service_calls["GotoPreset"] == [{"ProfileToken": "Profile_1", "PresetToken": "3"}]

    await client.aclose()
    assert _FakeCamera.instances[0].closed


async def test_onvif_client_ptz_without_service_raises(fake_camera):
    from nanovision.cameras.onvif_client import OnvifClient
    from nanovision.models import OnvifConfig

    _FakeCamera.ptz_error = RuntimeError("no ptz")
    client = OnvifClient(OnvifConfig(endpoint="http://192.168.1.64/onvif/device_service"))
    with pytest.raises(RuntimeError, match="PTZ"):
        await client.ptz_continuous(0.1, 0.0, 0.0)
    await client.aclose()


async def test_onvif_client_respects_configured_profile_token(fake_camera):
    from nanovision.cameras.onvif_client import OnvifClient
    from nanovision.models import OnvifConfig

    cfg = OnvifConfig(
        endpoint="http://192.168.1.64/onvif/device_service", profile_token="Profile_2"
    )
    client = OnvifClient(cfg)
    await client.get_stream_uri()
    assert [p["ProfileToken"] for p in service_calls["GetStreamUri"]] == ["Profile_2"]
    await client.aclose()


# ---------------------------------------------------------------------------
# probe_onvif error paths (no camera needed)
# ---------------------------------------------------------------------------


async def test_probe_invalid_endpoint_reports_error_without_network():
    started = time.monotonic()
    result = await probe_onvif("not a url", timeout=2.0)
    elapsed = time.monotonic() - started

    assert result.ok is False
    assert result.error != ""
    assert result.endpoint == "not a url"
    assert result.device_info == {}
    assert elapsed < 1.0  # rejected locally, no network attempt


async def test_probe_connection_refused_fails_gracefully():
    # 127.0.0.1:1 refuses connections quickly. The probe's wait_for guard
    # caps the attempt so a slow/hanging connect can never stall the test.
    started = time.monotonic()
    result = await probe_onvif("http://127.0.0.1:1/onvif/device_service", timeout=1.0)
    elapsed = time.monotonic() - started

    assert result.ok is False
    assert result.error != ""
    assert result.endpoint == "http://127.0.0.1:1/onvif/device_service"
    assert result.ptz is False
    assert elapsed < 3.0  # guarded by prod-code asyncio.wait_for


async def test_probe_bogus_host_times_out_quickly():
    # RFC 5737 documentation address that will not answer; the wait_for guard
    # must convert the hang into a graceful error within the given timeout.
    started = time.monotonic()
    result = await probe_onvif("http://192.0.2.123/onvif/device_service", timeout=0.3)
    elapsed = time.monotonic() - started

    assert result.ok is False
    assert "timed out" in result.error.lower()
    assert elapsed < 3.0


# ---------------------------------------------------------------------------
# probe robustness: per-service failure isolation (injected failures)
# ---------------------------------------------------------------------------


class _FailingCamera(_FakeCamera):
    """_FakeCamera variant with per-service failure injection."""

    device_info_failure: Exception | None = None
    media_create_failure: Exception | None = None
    media_failures: dict = {}

    async def create_devicemgmt_service(self):
        if _FailingCamera.device_info_failure is not None:
            return _FakeService({"GetDeviceInformation": _FailingCamera.device_info_failure})
        return await super().create_devicemgmt_service()

    async def create_media_service(self):
        if _FailingCamera.media_create_failure is not None:
            raise _FailingCamera.media_create_failure
        profiles = _FakeCamera.profiles_payload
        if profiles is None:
            profiles = [
                {
                    "Token": "Profile_1",
                    "Name": "Main",
                    "VideoEncoderConfiguration": {
                        "Resolution": {"Width": 1920, "Height": 1080},
                        "Encoding": 2,
                    },
                }
            ]
        responses = {
            "GetProfiles": profiles,
            "GetStreamUri": {"Uri": "rtsp://192.168.1.64:554/Streaming/Channels/101"},
            "GetSnapshotUri": {"Uri": "http://192.168.1.64/onvif-http/snapshot?Profile=1"},
        }
        responses.update(_FailingCamera.media_failures)
        return _FakeService(responses)


@pytest.fixture()
def failing_camera(monkeypatch):
    service_calls.clear()
    _FakeCamera.instances = []
    _FakeCamera.ptz_error = None
    _FakeCamera.profiles_payload = None
    _FailingCamera.device_info_failure = None
    _FailingCamera.media_create_failure = None
    _FailingCamera.media_failures = {}
    monkeypatch.setattr("onvif.ONVIFCamera", _FailingCamera)
    return _FailingCamera


async def test_probe_snapshot_failure_keeps_stream_uri(failing_camera):
    _FailingCamera.media_failures = {"GetSnapshotUri": RuntimeError("snapshot endpoint broken")}
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")

    assert result.ok is True
    assert result.stream_uri == "rtsp://192.168.1.64:554/Streaming/Channels/101"
    assert result.snapshot_uri is None
    assert result.profiles  # unaffected service
    assert result.ptz is True


async def test_probe_stream_failure_keeps_snapshot_uri(failing_camera):
    _FailingCamera.media_failures = {"GetStreamUri": RuntimeError("stream endpoint broken")}
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")

    assert result.ok is True
    assert result.stream_uri is None
    assert result.snapshot_uri == "http://192.168.1.64/onvif-http/snapshot?Profile=1"


async def test_probe_profiles_failure_reports_ok_with_empty_profiles(failing_camera):
    _FailingCamera.media_failures = {"GetProfiles": RuntimeError("profiles boom")}
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")

    assert result.ok is True
    assert result.profiles == []
    assert result.stream_uri is None  # no profile token to ask with
    assert result.snapshot_uri is None


async def test_probe_device_info_failure_does_not_fail_probe(failing_camera):
    _FailingCamera.device_info_failure = RuntimeError("device info refused")
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")

    assert result.ok is True
    # device_info degrades to the all-empty shape (no exception escapes).
    assert result.device_info == {
        "manufacturer": "",
        "model": "",
        "firmware_version": "",
        "serial_number": "",
        "hardware_id": "",
    }
    assert result.profiles  # media extraction unaffected


async def test_probe_media_service_create_failure_does_not_fail_probe(failing_camera):
    _FailingCamera.media_create_failure = RuntimeError("no media xaddr")
    result = await probe_onvif("http://192.168.1.64/onvif/device_service")

    assert result.ok is True
    assert result.profiles == []
    assert result.stream_uri is None
    assert result.snapshot_uri is None
    assert result.ptz is True  # PTZ independent of media


# ---------------------------------------------------------------------------
# credentials: None never reaches the library; helper normalizes once
# ---------------------------------------------------------------------------


async def test_probe_anonymous_none_credentials_normalized(fake_camera):
    result = await probe_onvif("http://192.168.1.64/onvif/device_service", None, None)

    assert result.ok is True
    assert _FakeCamera.instances[0].user == ""
    assert _FakeCamera.instances[0].passwd == ""
    assert result.stream_uri == "rtsp://192.168.1.64:554/Streaming/Channels/101"


def test_normalize_credentials_matrix():
    from nanovision.cameras.onvif_client import normalize_credentials

    assert normalize_credentials(None, None) == ("", "")
    assert normalize_credentials("admin", "p@ss") == ("admin", "p@ss")
    assert normalize_credentials(123, True) == ("123", "True")


async def test_probe_special_char_credentials_quoted_into_uris(fake_camera):
    result = await probe_onvif("http://192.168.1.64/onvif/device_service", "adm@in:x", "p@ss/w:1")

    assert result.ok is True
    assert (
        result.stream_uri
        == "rtsp://adm%40in%3Ax:p%40ss%2Fw%3A1@192.168.1.64:554/Streaming/Channels/101"
    )
    assert result.snapshot_uri.startswith("http://adm%40in%3Ax:p%40ss%2Fw%3A1@")


# ---------------------------------------------------------------------------
# build_camera: custom device-service path honored via xaddr override
# ---------------------------------------------------------------------------


async def test_build_camera_sets_device_xaddr_for_custom_path(fake_camera):
    from nanovision.cameras.onvif_client import OnvifClient, build_camera
    from nanovision.models import OnvifConfig

    camera = build_camera("http://[fe80::1]:5000/custom/onvif", None, None)
    assert camera.device_xaddr == "http://[fe80::1]:5000/custom/onvif"
    await camera.close()

    # OnvifClient._ensure_camera must pass the override through as well.
    client = OnvifClient(OnvifConfig(endpoint="http://192.168.1.64:8080/my/device"))
    await client.get_stream_uri()
    assert _FakeCamera.instances[-1].device_xaddr == "http://192.168.1.64:8080/my/device"
    await client.aclose()


async def test_build_camera_default_path_has_no_override(fake_camera):
    from nanovision.cameras.onvif_client import OnvifClient, build_camera
    from nanovision.models import OnvifConfig

    camera = build_camera("http://1.2.3.4/onvif/device_service", "u", "p")
    assert camera.device_xaddr == ""  # library default xaddr selection untouched

    client = OnvifClient(OnvifConfig(endpoint="http://192.168.1.64/onvif/device_service"))
    await client.get_stream_uri()
    assert _FakeCamera.instances[0].device_xaddr == ""
    await client.aclose()


# ---------------------------------------------------------------------------
# probe against a minimal SOAP server (real onvif library, localhost HTTP)
# ---------------------------------------------------------------------------

pytest.importorskip("onvif")

NS_DEVICE = "http://www.onvif.org/ver10/device/wsdl"
NS_MEDIA = "http://www.onvif.org/ver10/media/wsdl"

_SOAP_ENVELOPE = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
    "<s:Body>{body}</s:Body></s:Envelope>"
)


def _soap_response(xaddr_base: str) -> dict[str, str]:
    """Minimal SOAP bodies for the ops the probe issues, keyed by op name."""
    return {
        "GetServices": (
            f'<d:GetServicesResponse xmlns:d="{NS_DEVICE}" '
            'xmlns:tt="http://www.onvif.org/ver10/schema">'
            f"<d:Service><d:Namespace>{NS_DEVICE}</d:Namespace><d:XAddr>{xaddr_base}</d:XAddr>"
            "<tt:Version><tt:Major>2</tt:Major><tt:Minor>0</tt:Minor></tt:Version></d:Service>"
            f"<d:Service><d:Namespace>{NS_MEDIA}</d:Namespace><d:XAddr>{xaddr_base}</d:XAddr>"
            "<tt:Version><tt:Major>2</tt:Major><tt:Minor>0</tt:Minor></tt:Version></d:Service>"
            "</d:GetServicesResponse>"
        ),
        "GetCapabilities": (
            f'<tds:GetCapabilitiesResponse xmlns:tds="{NS_DEVICE}" '
            'xmlns:tt="http://www.onvif.org/ver10/schema">'
            f"<tds:Capabilities><tt:Device><tt:XAddr>{xaddr_base}</tt:XAddr></tt:Device>"
            f"<tt:Media><tt:XAddr>{xaddr_base}</tt:XAddr></tt:Media>"
            "</tds:Capabilities></tds:GetCapabilitiesResponse>"
        ),
        "GetDeviceInformation": (
            f'<tds:GetDeviceInformationResponse xmlns:tds="{NS_DEVICE}">'
            "<tds:Manufacturer>Acme</tds:Manufacturer><tds:Model>CamX</tds:Model>"
            "<tds:FirmwareVersion>1.0</tds:FirmwareVersion>"
            "<tds:SerialNumber>SN1</tds:SerialNumber>"
            "<tds:HardwareId>HW1</tds:HardwareId></tds:GetDeviceInformationResponse>"
        ),
        "GetProfiles": (
            f'<trt:GetProfilesResponse xmlns:trt="{NS_MEDIA}" '
            'xmlns:tt="http://www.onvif.org/ver10/schema">'
            '<trt:Profiles token="Profile_1" fixed="true"><tt:Name>Main</tt:Name>'
            "<tt:VideoEncoderConfiguration><tt:Name>enc</tt:Name><tt:Encoding>H264</tt:Encoding>"
            "<tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height></tt:Resolution>"
            "</tt:VideoEncoderConfiguration></trt:Profiles></trt:GetProfilesResponse>"
        ),
        "GetStreamUri": (
            f'<trt:GetStreamUriResponse xmlns:trt="{NS_MEDIA}" '
            'xmlns:tt="http://www.onvif.org/ver10/schema">'
            "<trt:MediaUri><tt:Uri>rtsp://192.168.1.64:554/live</tt:Uri>"
            "<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>"
            "<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>"
            "<tt:Timeout>PT60S</tt:Timeout></trt:MediaUri></trt:GetStreamUriResponse>"
        ),
        "GetSnapshotUri": (
            f'<trt:GetSnapshotUriResponse xmlns:trt="{NS_MEDIA}" '
            'xmlns:tt="http://www.onvif.org/ver10/schema">'
            "<trt:MediaUri><tt:Uri>http://192.168.1.64/onvif-http/snapshot</tt:Uri>"
            "<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>"
            "<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>"
            "<tt:Timeout>PT60S</tt:Timeout></trt:MediaUri></trt:GetSnapshotUriResponse>"
        ),
    }


class _SoapHandler(BaseHTTPRequestHandler):
    """Answers ONVIF ops on a configurable path; 404s anything else."""

    valid_path = "/onvif/device_service"
    requests: list[str] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = self.rfile.read(length).decode("utf-8", errors="replace")
        _SoapHandler.requests.append(self.path)
        if self.path != _SoapHandler.valid_path:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        op = "Unknown"
        for name in _soap_response(""):
            if f":{name}" in payload:
                op = name
                break
        base = f"http://127.0.0.1:{self.server.server_address[1]}{_SoapHandler.valid_path}"
        body = _SOAP_ENVELOPE.format(body=_soap_response(base)[op]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/soap+xml; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence test output
        pass


@pytest.fixture()
def soap_server():
    """Run the fake device on an ephemeral port; yields (port, valid_path)."""
    _SoapHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SoapHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], _SoapHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def test_probe_custom_device_service_path_end_to_end(soap_server):
    """A camera serving /custom/onvif is probed there and the endpoint reports it."""
    port, handler = soap_server
    handler.valid_path = "/custom/onvif"
    endpoint = f"http://127.0.0.1:{port}/custom/onvif"

    result = await probe_onvif(endpoint, "admin", "secret", timeout=6.0)

    assert result.ok is True, result.error
    assert result.endpoint == endpoint  # the endpoint that actually worked
    assert result.device_info["manufacturer"] == "Acme"
    assert result.profiles == [
        {"token": "Profile_1", "name": "Main", "width": 1920, "height": 1080, "encoder": "H264"}
    ]
    assert result.stream_uri == "rtsp://admin:secret@192.168.1.64:554/live"
    assert result.snapshot_uri == "http://admin:secret@192.168.1.64/onvif-http/snapshot"
    assert result.ptz is False  # no PTZ service advertised -> probe still succeeds
    assert set(handler.requests) == {"/custom/onvif"}, "default path must never be hit"


async def test_probe_custom_path_falls_back_to_default_device_service(soap_server):
    """A 404 on the custom path retries /onvif/device_service and reports it."""
    port, handler = soap_server
    handler.valid_path = "/onvif/device_service"
    endpoint = f"http://127.0.0.1:{port}/custom/onvif"

    result = await probe_onvif(endpoint, timeout=6.0)

    assert result.ok is True, result.error
    assert result.endpoint == f"http://127.0.0.1:{port}/onvif/device_service"
    assert result.device_info["model"] == "CamX"


async def test_probe_standard_path_fake_server(soap_server):
    port, handler = soap_server
    handler.valid_path = "/onvif/device_service"
    endpoint = f"http://127.0.0.1:{port}/onvif/device_service"

    result = await probe_onvif(endpoint, timeout=6.0)

    assert result.ok is True, result.error
    assert result.endpoint == endpoint
    assert result.stream_uri == "rtsp://192.168.1.64:554/live"
