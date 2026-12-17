"""Unit tests for ``OnvifClient.ptz_get_presets`` (PTZ ``GetPresets`` mapping).

Offline: ``onvif.ONVIFCamera`` is replaced by a fake double (same layering as
``test_onvif_client_parsing.py``). The fake PTZ service answers ``GetPresets``
with canned payloads; plain dicts stand in for serialized zeep objects. Real
devices reach this mapping through zeep's unwrapped response (a list of
``tt:Preset`` objects, or a single object when the device reports one), which
is exactly what the canned payloads emulate.
"""

from __future__ import annotations

import asyncio

import pytest

from nanovision.cameras.onvif_client import OnvifClient
from nanovision.models import OnvifConfig

_ENDPOINT = "http://192.168.1.64/onvif/device_service"


class _FakeService:
    """Canned-response stand-in for the zeep ONVIFService.

    A canned ``BaseException`` instance raises instead (failure injection).
    Ops record their ``params`` so tests can assert the profile token used.
    """

    def __init__(self, responses: dict):
        self.responses = responses
        self.calls: dict[str, list] = {}

    def __getattr__(self, name):
        async def call(params=None):
            self.calls.setdefault(name, []).append(params)
            response = self.responses.get(name)
            if isinstance(response, BaseException):
                raise response
            return response

        return call


class _FakeCamera:
    instances: list[_FakeCamera] = []
    ptz_error: Exception | None = None
    presets_payload: object = None  # None -> default two-preset payload

    def __init__(self, host, port, user, passwd, no_cache=False, **kwargs):
        self.host = host
        self.user = user
        self.passwd = passwd
        self.closed = False
        _FakeCamera.instances.append(self)

    async def update_xaddrs(self):
        return None

    async def create_media_service(self):
        return _FakeService(
            {
                "GetProfiles": [
                    {
                        "Token": "Profile_1",
                        "Name": "Main",
                        "VideoEncoderConfiguration": {
                            "Resolution": {"Width": 1920, "Height": 1080},
                            "Encoding": 2,
                        },
                    }
                ],
            }
        )

    async def create_ptz_service(self):
        if _FakeCamera.ptz_error is not None:
            raise _FakeCamera.ptz_error
        presets = _FakeCamera.presets_payload
        if presets is None:
            presets = [{"token": "1", "Name": "Home"}, {"token": "2", "Name": "Gate"}]
        return _FakeService({"GetPresets": presets})

    async def close(self):
        self.closed = True


@pytest.fixture()
def fake_camera(monkeypatch):
    _FakeCamera.instances = []
    _FakeCamera.ptz_error = None
    _FakeCamera.presets_payload = None
    monkeypatch.setattr("onvif.ONVIFCamera", _FakeCamera)
    return _FakeCamera


def _client(**cfg_overrides) -> OnvifClient:
    return OnvifClient(OnvifConfig(endpoint=_ENDPOINT, **cfg_overrides))


async def test_ptz_get_presets_happy_path_maps_token_and_name(fake_camera):
    client = _client()
    presets = await client.ptz_get_presets()

    assert presets == [{"token": "1", "name": "Home"}, {"token": "2", "name": "Gate"}]
    # Resolved via the default (first) media profile.
    ptz = await client._ensure_ptz()
    assert ptz.calls["GetPresets"] == [{"ProfileToken": "Profile_1"}]

    await client.aclose()
    assert _FakeCamera.instances[0].closed


async def test_ptz_get_presets_single_object_response(fake_camera):
    # Devices reporting exactly one preset can surface as a bare object.
    _FakeCamera.presets_payload = {"token": "7", "Name": "Dock"}
    client = _client()
    assert await client.ptz_get_presets() == [{"token": "7", "name": "Dock"}]
    await client.aclose()


async def test_ptz_get_presets_empty_list(fake_camera):
    _FakeCamera.presets_payload = []
    client = _client()
    assert await client.ptz_get_presets() == []
    await client.aclose()


async def test_ptz_get_presets_none_response_yields_empty(fake_camera):
    _FakeCamera.presets_payload = None
    # Force the "no canned data" path: ops without a canned entry return None.
    client = _client()
    ptz = await client._ensure_ptz()
    ptz.responses.pop("GetPresets")
    assert await client.ptz_get_presets() == []
    await client.aclose()


async def test_ptz_get_presets_tokenless_entries_skipped_and_blank_names(fake_camera):
    _FakeCamera.presets_payload = [
        {"token": "3", "Name": "Entrance"},
        {"Name": "no token at all"},
        {"token": "4"},  # missing Name -> ""
    ]
    client = _client()
    assert await client.ptz_get_presets() == [
        {"token": "3", "name": "Entrance"},
        {"token": "4", "name": ""},
    ]
    await client.aclose()


async def test_ptz_get_presets_uppercase_token_attribute(fake_camera):
    # zeep keys XML attributes as declared ("token") but some payloads carry
    # the "Token" variant; both must map.
    _FakeCamera.presets_payload = [{"Token": "9", "Name": "North"}]
    client = _client()
    assert await client.ptz_get_presets() == [{"token": "9", "name": "North"}]
    await client.aclose()


async def test_ptz_get_presets_device_failure_raises(fake_camera):
    _FakeCamera.presets_payload = RuntimeError("device exploded")
    client = _client()
    with pytest.raises(RuntimeError, match="device exploded"):
        await client.ptz_get_presets()
    await client.aclose()


async def test_ptz_get_presets_without_ptz_service_raises(fake_camera):
    _FakeCamera.ptz_error = RuntimeError("no ptz xaddr")
    client = _client()
    with pytest.raises(RuntimeError, match="PTZ"):
        await client.ptz_get_presets()
    await client.aclose()


async def test_ptz_get_presets_respects_configured_profile_token(fake_camera):
    client = _client(profile_token="Profile_2")
    await client.ptz_get_presets()
    ptz = await client._ensure_ptz()
    assert ptz.calls["GetPresets"] == [{"ProfileToken": "Profile_2"}]
    await client.aclose()


async def test_ptz_get_presets_presets_are_plain_dicts(fake_camera):
    """Entries are plain str-keyed dicts (JSON-safe for the API payload)."""
    client = _client()
    presets = await client.ptz_get_presets()
    for entry in presets:
        assert type(entry) is dict
        assert all(isinstance(v, str) for v in entry.values())
    await asyncio.sleep(0)
    await client.aclose()
