"""Unit tests for the ONVIF Profile G client (offline fakes, no real network)."""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from nanovision.cameras import nvr_client
from nanovision.cameras.nvr_client import (
    REPLAY_SERVICE_NS,
    SEARCH_SERVICE_NS,
    NvrClient,
    NvrClientConfig,
    NvrDependencyError,
    NvrDeviceError,
    NvrNotConfiguredError,
    NvrProbeResult,
    NvrRecording,
    NvrUnsupportedError,
    NvrValidationError,
    empty_recordings_info,
    probe_nvr,
    redact_uri,
    resolve_client_config,
    scrub_text,
    validate_nvr_endpoint,
    validate_transport,
    validate_vendor,
)

ENDPOINT = "http://192.168.1.10/onvif/device_service"


def _unix(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=UTC).timestamp()


def _rec(
    token: str,
    start: str | None,
    end: str | None,
    name: str = "",
    source_id: str = "",
) -> dict:
    info: dict = {
        "RecordingToken": token,
        "Source": {"SourceId": source_id or f"src-{token}", "Name": name or f"Camera {token}"},
        "RecordingStatus": "Recording",
        "Content": "content",
    }
    if start is not None:
        info["EarliestRecording"] = start
    if end is not None:
        info["LatestRecording"] = end
    return info


class FakeService:
    """Async fake ONVIF service: ``__getattr__`` returns operation callables."""

    def __init__(self, handlers: dict | None = None) -> None:
        self.handlers = dict(handlers or {})
        self.calls: list[tuple[str, object]] = []

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)

        async def _call(params=None):
            self.calls.append((name, params))
            if name not in self.handlers:
                if name == "EndSearch":
                    return None
                raise RuntimeError(f"unexpected ONVIF call {name}")
            handler = self.handlers[name]
            if isinstance(handler, BaseException):
                raise handler
            if callable(handler):
                result = handler(params)
                if inspect.isawaitable(result):
                    result = await result
                return result
            return handler

        return _call


class FakeCamera:
    """Fake ``onvif.ONVIFCamera`` with Profile G services."""

    def __init__(
        self,
        endpoint: str,
        username: str,
        password: str,
        *,
        device_info: dict | None = None,
        search: dict | None = None,
        replay: dict | None = None,
        search_error: BaseException | None = None,
        replay_error: BaseException | None = None,
        xaddrs: dict | None = None,
        get_caps=None,
    ) -> None:
        self.endpoint = endpoint
        self.username = username
        self.password = password
        self.closed = False
        self.device_info = device_info or {
            "Manufacturer": "NanoVision",
            "Model": "SimCam-1",
            "FirmwareVersion": "1.0",
            "SerialNumber": "SN1",
            "HardwareId": "sim",
        }
        self.devicemgmt = FakeService({"GetDeviceInformation": self.device_info})
        self.search_calls = search if search is not None else {}
        self.replay_calls = replay if replay is not None else {}
        self.search_error = search_error
        self.replay_error = replay_error
        self.search_service = FakeService(self.search_calls)
        self.replay_service = FakeService(self.replay_calls)
        self.xaddrs = (
            dict(xaddrs)
            if xaddrs is not None
            else {
                SEARCH_SERVICE_NS: "http://192.168.1.10/onvif/search_service",
                REPLAY_SERVICE_NS: "http://192.168.1.10/onvif/replay_service",
            }
        )
        if get_caps is not None:
            self.get_capabilities = get_caps

    async def update_xaddrs(self) -> None:
        return None

    async def create_devicemgmt_service(self):
        return self.devicemgmt

    async def create_search_service(self):
        if self.search_error is not None:
            raise self.search_error
        if SEARCH_SERVICE_NS not in self.xaddrs:
            raise RuntimeError(
                f"Device doesn`t support service: search with namespace {SEARCH_SERVICE_NS}"
            )
        return self.search_service

    async def create_replay_service(self):
        if self.replay_error is not None:
            raise self.replay_error
        if REPLAY_SERVICE_NS not in self.xaddrs:
            raise RuntimeError(
                f"Device doesn`t support service: replay with namespace {REPLAY_SERVICE_NS}"
            )
        return self.replay_service

    async def close(self) -> None:
        self.closed = True


@pytest.fixture()
def fake_build(monkeypatch):
    """Patch build_camera + dependency check; exposes created calls/factory."""
    created: list[dict] = []
    state: dict = {"factory": None, "errors": [], "last": None}

    def _build(endpoint, username, password):
        created.append({"endpoint": endpoint, "username": username, "password": password})
        if state["errors"]:
            exc = state["errors"].pop(0)
            if exc is not None:
                raise exc
        factory = state["factory"] or (lambda ep, u, p: FakeCamera(ep, u, p))
        camera = factory(endpoint, username, password)
        state["last"] = camera
        return camera

    monkeypatch.setattr(nvr_client, "build_camera", _build)
    monkeypatch.setattr(nvr_client, "onvif_available", lambda: True)
    return SimpleNamespace(created=created, state=state)


def _cfg(**overrides) -> NvrClientConfig:
    values = {
        "endpoint": ENDPOINT,
        "username": "admin",
        "password": "sekret",
        "vendor": "auto",
        "timeout": 2.0,
    }
    values.update(overrides)
    return NvrClientConfig(**values)


# ---------------------------------------------------------------------------
# Validation + config resolution
# ---------------------------------------------------------------------------


def test_validate_vendor_transport_endpoint():
    assert validate_vendor("auto") == "auto"
    assert validate_vendor(" HIKVISION ") == "hikvision"
    assert validate_vendor(None) == "auto"
    with pytest.raises(ValueError):
        validate_vendor("unknown")
    with pytest.raises(ValueError):
        validate_vendor(5)

    assert validate_transport("tcp") == "tcp"
    assert validate_transport(" UDP ") == "udp"
    assert validate_transport(None) == "tcp"
    with pytest.raises(ValueError):
        validate_transport("quic")

    assert validate_nvr_endpoint(" http://cam/onvif/device_service ") == (
        "http://cam/onvif/device_service"
    )
    assert validate_nvr_endpoint("") == ""
    assert validate_nvr_endpoint(None) == ""
    with pytest.raises(ValueError):
        validate_nvr_endpoint("", allow_empty=False)
    with pytest.raises(ValueError):
        validate_nvr_endpoint("ftp://cam/onvif/device_service")
    with pytest.raises(ValueError):
        validate_nvr_endpoint("not a url")
    with pytest.raises(ValueError):
        validate_nvr_endpoint("http://user:pw@cam/onvif/device_service")


def test_resolve_client_config_inherits_camera_onvif():
    camera = SimpleNamespace(
        onvif=SimpleNamespace(
            endpoint="http://192.168.1.20/onvif/device_service",
            username="camuser",
            password="campass",
        )
    )
    cfg = resolve_client_config(camera, {})
    assert cfg.endpoint == "http://192.168.1.20/onvif/device_service"
    assert cfg.username == "camuser"
    assert cfg.password == "campass"
    assert cfg.vendor == "auto"
    assert cfg.transport == "tcp"
    assert cfg.recording_token is None


def test_resolve_client_config_explicit_endpoint_does_not_inherit_credentials():
    camera = SimpleNamespace(
        onvif=SimpleNamespace(
            endpoint="http://192.168.1.20/onvif/device_service",
            username="camuser",
            password="campass",
        )
    )
    cfg = resolve_client_config(
        camera,
        {
            "endpoint": "http://nvr.local/onvif/device_service",
            "username": "",
            "password": "",
            "vendor": "hikvision",
            "channel": " 3 ",
            "recording_token": " tok ",
            "transport": "udp",
            "last_probe": {"vendor_detected": "dahua"},
        },
        timeout=4.0,
    )
    assert cfg.endpoint == "http://nvr.local/onvif/device_service"
    assert cfg.username == ""
    assert cfg.password == ""
    assert cfg.vendor == "hikvision"
    assert cfg.channel == "3"
    assert cfg.recording_token == "tok"
    assert cfg.transport == "udp"
    assert cfg.vendor_detected == "dahua"
    assert cfg.timeout == 4.0


def test_resolve_client_config_username_override_inheritance_rules():
    camera = SimpleNamespace(
        onvif=SimpleNamespace(
            endpoint="http://192.168.1.20/onvif/device_service",
            username="camuser",
            password="campass",
        )
    )
    # Same username as camera -> inherit camera password when stored password blank.
    cfg = resolve_client_config(camera, {"username": "camuser"})
    assert (cfg.username, cfg.password) == ("camuser", "campass")
    # Different username with blank password -> no camera password leak.
    cfg2 = resolve_client_config(camera, {"username": "nvruser"})
    assert (cfg2.username, cfg2.password) == ("nvruser", "")
    # Explicit password override wins.
    cfg3 = resolve_client_config(camera, {"username": "camuser", "password": "newpass"})
    assert (cfg3.username, cfg3.password) == ("camuser", "newpass")
    # Corrupt stored vendor/transport fall back safely.
    cfg4 = resolve_client_config(camera, {"vendor": "bogus", "transport": "bogus"})
    assert (cfg4.vendor, cfg4.transport) == ("auto", "tcp")


def test_effective_vendor_selection():
    assert _cfg(vendor="auto", vendor_detected="axis").effective_vendor() == "axis"
    assert _cfg(vendor="auto").effective_vendor("hikvision") == "hikvision"
    assert _cfg(vendor="auto").effective_vendor() == "generic"
    assert _cfg(vendor="dahua").effective_vendor("axis") == "dahua"
    assert _cfg(vendor="generic").effective_vendor("axis") == "generic"
    assert _cfg(vendor="bogus").effective_vendor("axis") == "axis"


def test_secret_redaction_helpers():
    assert scrub_text("failed rtsp://admin:pw@cam/path password=pw", "pw") == (
        "failed rtsp://***@cam/path password=***"
    )
    assert scrub_text("no secret here", "") == "no secret here"
    assert redact_uri("rtsp://user:pass@cam:554/path?x=1") == "rtsp://cam:554/path?x=1"
    assert redact_uri("http://cam/path") == "http://cam/path"
    assert redact_uri("") == ""


def test_recording_model_to_dict_and_cover():
    rec = NvrRecording(
        recording_token="rec1",
        source_id="src1",
        name="Gate",
        start_ts=_unix("2026-12-14T00:00:00Z"),
        end_ts=_unix("2026-12-14T01:00:00Z"),
        status="Recording",
    )
    data = rec.to_dict()
    assert data["recording_token"] == "rec1"
    assert data["source_id"] == "src1"
    assert data["name"] == "Gate"
    assert data["start_ts"] == "2026-12-14T00:00:00.000Z"
    assert data["end_ts"] == "2026-12-14T01:00:00.000Z"
    assert data["duration_seconds"] == 3600.0
    assert rec.covers(rec.start_ts)
    assert rec.covers(rec.end_ts)
    assert not rec.covers(rec.end_ts + 5)
    open_ended = NvrRecording(recording_token="r", start_ts=None, end_ts=None)
    assert open_ended.to_dict()["duration_seconds"] == 0.0
    assert open_ended.to_dict()["start_ts"] is None
    assert open_ended.covers(123.0)
    assert empty_recordings_info()["available"] is False
    assert NvrProbeResult().capabilities == {"search": False, "replay": False}


# ---------------------------------------------------------------------------
# probe_nvr
# ---------------------------------------------------------------------------


async def test_probe_detects_profile_g_and_recordings(fake_build):
    rec_info = _rec(
        "rec-1",
        "2026-12-14T00:00:00Z",
        "2026-12-14T12:00:00Z",
        name="Gate Cam",
        source_id="src-gate",
    )

    def make(ep, u, p):
        return FakeCamera(
            ep,
            u,
            p,
            device_info={"Manufacturer": "Hikvision", "Model": "DS-2CD"},
            search={
                "FindRecordings": "search-token-1",
                "GetRecordingSearchResults": {
                    "SearchState": "Completed",
                    "RecordingInformation": [rec_info],
                },
            },
            replay={"GetReplayUri": "rtsp://192.168.1.10/Streaming/tracks/101"},
        )

    fake_build.state["factory"] = make
    result = await probe_nvr(_cfg(), timeout=2.0)
    assert result.ok is True
    assert result.error == ""
    assert result.endpoint_used == ENDPOINT
    assert result.device_info["manufacturer"] == "Hikvision"
    assert result.device_info["model"] == "DS-2CD"
    assert result.vendor_detected == "hikvision"
    assert result.vendor == "hikvision"  # auto -> detected
    assert result.capabilities == {"search": True, "replay": True}
    assert result.supported is True
    assert result.recording_token == "rec-1"
    info = result.recordings_info
    assert info["available"] is True
    assert info["count"] == 1
    assert info["recording_token"] == "rec-1"
    assert info["source_id"] == "src-gate"
    assert info["name"] == "Gate Cam"
    assert info["earliest"] == "2026-12-14T00:00:00.000Z"
    assert info["latest"] == "2026-12-14T12:00:00.000Z"
    assert info["status"] == "Recording"
    cam = fake_build.state["last"]
    assert cam.closed is True
    find_call = cam.search_service.calls[0]
    assert find_call[0] == "FindRecordings"
    assert find_call[1]["Scope"] == {}
    assert find_call[1]["KeepAliveTime"] == "PT10S"
    assert find_call[1]["MaxMatches"] == 20
    results_call = next(c for c in cam.search_service.calls if c[0] == "GetRecordingSearchResults")
    assert results_call[1]["SearchToken"] == "search-token-1"
    assert any(c[0] == "EndSearch" for c in cam.search_service.calls)


async def test_probe_keeps_explicit_vendor_and_configured_token(fake_build):
    fake_build.state["factory"] = lambda ep, u, p: FakeCamera(
        ep,
        u,
        p,
        device_info={"Manufacturer": "Hikvision", "Model": "DS-2CD"},
        search={
            "FindRecordings": "tok",
            "GetRecordingSearchResults": {"SearchState": "Completed", "RecordingInformation": []},
            "GetRecordingSummary": {
                "DataFrom": "2026-12-13T00:00:00Z",
                "DataUntil": "2026-12-14T00:00:00Z",
                "NumberRecordings": 2,
            },
        },
    )
    result = await probe_nvr(_cfg(vendor="dahua", recording_token="my-token"))
    assert result.ok is True
    assert result.vendor_detected == "hikvision"
    assert result.vendor == "dahua"
    assert result.recording_token == "my-token"
    assert result.recordings_info["available"] is True
    assert result.recordings_info["count"] == 2
    assert result.recordings_info["earliest"] == "2026-12-13T00:00:00.000Z"
    assert result.recordings_info["latest"] == "2026-12-14T00:00:00.000Z"


async def test_probe_unsupported_device_reports_capabilities_false(fake_build):
    def make(ep, u, p):
        return FakeCamera(
            ep,
            u,
            p,
            xaddrs={"http://www.onvif.org/ver10/device/wsdl": ENDPOINT},
            search_error=RuntimeError("Device doesn`t support service: search"),
            replay_error=RuntimeError("Device doesn`t support service: replay"),
        )

    fake_build.state["factory"] = make
    result = await probe_nvr(_cfg())
    assert result.ok is True
    assert result.capabilities == {"search": False, "replay": False}
    assert result.supported is False
    assert result.recordings_info["available"] is False
    assert result.recording_token is None
    assert fake_build.state["last"].closed is True


async def test_probe_capabilities_extension_fallback(fake_build):
    base_xaddrs = {
        "http://www.onvif.org/ver10/device/wsdl": ENDPOINT,
        "http://www.onvif.org/ver10/media/wsdl": ENDPOINT,
    }

    async def get_caps():
        return {
            "Extension": {
                "Search": {"XAddr": "http://192.168.1.10/onvif/search_service"},
                "Replay": {"XAddr": "http://192.168.1.10/onvif/replay_service"},
            }
        }

    fake_build.state["factory"] = lambda ep, u, p: FakeCamera(
        ep,
        u,
        p,
        xaddrs=base_xaddrs,
        get_caps=get_caps,
        search={
            "FindRecordings": "tok",
            "GetRecordingSearchResults": {"SearchState": "Completed", "RecordingInformation": []},
        },
    )
    result = await probe_nvr(_cfg())
    assert result.ok is True
    assert result.capabilities == {"search": True, "replay": True}
    cam = fake_build.state["last"]
    assert cam.xaddrs[SEARCH_SERVICE_NS] == "http://192.168.1.10/onvif/search_service"
    assert cam.xaddrs[REPLAY_SERVICE_NS] == "http://192.168.1.10/onvif/replay_service"


async def test_probe_empty_endpoint_returns_error_without_connecting(fake_build):
    result = await probe_nvr(_cfg(endpoint=""))
    assert result.ok is False
    assert "not configured" in result.error.lower()
    assert result.supported is False
    assert fake_build.created == []


async def test_probe_missing_dependency_is_reported(monkeypatch):
    monkeypatch.setattr(nvr_client, "onvif_available", lambda: False)
    result = await probe_nvr(_cfg())
    assert result.ok is False
    assert "not installed" in result.error.lower()
    assert result.capabilities == {"search": False, "replay": False}


async def test_probe_connection_failure_scrubs_password(fake_build):
    fake_build.state["errors"] = [RuntimeError("auth failed for sekret/pw")]
    result = await probe_nvr(_cfg(password="sekret/pw"))
    assert result.ok is False
    assert "sekret" not in result.error
    assert "sekret%2Fpw" not in result.error
    assert "could not connect" in result.error
    assert result.supported is False
    assert result.vendor_detected is None
    assert result.endpoint_used == ENDPOINT


async def test_probe_falls_back_to_default_device_service_path(fake_build):
    custom = "http://cam.local:8080/custom/onvif"
    fake_build.state["errors"] = [RuntimeError("custom path failed")]
    fake_build.state["factory"] = lambda ep, u, p: FakeCamera(ep, u, p)
    result = await probe_nvr(_cfg(endpoint=custom))
    assert result.ok is True
    assert result.endpoint_used == "http://cam.local:8080/onvif/device_service"
    assert [c["endpoint"] for c in fake_build.created] == [
        custom,
        "http://cam.local:8080/onvif/device_service",
    ]


async def test_probe_timeout_is_reported(fake_build):
    class SlowCamera(FakeCamera):
        async def update_xaddrs(self):
            await asyncio.sleep(0.5)

    fake_build.state["factory"] = lambda ep, u, p: SlowCamera(ep, u, p)
    result = await probe_nvr(_cfg(timeout=0.15), timeout=0.15)
    assert result.ok is False
    assert "timed out" in result.error.lower() or "did not answer" in result.error.lower()
    assert result.supported is False


async def test_probe_invalid_endpoint_returns_error(fake_build):
    result = await probe_nvr(_cfg(endpoint="ftp://bad/onvif"))
    assert result.ok is False
    assert result.error


# ---------------------------------------------------------------------------
# Recording search
# ---------------------------------------------------------------------------


async def _make_client(fake_build, *, search: dict, replay: dict | None = None, config=None):
    fake_build.state["factory"] = lambda ep, u, p: FakeCamera(
        ep, u, p, search=search, replay=replay or {}
    )
    client = NvrClient(config or _cfg())
    return client


async def test_find_recordings_filters_sorts_and_polls(fake_build):
    rec_a = _rec("a", "2026-12-14T01:00:00Z", "2026-12-14T03:00:00Z")
    rec_b = _rec("b", "2026-12-14T00:00:00Z", "2026-12-14T02:00:00Z")
    rec_out = _rec("out", "2026-12-14T05:00:00Z", "2026-12-14T06:00:00Z")
    pages = [
        {"SearchState": "Searching", "RecordingInformation": [rec_a]},
        {"SearchState": "Completed", "RecordingInformation": [rec_a, rec_b, rec_out]},
    ]
    page_state = {"index": 0}

    def find(_params):
        page_state["index"] = 0
        return "tok"

    def results(_params):
        index = min(page_state["index"], len(pages) - 1)
        page_state["index"] += 1
        return pages[index]

    client = await _make_client(
        fake_build,
        search={
            "FindRecordings": find,
            "GetRecordingSearchResults": results,
            "EndSearch": None,
        },
    )
    try:
        records = await client.find_recordings(
            _unix("2026-12-14T00:30:00Z"), _unix("2026-12-14T02:30:00Z"), limit=10
        )
        assert [r.recording_token for r in records] == ["b", "a"]
        assert records[0].start_ts == _unix("2026-12-14T00:00:00Z")
        assert records[0].end_ts == _unix("2026-12-14T02:00:00Z")
        # Limit slices after filtering/sorting.
        limited = await client.find_recordings(
            _unix("2026-12-14T00:30:00Z"), _unix("2026-12-14T02:30:00Z"), limit=1
        )
        assert [r.recording_token for r in limited] == ["b"]
        # Cover lookup picks the most specific (latest-starting) covering recording.
        covering = await client.find_recording_at(_unix("2026-12-14T01:30:00Z"))
        assert covering is not None and covering.recording_token == "a"
        assert await client.find_recording_at(_unix("2026-12-14T04:00:00Z")) is None
    finally:
        await client.aclose()
    cam = fake_build.state["last"]
    end_calls = [c for c in cam.search_service.calls if c[0] == "EndSearch"]
    assert end_calls and end_calls[-1][1] == {"SearchToken": "tok"}


async def test_recording_track_times_fallback(fake_build):
    info = {
        "RecordingToken": "track-rec",
        "Source": {"SourceId": "s", "Name": "N"},
        "Track": [
            {
                "TrackToken": "v",
                "TrackType": "Video",
                "DataFrom": "2026-12-14T00:00:00Z",
                "DataTo": "2026-12-14T00:30:00Z",
            }
        ],
        "RecordingStatus": "Stopped",
    }
    client = await _make_client(
        fake_build,
        search={
            "FindRecordings": "tok",
            "GetRecordingSearchResults": {
                "SearchState": "Completed",
                "RecordingInformation": [info],
            },
        },
    )
    try:
        records = await client.find_recordings(0, 2e9, limit=5)
        assert len(records) == 1
        rec = records[0]
        assert rec.recording_token == "track-rec"
        assert rec.start_ts == _unix("2026-12-14T00:00:00Z")
        assert rec.end_ts == _unix("2026-12-14T00:30:00Z")
        assert rec.status == "Stopped"
    finally:
        await client.aclose()


async def test_recording_info_response_variants(fake_build):
    info = _rec("r1", "2026-12-14T00:00:00Z", "2026-12-14T01:00:00Z")

    # Wrapped shape (some devices/fakes wrap under RecordingInformation).
    client = await _make_client(
        fake_build,
        search={"GetRecordingInformation": {"RecordingInformation": info}},
    )
    try:
        rec = await client.get_recording_information("r1")
        assert rec is not None and rec.recording_token == "r1"
        assert rec.start_ts == _unix("2026-12-14T00:00:00Z")
    finally:
        await client.aclose()

    # Direct shape.
    client2 = await _make_client(fake_build, search={"GetRecordingInformation": info})
    try:
        rec2 = await client2.get_recording_information("r1")
        assert rec2 is not None and rec2.source_id == "src-r1"
        with pytest.raises(NvrValidationError):
            await client2.get_recording_information("")
    finally:
        await client2.aclose()


async def test_search_errors_are_mapped(fake_build):
    client = await _make_client(
        fake_build,
        search={
            "FindRecordings": "tok",
            "GetRecordingSearchResults": RuntimeError("device fault password=sekret"),
        },
    )
    try:
        with pytest.raises(NvrDeviceError) as excinfo:
            await client.find_recordings(0, 2e9)
        assert "sekret" not in str(excinfo.value)
        assert "recording search results failed" in str(excinfo.value)
    finally:
        await client.aclose()
    # EndSearch faults are ignored.
    client2 = await _make_client(
        fake_build,
        search={
            "FindRecordings": "tok",
            "GetRecordingSearchResults": {"SearchState": "Completed", "RecordingInformation": []},
            "EndSearch": RuntimeError("end search unsupported"),
        },
    )
    try:
        assert await client2.find_recordings(0, 2e9) == []
    finally:
        await client2.aclose()


async def test_missing_search_service_raises_unsupported(fake_build):
    def make(ep, u, p):
        return FakeCamera(
            ep,
            u,
            p,
            xaddrs={"http://www.onvif.org/ver10/device/wsdl": ENDPOINT},
            search_error=RuntimeError("Device doesn`t support service: search"),
        )

    fake_build.state["factory"] = make
    client = NvrClient(_cfg())
    try:
        with pytest.raises(NvrUnsupportedError):
            await client.find_recordings(0, 2e9)
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# Replay URI
# ---------------------------------------------------------------------------


async def test_get_replay_uri_generic_embeds_credentials(fake_build):
    client = await _make_client(
        fake_build,
        search={},
        replay={"GetReplayUri": "rtsp://192.168.1.10:554/replay/rec1"},
        config=_cfg(username="ad min", password="p@ss"),
    )
    try:
        start = _unix("2026-12-14T00:00:00Z")
        end = _unix("2026-12-14T00:05:00Z")
        uri = await client.get_replay_uri("rec1", start, end)
        assert uri == "rtsp://ad%20min:p%40ss@192.168.1.10:554/replay/rec1"
        call = fake_build.state["last"].replay_service.calls[0]
        assert call[0] == "GetReplayUri"
        assert call[1] == {
            "StreamSetup": {
                "Stream": "RTP-Unicast",
                "Transport": {"Protocol": "RTSP"},
            },
            "RecordingToken": "rec1",
        }
        with pytest.raises(NvrValidationError):
            await client.get_replay_uri("", start, end)
    finally:
        await client.aclose()


async def test_get_replay_uri_hikvision_adapter_params(fake_build):
    client = await _make_client(
        fake_build,
        search={},
        replay={"GetReplayUri": {"Uri": "rtsp://192.168.1.10:554/Streaming/tracks/101"}},
        config=_cfg(vendor="hikvision", username="", password=""),
    )
    try:
        start = _unix("2026-12-15T01:02:03Z")
        end = _unix("2026-12-15T02:03:04Z")
        uri = await client.get_replay_uri("101", start, end)
        assert uri == (
            "rtsp://192.168.1.10:554/Streaming/tracks/101"
            "?starttime=20261215T010203Z&endtime=20261215T020304Z"
        )
    finally:
        await client.aclose()


async def test_get_replay_uri_auto_uses_detected_vendor(fake_build):
    def make(ep, u, p):
        return FakeCamera(
            ep,
            u,
            p,
            device_info={"Manufacturer": "Dahua"},
            search={},
            replay={"GetReplayUri": "rtsp://cam/cam/playback?channel=1"},
        )

    fake_build.state["factory"] = make
    client = NvrClient(_cfg(username="", password=""))
    try:
        # Probe first so vendor_detected is known, then replay.
        result = await client.probe()
        assert result.vendor_detected == "dahua"
        start = _unix("2026-12-15T01:02:03Z")
        uri = await client.get_replay_uri("rec", start, start + 60)
        assert "starttime=2026-12-15%2001%3A02%3A03" in uri
        assert "endtime=2026-12-15%2001%3A03%3A03" in uri
    finally:
        await client.aclose()


async def test_get_replay_uri_errors(fake_build):
    client = await _make_client(
        fake_build,
        search={},
        replay={"GetReplayUri": RuntimeError("replay fault")},
    )
    try:
        with pytest.raises(NvrDeviceError):
            await client.get_replay_uri("rec", 1.0, 2.0)
    finally:
        await client.aclose()

    fake_build.state["factory"] = lambda ep, u, p: FakeCamera(
        ep, u, p, replay_error=RuntimeError("Device doesn`t support service: replay")
    )
    client2 = NvrClient(_cfg())
    try:
        with pytest.raises(NvrUnsupportedError):
            await client2.get_replay_uri("rec", 1.0, 2.0)
    finally:
        await client2.aclose()

    fake_build.state["factory"] = lambda ep, u, p: FakeCamera(
        ep, u, p, replay={"GetReplayUri": {}}
    )
    client3 = NvrClient(_cfg())
    try:
        with pytest.raises(NvrDeviceError):
            await client3.get_replay_uri("rec", 1.0, 2.0)
    finally:
        await client3.aclose()


async def test_empty_endpoint_client_raises_not_configured(fake_build):
    client = NvrClient(_cfg(endpoint=""))
    try:
        with pytest.raises(NvrNotConfiguredError):
            await client.get_replay_uri("rec")
    finally:
        await client.aclose()


async def test_missing_onvif_dependency_raises(monkeypatch):
    def boom(endpoint, username, password):
        raise ImportError("No module named 'onvif'")

    monkeypatch.setattr(nvr_client, "build_camera", boom)
    client = NvrClient(_cfg())
    try:
        with pytest.raises(NvrDependencyError):
            await client.find_recordings(0, 2e9)
    finally:
        await client.aclose()
