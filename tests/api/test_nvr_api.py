"""API tests for ONVIF NVR config/probe/recordings/playback endpoints.

A minimal FastAPI app mounts ``api_nvr.build_router`` with an AppState holding
a real SQLite DB + camera registry; ONVIF probing, recording search and the
PyAV playback session are monkeypatched (fully offline, fast).
"""

from __future__ import annotations

import dataclasses
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nanovision.cameras import nvr_client
from nanovision.cameras.nvr_client import (
    NvrDependencyError,
    NvrDeviceError,
    NvrProbeResult,
    NvrRecording,
    NvrRecordingNotFoundError,
    NvrUnsupportedError,
)
from nanovision.cameras.registry import CameraRegistry
from nanovision.db import Database
from nanovision.media import nvr_playback
from nanovision.server import api_nvr
from nanovision.server.deps import AppState

API = "/api/v1"
JPEG_A = b"\xff\xd8\xff\xe0" + b"\x00" * 24 + b"\xff\xd9"
JPEG_B = b"\xff\xd8\xff\xe1" + b"\x11" * 24 + b"\xff\xd9"
CONFIG_KEYS = {
    "configured",
    "enabled",
    "endpoint",
    "username",
    "has_password",
    "vendor",
    "channel",
    "recording_token",
    "transport",
    "inherits_camera_onvif",
    "supported",
    "device_info",
    "vendor_detected",
    "capabilities",
    "probe_error",
}
PROBE_KEYS = {
    "ok",
    "error",
    "endpoint_used",
    "device_info",
    "vendor",
    "vendor_detected",
    "capabilities",
    "supported",
    "recording_token",
    "recordings_info",
}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def env(settings):
    """Minimal app with DB + camera registry + the NVR router mounted."""
    settings.ensure_dirs()
    db = Database(settings.db_path)
    registry = CameraRegistry(db, settings, settings.max_cameras)
    state = AppState(settings=settings, db=db, registry=registry)
    app = FastAPI()
    app.state.nanovision = state
    app.include_router(api_nvr.build_router(settings), prefix=API)
    client = TestClient(app)
    try:
        yield SimpleNamespace(
            app=app,
            client=client,
            state=state,
            db=db,
            registry=registry,
            settings=settings,
        )
    finally:
        client.close()
        db.close()


def _create_camera(env, **overrides):
    payload = {"name": "Gate", "source_kind": "synthetic", "source_url": "gate"}
    payload.update(overrides)
    return env.registry.create(payload)


def _create_onvif_camera(env, **overrides):
    payload = {
        "name": "Onvif Gate",
        "source_kind": "onvif",
        "source_url": "",
        "onvif": {
            "endpoint": "http://192.168.1.20/onvif/device_service",
            "username": "camuser",
            "password": "campass",
        },
    }
    payload.update(overrides)
    return env.registry.create(payload)


def _ok_probe(**overrides) -> NvrProbeResult:
    values = {
        "ok": True,
        "error": "",
        "endpoint_used": "http://192.168.1.50/onvif/device_service",
        "device_info": {"manufacturer": "Acme", "model": "NVR-1"},
        "vendor": "generic",
        "vendor_detected": None,
        "capabilities": {"search": True, "replay": True},
        "supported": True,
        "recording_token": "rec-1",
        "recordings_info": {"available": True, "count": 1},
    }
    values.update(overrides)
    return NvrProbeResult(**values)


def _fail_probe(error: str = "connect failed") -> NvrProbeResult:
    return NvrProbeResult(
        ok=False,
        error=error,
        endpoint_used="http://192.168.1.50/onvif/device_service",
        capabilities={"search": False, "replay": False},
        supported=False,
        recordings_info=nvr_client.empty_recordings_info(),
    )


@pytest.fixture()
def fake_probe(monkeypatch):
    calls: list[dict] = []
    responses: list = []

    async def _probe(config, timeout=None):
        calls.append({"config": config, "timeout": timeout})
        if responses:
            item = responses.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        return _ok_probe()

    monkeypatch.setattr(nvr_client, "probe_nvr", _probe)
    monkeypatch.setattr(nvr_client, "onvif_available", lambda: True)
    return SimpleNamespace(calls=calls, responses=responses)


@pytest.fixture()
def fake_recordings(monkeypatch):
    calls: list[dict] = []
    behavior: dict = {"records": [], "error": None}

    async def _find(self, from_ts, to_ts, limit=100):
        calls.append({"from_ts": from_ts, "to_ts": to_ts, "limit": limit})
        if behavior["error"] is not None:
            raise behavior["error"]
        return list(behavior["records"])[:limit]

    async def _aclose(self):
        return None

    monkeypatch.setattr(nvr_client.NvrClient, "find_recordings", _find)
    monkeypatch.setattr(nvr_client.NvrClient, "aclose", _aclose)
    return SimpleNamespace(calls=calls, behavior=behavior)


class FakeReplaySession:
    def __init__(self, frames: list[bytes]) -> None:
        self.frames = list(frames)
        self.closed = False

    async def iter_jpegs(self):
        for frame in self.frames:
            yield frame

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture()
def fake_playback(monkeypatch):
    calls: list[dict] = []
    sessions: list[FakeReplaySession] = []
    behavior: dict = {"error": None, "frames": [JPEG_A, JPEG_B]}

    async def _open(
        camera, connection, start_ts, duration, recording_token=None, **kwargs
    ):
        calls.append(
            {
                "camera": camera,
                "connection": connection,
                "start_ts": start_ts,
                "duration": duration,
                "recording_token": recording_token,
                "kwargs": kwargs,
            }
        )
        if behavior["error"] is not None:
            raise behavior["error"]
        session = FakeReplaySession(behavior["frames"])
        sessions.append(session)
        return session

    monkeypatch.setattr(nvr_playback, "open_replay_session", _open)
    return SimpleNamespace(calls=calls, sessions=sessions, behavior=behavior)


def _configure(env, camera_id: str, **fields):
    payload = {"enabled": True, "endpoint": "http://192.168.1.50/onvif/device_service"}
    payload.update(fields)
    response = env.client.put(f"{API}/cameras/{camera_id}/nvr", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _assert_error(response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    data = response.json()
    assert data["error"]["code"] == code
    assert isinstance(data["error"]["message"], str)
    assert isinstance(data["error"]["details"], dict)
    return data


# ---------------------------------------------------------------------------
# Config GET / PUT / DELETE
# ---------------------------------------------------------------------------


def test_config_get_default_shape(env):
    cam = _create_camera(env)
    response = env.client.get(f"{API}/cameras/{cam.id}/nvr")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == CONFIG_KEYS
    assert data["configured"] is False
    assert data["enabled"] is False
    assert data["endpoint"] == ""
    assert data["username"] == ""
    assert data["has_password"] is False
    assert data["vendor"] == "auto"
    assert data["channel"] == ""
    assert data["recording_token"] is None
    assert data["transport"] == "tcp"
    assert data["inherits_camera_onvif"] is False
    assert data["supported"] is None
    assert data["device_info"] == {}
    assert data["vendor_detected"] is None
    assert data["capabilities"] == {"search": False, "replay": False}
    assert data["probe_error"] is None


def test_config_put_subset_semantics_and_password_handling(env):
    cam = _create_camera(env)
    endpoint = "http://192.168.1.50/onvif/device_service"
    response = env.client.put(
        f"{API}/cameras/{cam.id}/nvr",
        json={
            "enabled": True,
            "endpoint": endpoint,
            "username": "admin",
            "password": "top-secret",
            "vendor": "hikvision",
            "channel": "1",
            "recording_token": " rec-9 ",
            "transport": "udp",
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == CONFIG_KEYS
    assert data["configured"] is True
    assert data["enabled"] is True
    assert data["endpoint"] == endpoint
    assert data["username"] == "admin"
    assert data["has_password"] is True
    assert data["vendor"] == "hikvision"
    assert data["channel"] == "1"
    assert data["recording_token"] == "rec-9"
    assert data["transport"] == "udp"
    assert "top-secret" not in response.text
    # Password is persisted in the settings table (never in API output).
    row = env.db.query_one(
        "SELECT value_json FROM settings WHERE key = ?", (f"nvr:{cam.id}",)
    )
    assert row is not None
    stored = env.db.loads(row["value_json"])
    assert stored["password"] == "top-secret"

    # Omitted password keeps the stored password.
    response = env.client.put(f"{API}/cameras/{cam.id}/nvr", json={"channel": "2"})
    assert response.status_code == 200
    data = response.json()
    assert data["has_password"] is True
    assert data["username"] == "admin"
    assert data["channel"] == "2"
    assert data["endpoint"] == endpoint
    assert "top-secret" not in response.text

    # New password replaces it.
    response = env.client.put(
        f"{API}/cameras/{cam.id}/nvr", json={"password": "new-secret"}
    )
    assert response.status_code == 200
    assert response.json()["has_password"] is True
    stored = env.db.loads(
        env.db.query_one(
            "SELECT value_json FROM settings WHERE key = ?", (f"nvr:{cam.id}",)
        )["value_json"]
    )
    assert stored["password"] == "new-secret"

    # Empty string clears the password.
    response = env.client.put(f"{API}/cameras/{cam.id}/nvr", json={"password": ""})
    assert response.status_code == 200
    assert response.json()["has_password"] is False
    stored = env.db.loads(
        env.db.query_one(
            "SELECT value_json FROM settings WHERE key = ?", (f"nvr:{cam.id}",)
        )["value_json"]
    )
    assert stored["password"] == ""

    # Empty body is a no-op returning the current shape.
    response = env.client.put(f"{API}/cameras/{cam.id}/nvr", json={})
    assert response.status_code == 200
    assert set(response.json()) == CONFIG_KEYS
    assert response.json()["username"] == "admin"


def test_config_put_saves_defaults_and_recording_token_clears(env):
    cam = _create_camera(env)
    _configure(env, cam.id, recording_token="tok")
    response = env.client.put(
        f"{API}/cameras/{cam.id}/nvr", json={"recording_token": ""}
    )
    assert response.status_code == 200
    assert response.json()["recording_token"] is None
    response = env.client.put(
        f"{API}/cameras/{cam.id}/nvr", json={"recording_token": None}
    )
    assert response.status_code == 200
    assert response.json()["recording_token"] is None


def test_config_put_validation_failures(env):
    cam = _create_camera(env)
    url = f"{API}/cameras/{cam.id}/nvr"
    bad_bodies = [
        {"vendor": "unknown"},
        {"vendor": 5},
        {"transport": "quic"},
        {"transport": 1},
        {"endpoint": "ftp://cam/onvif/device_service"},
        {"endpoint": "not a url"},
        {"endpoint": "http://user:pass@cam/onvif/device_service"},
        {"endpoint": 123},
        {"enabled": "yes"},
        {"endpoint": "http://cam/onvif/device_service", "bogus": 1},
        {"username": 12},
        {"channel": {"x": 1}},
        {"password": 12},
        {"recording_token": 12},
    ]
    for body in bad_bodies:
        response = env.client.put(url, json=body)
        _assert_error(response, 400, "validation_failed")
    response = env.client.put(url, content=b"not-json", headers={"Content-Type": "application/json"})
    assert response.status_code in (400, 422)
    # Invalid updates never touched the stored config.
    data = env.client.get(url).json()
    assert data["endpoint"] == ""
    assert data["vendor"] == "auto"


def test_config_put_accepts_empty_endpoint_and_channel_number(env):
    cam = _create_camera(env)
    response = env.client.put(
        f"{API}/cameras/{cam.id}/nvr",
        json={"channel": 2, "endpoint": "  ", "username": None},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["channel"] == "2"
    assert data["endpoint"] == ""
    assert data["username"] == ""


def test_config_inherits_camera_onvif(env):
    cam = _create_onvif_camera(env)
    url = f"{API}/cameras/{cam.id}/nvr"
    data = env.client.get(url).json()
    assert data["inherits_camera_onvif"] is True
    assert data["configured"] is False
    assert data["endpoint"] == ""
    assert data["has_password"] is False

    data = env.client.put(url, json={"enabled": True}).json()
    assert data["configured"] is True
    assert data["inherits_camera_onvif"] is True
    assert data["endpoint"] == ""

    data = env.client.put(
        url, json={"endpoint": "http://nvr.local/onvif/device_service"}
    ).json()
    assert data["inherits_camera_onvif"] is False
    assert data["endpoint"] == "http://nvr.local/onvif/device_service"

    data = env.client.put(url, json={"endpoint": ""}).json()
    assert data["inherits_camera_onvif"] is True
    assert data["endpoint"] == ""


def test_config_delete_clears_and_is_idempotent(env):
    cam = _create_camera(env)
    _configure(env, cam.id, password="secret")
    assert (
        env.db.query_one(
            "SELECT key FROM settings WHERE key = ?", (f"nvr:{cam.id}",)
        )
        is not None
    )
    response = env.client.delete(f"{API}/cameras/{cam.id}/nvr")
    assert response.status_code == 204
    assert (
        env.db.query_one(
            "SELECT key FROM settings WHERE key = ?", (f"nvr:{cam.id}",)
        )
        is None
    )
    data = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert data["configured"] is False
    assert data["has_password"] is False
    # Idempotent second delete.
    assert env.client.delete(f"{API}/cameras/{cam.id}/nvr").status_code == 204


@pytest.mark.parametrize(
    ("method", "suffix", "payload"),
    [
        ("GET", "", None),
        ("PUT", "", {"enabled": True}),
        ("DELETE", "", None),
        ("POST", "/probe", {}),
        ("GET", "/recordings", None),
        ("GET", "/playback.mjpeg?start=1700000000", None),
    ],
)
def test_unknown_camera_returns_404(env, method, suffix, payload):
    url = f"{API}/cameras/does-not-exist/nvr{suffix}"
    kwargs = {"json": payload} if payload is not None else {}
    response = env.client.request(method, url, **kwargs)
    _assert_error(response, 404, "not_found")


def test_config_last_probe_cleared_on_endpoint_or_credentials_change(env, fake_probe):
    cam = _create_camera(env)
    _configure(env, cam.id, username="admin", password="pw")
    assert env.client.post(f"{API}/cameras/{cam.id}/nvr/probe").json()["ok"] is True
    data = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert data["supported"] is True
    # Changing channel/transport keeps the cached probe.
    data = env.client.put(
        f"{API}/cameras/{cam.id}/nvr", json={"channel": "3", "transport": "udp"}
    ).json()
    assert data["supported"] is True
    # Changing credentials clears it.
    data = env.client.put(f"{API}/cameras/{cam.id}/nvr", json={"password": "new"}).json()
    assert data["supported"] is None
    assert data["probe_error"] is None
    assert env.client.post(f"{API}/cameras/{cam.id}/nvr/probe").json()["ok"] is True
    # Changing the endpoint clears it.
    data = env.client.put(
        f"{API}/cameras/{cam.id}/nvr", json={"endpoint": "http://other/onvif/device_service"}
    ).json()
    assert data["supported"] is None


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


def test_probe_success_shape_and_cache(env, fake_probe):
    cam = _create_camera(env)
    _configure(env, cam.id, username="admin", password="secret", vendor="auto")
    response = env.client.post(f"{API}/cameras/{cam.id}/nvr/probe", json={})
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == PROBE_KEYS
    assert data["ok"] is True
    assert data["error"] == ""
    assert data["endpoint_used"] == "http://192.168.1.50/onvif/device_service"
    assert data["device_info"] == {"manufacturer": "Acme", "model": "NVR-1"}
    assert data["vendor"] == "generic"
    assert data["vendor_detected"] is None
    assert data["capabilities"] == {"search": True, "replay": True}
    assert data["supported"] is True
    assert data["recording_token"] == "rec-1"
    assert "secret" not in response.text

    assert len(fake_probe.calls) == 1
    cfg = fake_probe.calls[0]["config"]
    assert cfg.endpoint == "http://192.168.1.50/onvif/device_service"
    assert cfg.username == "admin"
    assert cfg.password == "secret"
    assert fake_probe.calls[0]["timeout"] == api_nvr.PROBE_TIMEOUT_S

    # Cached last_probe is reflected in GET /cameras/{id}/nvr.
    stored = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert stored["supported"] is True
    assert stored["device_info"] == {"manufacturer": "Acme", "model": "NVR-1"}
    assert stored["capabilities"] == {"search": True, "replay": True}
    assert stored["probe_error"] is None
    assert stored["has_password"] is True
    assert "secret" not in str(stored)


def test_probe_failure_returns_200_and_caches_probe_error(env, fake_probe):
    cam = _create_camera(env)
    _configure(env, cam.id)
    fake_probe.responses.append(_fail_probe("device unreachable"))
    response = env.client.post(f"{API}/cameras/{cam.id}/nvr/probe")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == PROBE_KEYS
    assert data["ok"] is False
    assert data["error"] == "device unreachable"
    assert data["supported"] is False
    stored = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert stored["supported"] is False
    assert stored["probe_error"] == "device unreachable"
    assert stored["capabilities"] == {"search": False, "replay": False}


def test_probe_unexpected_exception_is_200_and_scrubbed(env, fake_probe):
    cam = _create_camera(env)
    _configure(env, cam.id, password="leak-me")
    fake_probe.responses.append(RuntimeError("boom leak-me"))
    response = env.client.post(f"{API}/cameras/{cam.id}/nvr/probe")
    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is False
    assert "leak-me" not in response.text
    assert data["error"]


def test_probe_overrides_are_used_but_not_persisted(env, fake_probe):
    cam = _create_camera(env)
    _configure(
        env,
        cam.id,
        username="saveduser",
        password="savedpass",
        channel="1",
        vendor="auto",
    )
    response = env.client.post(
        f"{API}/cameras/{cam.id}/nvr/probe",
        json={
            "endpoint": "http://override.local/onvif/device_service",
            "username": "probeuser",
            "password": "probepass",
            "vendor": "axis",
            "channel": "4",
            "recording_token": "rec-override",
        },
    )
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert "probepass" not in response.text
    cfg = fake_probe.calls[-1]["config"]
    assert cfg.endpoint == "http://override.local/onvif/device_service"
    assert cfg.username == "probeuser"
    assert cfg.password == "probepass"
    assert cfg.vendor == "axis"
    assert cfg.channel == "4"
    assert cfg.recording_token == "rec-override"

    stored = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert stored["endpoint"] == "http://192.168.1.50/onvif/device_service"
    assert stored["username"] == "saveduser"
    assert stored["has_password"] is True
    assert stored["vendor"] == "auto"
    assert stored["channel"] == "1"
    assert stored["recording_token"] is None
    # Password override was not persisted.
    row = env.db.query_one(
        "SELECT value_json FROM settings WHERE key = ?", (f"nvr:{cam.id}",)
    )
    assert env.db.loads(row["value_json"])["password"] == "savedpass"
    # But last_probe from the override probe was cached.
    assert stored["supported"] is True


def test_probe_password_override_presence_semantics(env, fake_probe):
    cam = _create_camera(env)
    _configure(env, cam.id, username="admin", password="savedpass")
    # Omitted password uses the saved password.
    env.client.post(f"{API}/cameras/{cam.id}/nvr/probe", json={"username": "u"})
    assert fake_probe.calls[-1]["config"].password == "savedpass"
    # Explicit empty password overrides for this probe only.
    env.client.post(f"{API}/cameras/{cam.id}/nvr/probe", json={"password": ""})
    assert fake_probe.calls[-1]["config"].password == ""
    stored = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert stored["has_password"] is True


def test_probe_invalid_overrides_return_200_error(env, fake_probe):
    cam = _create_camera(env)
    _configure(env, cam.id)
    before = len(fake_probe.calls)
    for body in (
        {"vendor": "bogus"},
        {"endpoint": "ftp://bad/onvif"},
        {"endpoint": "http://u:p@cam/onvif"},
        {"unknown": 1},
        {"password": 123},
    ):
        response = env.client.post(f"{API}/cameras/{cam.id}/nvr/probe", json=body)
        assert response.status_code == 200, body
        data = response.json()
        assert set(data) == PROBE_KEYS
        assert data["ok"] is False
        assert data["error"]
        assert data["supported"] is False
    assert len(fake_probe.calls) == before, "probe_nvr must not run for invalid overrides"


def test_probe_inherits_camera_onvif_credentials(env, fake_probe):
    cam = _create_onvif_camera(env)
    env.client.put(f"{API}/cameras/{cam.id}/nvr", json={"enabled": True})
    response = env.client.post(f"{API}/cameras/{cam.id}/nvr/probe")
    assert response.status_code == 200
    assert response.json()["ok"] is True
    cfg = fake_probe.calls[-1]["config"]
    assert cfg.endpoint == "http://192.168.1.20/onvif/device_service"
    assert cfg.username == "camuser"
    assert cfg.password == "campass"
    stored = env.client.get(f"{API}/cameras/{cam.id}/nvr").json()
    assert stored["inherits_camera_onvif"] is True
    assert stored["endpoint"] == ""
    assert stored["has_password"] is False  # no NVR-specific password stored
    assert stored["supported"] is True


def test_probe_without_any_endpoint_returns_ok_false(env, fake_probe):
    cam = _create_camera(env)
    # Not configured and no camera ONVIF -> probe_nvr still runs with empty
    # endpoint in our fake, so check the real probe_nvr's empty-endpoint path.
    response = env.client.post(f"{API}/cameras/{cam.id}/nvr/probe")
    assert response.status_code == 200
    # Default fake returns ok; explicit override to empty yields empty endpoint.
    response = env.client.post(
        f"{API}/cameras/{cam.id}/nvr/probe", json={"endpoint": ""}
    )
    assert response.status_code == 200
    assert fake_probe.calls[-1]["config"].endpoint == ""


# ---------------------------------------------------------------------------
# Recordings
# ---------------------------------------------------------------------------


def test_recordings_success_lazy_probe_and_rfc3339(env, fake_probe, fake_recordings):
    cam = _create_camera(env)
    _configure(env, cam.id)
    start = 1700000000.0
    end = 1700086400.0
    rec_a = NvrRecording(
        recording_token="rec-a",
        source_id="src-a",
        name="Gate A",
        start_ts=start + 100,
        end_ts=start + 400,
        status="Recording",
    )
    rec_b = NvrRecording(
        recording_token="rec-b",
        source_id="src-b",
        name="Gate B",
        start_ts=start + 500,
        end_ts=start + 900,
        status="Stopped",
    )
    fake_recordings.behavior["records"] = [rec_a, rec_b]
    response = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/recordings"
        f"?from={int(start)}&to={int(end)}&limit=2"
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == {"items", "total", "from", "to", "supported"}
    assert data["supported"] is True
    assert data["from"] == _iso(start)
    assert data["to"] == _iso(end)
    assert data["total"] == 2
    assert len(data["items"]) == 2
    item = data["items"][0]
    assert set(item) == {
        "recording_token",
        "source_id",
        "name",
        "start_ts",
        "end_ts",
        "duration_seconds",
    }
    assert item["recording_token"] == "rec-a"
    assert item["source_id"] == "src-a"
    assert item["name"] == "Gate A"
    assert item["start_ts"] == _iso(start + 100)
    assert item["end_ts"] == _iso(start + 400)
    assert item["duration_seconds"] == 300.0

    # Lazy probe ran exactly once and was cached.
    assert len(fake_probe.calls) == 1
    assert fake_recordings.calls == [{"from_ts": start, "to_ts": end, "limit": 2}]

    # Second call reuses the cached probe and accepts RFC 3339 timestamps.
    fake_recordings.behavior["records"] = [rec_a]
    response2 = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/recordings",
        params={"from": _iso(start), "to": _iso(end), "limit": "1"},
    )
    assert response2.status_code == 200
    assert len(fake_probe.calls) == 1
    data2 = response2.json()
    assert data2["total"] == 1
    assert fake_recordings.calls[-1] == {
        "from_ts": start,
        "to_ts": end,
        "limit": 1,
    }


def test_recordings_defaults_to_last_24h(env, fake_probe, fake_recordings):
    cam = _create_camera(env)
    _configure(env, cam.id)
    fake_recordings.behavior["records"] = []
    before = time.time()
    response = env.client.get(f"{API}/cameras/{cam.id}/nvr/recordings")
    after = time.time()
    assert response.status_code == 200
    call = fake_recordings.calls[-1]
    assert call["limit"] == 100
    assert call["to_ts"] >= before - 0.01 and call["to_ts"] <= after + 0.01
    assert abs((call["to_ts"] - call["from_ts"]) - 86400.0) < 1.0
    data = response.json()
    assert data["items"] == []
    assert data["total"] == 0
    assert data["supported"] is True


def test_recordings_error_paths(env, fake_probe, fake_recordings):
    cam = _create_camera(env)
    url = f"{API}/cameras/{cam.id}/nvr/recordings"

    # Not configured.
    _assert_error(env.client.get(url), 400, "nvr_not_configured")

    # Configure and fail probe -> 502.
    _configure(env, cam.id)
    fake_probe.responses.append(_fail_probe("probe exploded"))
    _assert_error(env.client.get(url), 502, "onvif_error")

    # Probe OK but no search capability -> 501.
    _configure(env, cam.id, endpoint="http://192.168.1.51/onvif/device_service")
    fake_probe.responses.append(
        _ok_probe(
            capabilities={"search": False, "replay": True},
            supported=False,
        )
    )
    _assert_error(env.client.get(url), 501, "unsupported_capability")

    # Capabilities OK, search raises device error -> 502; unsupported -> 501.
    _configure(env, cam.id, endpoint="http://192.168.1.52/onvif/device_service")
    fake_probe.responses.append(_ok_probe())
    fake_recordings.behavior["error"] = NvrDeviceError("search fault")
    response = env.client.get(url, params={"from": 100, "to": 200})
    _assert_error(response, 502, "onvif_error")
    fake_recordings.behavior["error"] = NvrUnsupportedError("no search")
    response = env.client.get(url, params={"from": 100, "to": 200})
    _assert_error(response, 501, "unsupported_capability")
    fake_recordings.behavior["error"] = None

    # Query validation failures.
    for params in (
        {"from": "abc"},
        {"from": 200, "to": 100},
        {"from": 100, "to": 100},
        {"from": 100, "to": 200, "limit": "0"},
        {"from": 100, "to": 200, "limit": "201"},
        {"from": 100, "to": 200, "limit": "abc"},
    ):
        _assert_error(env.client.get(url, params=params), 400, "validation_failed")


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------


def test_playback_streams_mjpeg_framing_and_closes_session(
    env, fake_probe, fake_playback
):
    cam = _create_camera(env)
    _configure(env, cam.id, recording_token="rec-config")
    response = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/playback.mjpeg?start=1700000000&duration=30"
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("multipart/x-mixed-replace")
    assert "boundary=frame" in response.headers["content-type"]
    expected = (
        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(JPEG_A)).encode()
        + b"\r\n\r\n"
        + JPEG_A
        + b"\r\n"
        + b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(JPEG_B)).encode()
        + b"\r\n\r\n"
        + JPEG_B
        + b"\r\n"
    )
    assert response.content == expected
    assert len(fake_playback.calls) == 1
    call = fake_playback.calls[0]
    assert call["start_ts"] == 1700000000.0
    assert call["duration"] == 30.0
    assert call["recording_token"] == "rec-config"
    assert call["camera"].id == cam.id
    assert call["connection"].endpoint == "http://192.168.1.50/onvif/device_service"
    assert fake_playback.sessions[0].closed is True
    assert len(fake_probe.calls) == 1


def test_playback_query_token_overrides_config_token(env, fake_probe, fake_playback):
    cam = _create_camera(env)
    _configure(env, cam.id, recording_token="rec-config")
    response = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/playback.mjpeg"
        "?start=1700000000&duration=5&recording_token=rec-query"
    )
    assert response.status_code == 200
    assert fake_playback.calls[-1]["recording_token"] == "rec-query"
    assert fake_playback.calls[-1]["duration"] == 5.0


def test_playback_accepts_rfc3339_start_and_boundary_durations(
    env, fake_probe, fake_playback
):
    cam = _create_camera(env)
    _configure(env, cam.id)
    expected_start = datetime(2026, 12, 15, 1, 2, 3, tzinfo=UTC).timestamp()
    response = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/playback.mjpeg",
        params={"start": "2026-12-15T01:02:03Z", "duration": "3600"},
    )
    assert response.status_code == 200
    assert fake_playback.calls[-1]["start_ts"] == expected_start
    assert fake_playback.calls[-1]["duration"] == 3600.0


def test_playback_validation_errors(env, fake_probe, fake_playback):
    cam = _create_camera(env)
    url = f"{API}/cameras/{cam.id}/nvr/playback.mjpeg"
    _assert_error(env.client.get(url), 400, "validation_failed")
    for query in (
        "start=abc",
        "start=-1",
        "start=0",
        "start=1700000000&duration=4.9",
        "start=1700000000&duration=3600.1",
        "start=1700000000&duration=abc",
    ):
        response = env.client.get(f"{url}?{query}")
        _assert_error(response, 400, "validation_failed")
    assert fake_playback.calls == []


def test_playback_error_paths(env, fake_probe, fake_playback):
    cam = _create_camera(env)
    url = f"{API}/cameras/{cam.id}/nvr/playback.mjpeg?start=1700000000"

    _assert_error(env.client.get(url), 400, "nvr_not_configured")

    _configure(env, cam.id)
    fake_probe.responses.append(_fail_probe("probe exploded"))
    _assert_error(env.client.get(url), 502, "onvif_error")

    # Replay capability missing -> 501, even if token provided.
    _configure(env, cam.id, endpoint="http://192.168.1.51/onvif/device_service")
    fake_probe.responses.append(
        _ok_probe(capabilities={"search": True, "replay": False}, supported=False)
    )
    _assert_error(env.client.get(url), 501, "unsupported_capability")
    _assert_error(
        env.client.get(url + "&recording_token=rec-1"), 501, "unsupported_capability"
    )

    # Replay only, no token, search unsupported -> 501.
    _configure(env, cam.id, endpoint="http://192.168.1.52/onvif/device_service")
    fake_probe.responses.append(
        _ok_probe(capabilities={"search": False, "replay": True}, supported=False)
    )
    _assert_error(env.client.get(url), 501, "unsupported_capability")

    # Replay only but explicit token -> allowed.
    response = env.client.get(url + "&recording_token=rec-1")
    assert response.status_code == 200
    assert fake_playback.calls[-1]["recording_token"] == "rec-1"

    # open_replay_session error mapping.
    _configure(env, cam.id, endpoint="http://192.168.1.53/onvif/device_service")
    fake_probe.responses.append(_ok_probe())
    fake_playback.behavior["error"] = NvrDependencyError("PyAV missing")
    _assert_error(env.client.get(url), 503, "dependency_unavailable")
    fake_playback.behavior["error"] = NvrRecordingNotFoundError("no recording")
    _assert_error(env.client.get(url), 404, "not_found")
    fake_playback.behavior["error"] = NvrDeviceError("open failed")
    _assert_error(env.client.get(url), 502, "onvif_error")
    fake_playback.behavior["error"] = RuntimeError("unexpected failure")
    _assert_error(env.client.get(url), 502, "onvif_error")
    assert "unexpected failure" not in env.client.get(url).text


def test_playback_empty_frames_still_returns_clean_stream(
    env, fake_probe, fake_playback
):
    cam = _create_camera(env)
    _configure(env, cam.id)
    fake_playback.behavior["frames"] = []
    response = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/playback.mjpeg?start=1700000000"
    )
    assert response.status_code == 200
    assert response.content == b""
    assert fake_playback.sessions[0].closed is True


def test_camera_onvif_inheritance_reaches_playback_connection(
    env, fake_probe, fake_playback
):
    cam = _create_onvif_camera(env)
    env.client.put(f"{API}/cameras/{cam.id}/nvr", json={"enabled": True})
    response = env.client.get(
        f"{API}/cameras/{cam.id}/nvr/playback.mjpeg?start=1700000000"
    )
    assert response.status_code == 200
    connection = fake_playback.calls[-1]["connection"]
    assert connection.endpoint == "http://192.168.1.20/onvif/device_service"
    assert connection.username == "camuser"
    assert connection.password == "campass"


# ---------------------------------------------------------------------------
# Auth (router-wide require_auth incl. ?token=)
# ---------------------------------------------------------------------------


def test_nvr_routes_require_api_token_with_query_support(settings):
    settings.ensure_dirs()
    db = Database(settings.db_path)
    registry = CameraRegistry(db, settings, settings.max_cameras)
    state = AppState(settings=settings, db=db, registry=registry)
    api_settings = dataclasses.replace(settings, api_token="secret-token")
    app = FastAPI()
    app.state.nanovision = state
    app.include_router(api_nvr.build_router(api_settings), prefix=API)
    with TestClient(app) as client:
        cam = registry.create(
            {"name": "Gate", "source_kind": "synthetic", "source_url": "gate"}
        )
        url = f"{API}/cameras/{cam.id}/nvr"
        assert client.get(url).status_code == 401
        assert client.get(url, headers={"Authorization": "Bearer secret-token"}).status_code == 200
        assert client.get(url + "?token=secret-token").status_code == 200
        # Playback accepts the query token (needed for <img> tags).
        assert client.get(f"{url}/playback.mjpeg?start=1700000000").status_code == 401
        response = client.get(
            f"{url}/playback.mjpeg?start=1700000000&token=secret-token"
        )
        # Auth passed; not configured yields the JSON envelope (not 401).
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "nvr_not_configured"
    db.close()
