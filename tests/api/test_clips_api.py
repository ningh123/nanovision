"""Event clip endpoints: status + download (needs events.store; clip file staged on disk)."""

from __future__ import annotations

import importlib

import pytest

from nanovision.clock import now_unix
from nanovision.models import Event


def _require_modules(*names: str) -> None:
    """Skip the whole module when optional domain modules are missing/broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.events.store", "nanovision.media.clips")

API = "/api/v1/events"
CLIP_BYTES = b"\x00\x00\x00\x18ftypisom fake-mp4-payload"


def _make_event(camera_id="cam_a", **overrides) -> Event:
    body = dict(
        kind="rule",
        type="intrusion",
        severity="high",
        state="open",
        title="Intrusion detected",
        camera_id=camera_id,
        camera_name="Cam A",
        rule_id="rule_1",
        rule_name="Lobby intrusion",
        started_at=now_unix() - 60.0,
    )
    body.update(overrides)
    return Event(**body)


@pytest.fixture()
def event(state):
    """One persisted event (no clip job; clips are staged manually per test)."""
    return state.event_store.create(_make_event())


def _place_clip(settings, event_id: str, ext=".mp4", payload=CLIP_BYTES):
    settings.clips_dir.mkdir(parents=True, exist_ok=True)
    path = settings.clips_dir / f"{event_id}{ext}"
    path.write_bytes(payload)
    return path


def test_clip_status_ready(client, event, settings):
    _place_clip(settings, event.id)
    response = client.get(f"{API}/{event.id}/clip/status")
    assert response.status_code == 200
    body = response.json()
    assert body["event_id"] == event.id
    assert body["state"] == "ready"
    assert body["path"] == f"clips/{event.id}.mp4"


def test_clip_status_pending_beats_disk(state, client, event, settings):
    # A tracked job wins over an already-present file.
    _place_clip(settings, event.id)
    if state.clip_recorder is None:
        pytest.skip("no clip recorder in this build")
    state.clip_recorder._jobs[event.id] = {"state": "pending", "path": None, "detail": "", "future": None}
    try:
        response = client.get(f"{API}/{event.id}/clip/status")
        assert response.status_code == 200
        assert response.json()["state"] == "pending"
    finally:
        state.clip_recorder._jobs.pop(event.id, None)


def test_clip_download_mp4(client, event, settings):
    placed = _place_clip(settings, event.id)
    response = client.get(f"{API}/{event.id}/clip.mp4")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    assert response.content == placed.read_bytes()


def test_clip_download_avi_media_type(client, event, settings):
    _place_clip(settings, event.id, ext=".avi", payload=b"RIFF-fake-avi")
    response = client.get(f"{API}/{event.id}/clip.mp4")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/x-msvideo")


def test_clip_missing_404_envelope(client, event):
    status = client.get(f"{API}/{event.id}/clip/status")
    assert status.status_code == 200
    assert status.json()["state"] == "unavailable"

    download = client.get(f"{API}/{event.id}/clip.mp4")
    assert download.status_code == 404
    assert download.json()["error"]["code"] == "clip_missing"


def test_clip_unknown_event_404(client):
    for suffix in ("/clip/status", "/clip.mp4"):
        response = client.get(f"{API}/no-such-event{suffix}")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "not_found"


def test_clip_status_without_recorder(client, event, settings, state, monkeypatch):
    _place_clip(settings, event.id)
    monkeypatch.setattr(state, "clip_recorder", None)
    response = client.get(f"{API}/{event.id}/clip/status")
    assert response.status_code == 200
    assert response.json() == {"event_id": event.id, "state": "unavailable"}

    download = client.get(f"{API}/{event.id}/clip.mp4")
    assert download.status_code == 404
    assert download.json()["error"]["code"] == "clip_missing"
