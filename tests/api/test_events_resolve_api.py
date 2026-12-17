"""POST /events/{id}/resolve: single-event resolve semantics."""

from __future__ import annotations

import importlib

import pytest

from nanovision.clock import now_unix
from nanovision.models import Event

API = "/api/v1/events"


def _require_modules(*names: str) -> None:
    """Skip the whole module when optional domain modules are missing/broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.events.store")


def _make_event(state="open", offset=0.0, **overrides):
    body = dict(
        kind="rule",
        type="intrusion",
        severity="high",
        state=state,
        title="Resolve test event",
        description="Object entered the zone",
        camera_id="cam_a",
        camera_name="Cam A",
        rule_id="rule_1",
        rule_name="Lobby intrusion",
        confidence=0.9,
        track_ids=[1],
        started_at=now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


@pytest.fixture()
def seeded(state):
    """One open event per lifecycle branch: open / acked / closed."""
    store = state.event_store
    events = [
        store.create(_make_event(state="open", offset=0.0)),
        store.create(_make_event(state="acked", offset=10.0)),
        store.create(_make_event(state="closed", offset=20.0)),
    ]
    return {"store": store, "events": events}


@pytest.fixture()
def recorder(monkeypatch, state):
    """Capture bus publishes so tests can assert event.updated fan-out."""
    published: list[dict] = []

    async def _record(message):
        published.append(message)

    monkeypatch.setattr(state.bus, "publish", _record)
    return published


def test_resolve_open_event(client, seeded):
    event = seeded["events"][0]
    response = client.post(f"{API}/{event.id}/resolve")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"event"}  # {"event": <to_api>}
    payload = body["event"]
    assert payload["id"] == event.id
    assert payload["state"] == "resolved"
    assert payload["closed_at"] is not None
    assert payload["started_at"].endswith("Z") or "T" in payload["started_at"]
    # state filter confirms the transition
    resolved = client.get(f"{API}?state=resolved").json()["items"]
    assert any(item["id"] == event.id for item in resolved)


def test_resolve_is_noop_on_terminal_states(client, seeded):
    """acked/closed events are returned unchanged (batch resolve semantics)."""
    store = seeded["store"]
    acked = seeded["events"][1]
    closed = seeded["events"][2]

    response = client.post(f"{API}/{acked.id}/resolve")
    assert response.status_code == 200
    assert response.json()["event"]["state"] == "acked"
    assert store.get(acked.id).state == "acked"

    response = client.post(f"{API}/{closed.id}/resolve")
    assert response.status_code == 200
    assert response.json()["event"]["state"] == "closed"
    assert store.get(closed.id).state == "closed"

    # resolved is terminal too: re-resolve returns the identical event
    open_event = seeded["events"][0]
    first = client.post(f"{API}/{open_event.id}/resolve").json()["event"]
    second = client.post(f"{API}/{open_event.id}/resolve").json()["event"]
    assert second == first  # no re-stamping on the terminal no-op


def test_resolve_unknown_id_404(client):
    response = client.post(f"{API}/no-such-event/resolve")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "event_not_found"


def test_resolve_publishes_update_only_on_change(client, seeded, recorder):
    """event.updated fires exactly once on transition; silent on no-op."""
    event = seeded["events"][0]
    assert recorder == []
    response = client.post(f"{API}/{event.id}/resolve")
    assert response.status_code == 200
    assert len(recorder) == 1
    message = recorder[0]
    assert message["v"] == 1
    assert message["type"] == "event.updated"
    assert "ts" in message
    assert message["event"]["id"] == event.id
    assert message["event"]["state"] == "resolved"

    recorder.clear()
    client.post(f"{API}/{event.id}/resolve")  # terminal no-op
    client.post(f"{API}/{seeded['events'][2].id}/resolve")  # closed no-op
    assert recorder == []


def test_resolve_without_bus_still_resolves(client, seeded, monkeypatch, state):
    monkeypatch.setattr(state, "bus", None, raising=False)
    event = seeded["events"][0]
    response = client.post(f"{API}/{event.id}/resolve")
    assert response.status_code == 200
    assert response.json()["event"]["state"] == "resolved"


def test_resolve_works_with_empty_body(client, seeded):
    """No body required: bare POST and JSON-object POST both pass."""
    event = seeded["events"][0]
    response = client.post(f"{API}/{event.id}/resolve")
    assert response.status_code == 200
    second = client.post(
        f"{API}/{seeded['events'][1].id}/resolve", json={}
    )
    assert second.status_code == 200  # acked stays acked, but body is accepted
    assert second.json()["event"]["state"] == "acked"
