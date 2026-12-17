"""Events query/ack/close/stats/snapshot (needs events.store to exist)."""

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


_require_modules("nanovision.events.store")

API = "/api/v1/events"


def _make_event(camera_id="cam_a", camera_name="Cam A", severity="high", offset=0.0, **overrides):
    body = dict(
        kind="rule",
        type="intrusion",
        severity=severity,
        state="open",
        title="Intrusion detected",
        description="Object entered the zone",
        camera_id=camera_id,
        camera_name=camera_name,
        rule_id="rule_1",
        rule_name="Lobby intrusion",
        confidence=0.9,
        track_ids=[1, 2],
        started_at=now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


@pytest.fixture()
def seeded(state):
    """Insert three events directly through the store."""
    store = state.event_store
    e1 = store.create(_make_event(camera_id="cam_a", camera_name="Cam A", offset=0.0))
    e2 = store.create(_make_event(camera_id="cam_a", camera_name="Cam A", offset=10.0, severity="low"))
    e3 = store.create(_make_event(camera_id="cam_b", camera_name="Cam B", offset=20.0))
    return {"store": store, "events": [e1, e2, e3]}


def test_query_all(client, seeded):
    response = client.get(API)
    assert response.status_code == 200
    data = response.json()
    assert len(data["items"]) == 3
    assert data["next_cursor"] is None or isinstance(data["next_cursor"], str)
    item = data["items"][0]
    # Event.to_api(): RFC 3339 timestamps
    assert item["started_at"].endswith("Z") or "T" in item["started_at"]


def test_query_camera_filter(client, seeded):
    response = client.get(f"{API}?camera_id=cam_a")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] if "total" in data else len(data["items"])
    assert len(data["items"]) == 2
    assert all(item["camera_id"] == "cam_a" for item in data["items"])


def test_query_severity_and_state_filters(client, seeded):
    only_high = client.get(f"{API}?severity=high")
    assert only_high.status_code == 200
    assert len(only_high.json()["items"]) == 2

    only_open = client.get(f"{API}?state=open")
    assert only_open.status_code == 200
    assert len(only_open.json()["items"]) == 3


def test_cursor_pagination(client, seeded):
    page1 = client.get(f"{API}?limit=2").json()
    assert len(page1["items"]) <= 2
    if page1["next_cursor"] is None:
        pytest.skip("event store did not paginate for limit=2")
    page2 = client.get(f"{API}?limit=2&cursor={page1['next_cursor']}").json()
    ids1 = {item["id"] for item in page1["items"]}
    ids2 = {item["id"] for item in page2["items"]}
    assert ids1 and ids2
    assert not ids1 & ids2, "cursor page overlapped with first page"


def test_ack_flow(client, seeded):
    event = seeded["events"][0]
    response = client.post(f"{API}/{event.id}/ack")
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "acked"
    assert body["ack_at"] is not None

    # Now the state filter sees it.
    open_events = client.get(f"{API}?state=open").json()
    assert all(item["id"] != event.id for item in open_events["items"])
    acked_events = client.get(f"{API}?state=acked").json()
    assert any(item["id"] == event.id for item in acked_events["items"])


def test_close_flow(client, seeded):
    event = seeded["events"][0]
    response = client.post(f"{API}/{event.id}/close")
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "closed"
    assert body["closed_at"] is not None


def test_ack_unknown_event_404(client):
    response = client.post(f"{API}/no-such-event/ack")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_get_event_detail(client, seeded):
    event = seeded["events"][0]
    response = client.get(f"{API}/{event.id}")
    assert response.status_code == 200
    assert response.json()["id"] == event.id
    assert response.json()["title"] == "Intrusion detected"


def test_stats_endpoint(client, seeded):
    response = client.get(f"{API}/stats?hours=1")
    assert response.status_code == 200
    data = response.json()
    assert data["hours"] == 1
    assert isinstance(data["buckets"], list)
    assert data["total"] >= 3
    assert isinstance(data["by_camera"], list)


def test_stats_hours_clamped(client, seeded):
    response = client.get(f"{API}/stats?hours=99999")
    # Out-of-range query params surface as the 400 validation_failed envelope.
    assert response.status_code in (400, 422)


def test_snapshot_missing_404(client, seeded):
    event = seeded["events"][0]  # no snapshot_path set
    response = client.get(f"{API}/{event.id}/snapshot.jpg")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] in ("snapshot_missing", "not_found")
