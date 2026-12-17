"""Edge cases for POST /events/batch and /events/batch_by_filter:
duplicate ids in one request, and ``resolve_only_if_auto`` when the rule has
been deleted (unknown rule ids must behave as manual — conservative skip).
"""

from __future__ import annotations

import pytest

from nanovision.clock import now_unix
from nanovision.models import Event

API = "/api/v1/events"

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _make_event(camera_id="cam_a", rule_id="rule_1", state="open", offset=0.0, **overrides):
    body = dict(
        kind="rule",
        type="intrusion",
        severity="high",
        state=state,
        title="Batch edge event",
        camera_id=camera_id,
        camera_name="Cam A",
        rule_id=rule_id,
        rule_name="Some rule",
        started_at=now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


@pytest.fixture()
def seeded(state):
    store = state.event_store
    return store.create(_make_event())


def test_batch_ids_with_duplicates_processed_once(client, state, seeded, recorder):
    """Duplicate ids in one batch are deduped: one updated, no failures, one
    event in the response, and exactly one event.updated publication."""
    response = client.post(
        f"{API}/batch", json={"action": "ack", "ids": [seeded.id, seeded.id, seeded.id]}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["updated"] == 1
    assert body["failed"] == []
    assert [e["id"] for e in body["events"]] == [seeded.id]
    updates = [m for m in recorder if m.get("type") == "event.updated"]
    assert len(updates) == 1


def test_batch_resolve_only_if_auto_skips_deleted_rule(client, state, seeded):
    """An event whose rule was deleted (unknown rule id) is treated as manual
    by ``resolve_only_if_auto``: skipped silently. Without the flag the same
    event resolves — the guard is opt-in conservatism, never a 404."""
    response = client.post(
        f"{API}/batch",
        json={"action": "resolve", "ids": [seeded.id], "resolve_only_if_auto": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["updated"] == 0
    assert body["failed"] == []  # skipped, NOT failed
    assert state.event_store.get(seeded.id).state == "open"

    response = client.post(f"{API}/batch", json={"action": "resolve", "ids": [seeded.id]})
    assert response.status_code == 200
    assert response.json()["updated"] == 1
    assert state.event_store.get(seeded.id).state == "resolved"


@pytest.fixture()
def recorder(monkeypatch, state):
    published: list[dict] = []

    async def _record(message):
        published.append(message)

    monkeypatch.setattr(state.bus, "publish", _record)
    return published
