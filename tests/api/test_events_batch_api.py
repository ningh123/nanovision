"""Batch event ops API: POST /events/batch and /events/batch_by_filter."""

from __future__ import annotations

import pytest

from nanovision.clock import now_unix
from nanovision.models import Event

API = "/api/v1/events"


def _require_modules() -> None:
    for name in ("nanovision.events.store", "nanovision.rules.store"):
        try:
            __import__(name)
        except Exception as exc:  # pragma: no cover - degraded build only
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules()


def _make_event(
    camera_id="cam_a", rule_id="rule_1", severity="high", state="open", offset=0.0, **overrides
):
    body = dict(
        kind="rule",
        type="intrusion",
        severity=severity,
        state=state,
        title="Batch test event",
        camera_id=camera_id,
        camera_name="Cam A",
        rule_id=rule_id,
        rule_name="Some rule",
        started_at=now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


@pytest.fixture()
def recorder(monkeypatch, state):
    """Capture bus publishes so tests can assert event.updated fan-out."""
    published: list[dict] = []

    async def _record(message):
        published.append(message)

    monkeypatch.setattr(state.bus, "publish", _record)
    return published


@pytest.fixture()
def rules(state):
    """An auto-resolve rule and a manual rule (camera_offline needs no zones)."""
    store = state.rule_store
    auto = store.create(
        {
            "name": "Auto rule",
            "type": "camera_offline",
            "camera_id": "cam_a",
            "resolve_mode": "auto",
        }
    )
    manual = store.create(
        {
            "name": "Manual rule",
            "type": "camera_offline",
            "camera_id": "cam_a",
            "resolve_mode": "manual",
        }
    )
    return {"auto": auto, "manual": manual}


@pytest.fixture()
def seeded(state):
    store = state.event_store
    events = [
        store.create(_make_event(offset=0.0)),
        store.create(_make_event(offset=10.0, severity="low")),
        store.create(_make_event(camera_id="cam_b", rule_id="rule_2", offset=20.0)),
    ]
    return {"store": store, "events": events}


# --------------------------------------------------------------------------
# POST /events/batch
# --------------------------------------------------------------------------


def test_batch_ack_mixed_ids(client, seeded, recorder):
    e1, e2, _e3 = seeded["events"]
    response = client.post(
        f"{API}/batch",
        json={"action": "ack", "ids": [e1.id, e2.id, "ev_missing"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["updated"] == 2
    assert body["failed"] == [{"id": "ev_missing", "error": "event not found"}]
    assert {e["id"] for e in body["events"]} == {e1.id, e2.id}
    assert all(e["state"] == "acked" for e in body["events"])
    # One event.updated per processed event.
    assert len(recorder) == 2
    assert all(m["type"] == "event.updated" for m in recorder)


def test_batch_close_and_resolve_actions(client, seeded, recorder):
    store = seeded["store"]
    e1, e2, e3 = seeded["events"]

    close_body = client.post(f"{API}/batch", json={"action": "close", "ids": [e1.id]}).json()
    assert close_body["updated"] == 1
    assert store.get(e1.id).state == "closed"

    resolve_body = client.post(
        f"{API}/batch", json={"action": "resolve", "ids": [e2.id, e3.id]}
    ).json()
    assert resolve_body["updated"] == 2
    assert store.get(e2.id).state == "resolved"
    assert store.get(e2.id).closed_at is not None
    assert store.get(e3.id).state == "resolved"


def test_batch_resolve_unknown_id_fails_alone(client, seeded):
    response = client.post(f"{API}/batch", json={"action": "resolve", "ids": ["ev_missing"]})
    assert response.status_code == 200
    body = response.json()
    assert body["updated"] == 0
    assert len(body["failed"]) == 1
    assert body["failed"][0]["id"] == "ev_missing"


def test_batch_rejects_bad_action(client, seeded):
    response = client.post(f"{API}/batch", json={"action": "nuke", "ids": ["x"]})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_failed"


def test_batch_rejects_empty_and_non_list_ids(client):
    for ids in ([], "ev_1", None, {"a": 1}):
        response = client.post(f"{API}/batch", json={"action": "ack", "ids": ids})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "validation_failed"


def test_batch_rejects_non_string_ids(client):
    response = client.post(f"{API}/batch", json={"action": "ack", "ids": [1, 2]})
    assert response.status_code == 400


def test_batch_rejects_more_than_200_ids(client):
    response = client.post(
        f"{API}/batch", json={"action": "ack", "ids": [f"ev_{i}" for i in range(201)]}
    )
    assert response.status_code == 400
    assert "200" in response.json()["error"]["message"]

    ok = client.post(f"{API}/batch", json={"action": "ack", "ids": [f"ev_{i}" for i in range(200)]})
    assert ok.status_code == 200  # at the cap is fine
    assert ok.json()["updated"] == 0  # ids unknown -> all failed, batch survives
    assert len(ok.json()["failed"]) == 200


def test_batch_resolve_only_if_auto(client, seeded, rules, recorder):
    store = seeded["store"]
    auto_event = store.create(_make_event(rule_id=rules["auto"].id, offset=30.0))
    manual_event = store.create(_make_event(rule_id=rules["manual"].id, offset=40.0))
    unknown_event = store.create(_make_event(rule_id="rule_unknown", offset=50.0))

    response = client.post(
        f"{API}/batch",
        json={
            "action": "resolve",
            "ids": [auto_event.id, manual_event.id, unknown_event.id],
            "resolve_only_if_auto": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["updated"] == 1
    assert body["failed"] == []
    assert body["events"][0]["id"] == auto_event.id
    assert store.get(auto_event.id).state == "resolved"
    assert store.get(manual_event.id).state == "open"  # skipped
    assert store.get(unknown_event.id).state == "open"  # unknown rule -> manual
    assert len(recorder) == 1  # only the affected event publishes


def test_batch_resolve_without_flag_resolves_manual_too(client, seeded, rules):
    store = seeded["store"]
    manual_event = store.create(_make_event(rule_id=rules["manual"].id, offset=40.0))
    response = client.post(f"{API}/batch", json={"action": "resolve", "ids": [manual_event.id]})
    assert response.status_code == 200
    assert response.json()["updated"] == 1
    assert store.get(manual_event.id).state == "resolved"


def test_batch_publishes_nothing_when_bus_missing(client, seeded, monkeypatch, state):
    monkeypatch.setattr(state, "bus", None, raising=False)
    response = client.post(f"{API}/batch", json={"action": "ack", "ids": [seeded["events"][0].id]})
    assert response.status_code == 200
    assert response.json()["updated"] == 1


# --------------------------------------------------------------------------
# POST /events/batch_by_filter
# --------------------------------------------------------------------------


def test_batch_by_filter_camera(client, seeded, recorder):
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": "cam_a"}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["matched"] == 2
    assert body["updated"] == 2
    assert body["failed"] == []
    assert len(recorder) == 2


def test_batch_by_filter_camera_and_severity(client, seeded):
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": "cam_a", "severity": "low"}},
    )
    body = response.json()
    assert body["matched"] == 1
    assert body["updated"] == 1


def test_batch_by_filter_state_defaults_to_open(client, seeded):
    store = seeded["store"]
    store.close(store.ack(seeded["events"][0].id).id)  # e1 -> closed
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": "cam_a"}},
    )
    body = response.json()
    # e1 is closed and must NOT be matched by the implicit state=open default.
    assert body["matched"] == 1
    assert body["updated"] == 1
    assert seeded["store"].get(seeded["events"][0].id).state == "closed"


def test_batch_by_filter_explicit_state_widens(client, seeded):
    store = seeded["store"]
    store.ack(seeded["events"][1].id)
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "close", "filter": {"camera_id": "cam_a", "state": "acked"}},
    )
    body = response.json()
    assert body["matched"] == 1
    assert body["updated"] == 1
    assert store.get(seeded["events"][1].id).state == "closed"


def test_batch_by_filter_state_comma_list(client, seeded):
    store = seeded["store"]
    store.ack(seeded["events"][1].id)
    response = client.post(
        f"{API}/batch_by_filter",
        json={
            "action": "close",
            "filter": {"camera_id": "cam_a", "state": "open,acked"},
        },
    )
    body = response.json()
    assert body["matched"] == 2
    assert body["updated"] == 2


def test_batch_by_filter_until_timestamp(client, seeded):
    # unix-seconds variant: only the oldest event sits before e1.started_at + 1.
    e1, _e2, e3 = seeded["events"]
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": "cam_a", "until": e1.started_at + 1.0}},
    )
    body = response.json()
    assert body["matched"] == 1
    assert body["updated"] == 1
    assert seeded["store"].get(e1.id).state == "acked"

    # RFC 3339 variant on the untouched camera.
    response = client.post(
        f"{API}/batch_by_filter",
        json={
            "action": "ack",
            "filter": {"camera_id": "cam_b", "until": "2100-01-01T00:00:00Z"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["matched"] == 1
    assert body["updated"] == 1
    assert seeded["store"].get(e3.id).state == "acked"


def test_batch_by_filter_requires_a_filter_key(client):
    for filt in ({}, None, "camera_id"):
        response = client.post(f"{API}/batch_by_filter", json={"action": "ack", "filter": filt})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "validation_failed"


def test_batch_by_filter_rejects_unknown_keys(client):
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"track_ids": [1, 2]}},
    )
    assert response.status_code == 400
    assert "track_ids" in response.json()["error"]["message"]


def test_batch_by_filter_limit_hard_cap(client, seeded):
    for limit in (0, -1, 201, "x", 1.5, True):
        response = client.post(
            f"{API}/batch_by_filter",
            json={"action": "ack", "filter": {"camera_id": "cam_a"}, "limit": limit},
        )
        assert response.status_code == 400, f"limit={limit!r} must be rejected"
    ok = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": "cam_a"}, "limit": 1},
    )
    assert ok.status_code == 200
    assert ok.json()["matched"] == 1  # limit bounds the sweep


def test_batch_by_filter_resolve_only_if_auto(client, seeded, rules):
    store = seeded["store"]
    store.create(_make_event(camera_id="cam_c", rule_id=rules["manual"].id, offset=60.0))
    store.create(_make_event(camera_id="cam_c", rule_id=rules["auto"].id, offset=70.0))

    response = client.post(
        f"{API}/batch_by_filter",
        json={
            "action": "resolve",
            "filter": {"camera_id": "cam_c"},
            "resolve_only_if_auto": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["matched"] == 2  # both matched the filter...
    assert body["updated"] == 1  # ...but only the auto-rule event resolved
    assert body["failed"] == []


def test_batch_by_filter_bad_action_and_until(client):
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "purge", "filter": {"camera_id": "cam_a"}},
    )
    assert response.status_code == 400

    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"until": "not-a-timestamp"}},
    )
    assert response.status_code == 400

    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": ""}},
    )
    assert response.status_code == 400


def test_batch_by_filter_empty_result(client):
    response = client.post(
        f"{API}/batch_by_filter",
        json={"action": "ack", "filter": {"camera_id": "no-such-camera"}},
    )
    assert response.status_code == 200
    assert response.json() == {"matched": 0, "updated": 0, "failed": []}
