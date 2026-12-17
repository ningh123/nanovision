"""GET /events/export: streamed jsonl/csv export with filters."""

from __future__ import annotations

import csv
import importlib
import io
import json
import re

import pytest

from nanovision.clock import iso, now_unix
from nanovision.models import Event, datetime_from_unix

API = "/api/v1/events/export"

CSV_COLUMNS = [
    "id",
    "kind",
    "type",
    "severity",
    "state",
    "title",
    "description",
    "camera_id",
    "camera_name",
    "rule_id",
    "rule_name",
    "zone_names",
    "confidence",
    "track_ids",
    "payload",
    "snapshot_path",
    "dry_run",
    "started_at",
    "ended_at",
    "ack_at",
    "closed_at",
]

#: CSV-hostile title proving csv-module quoting survives the round trip.
HOSTILE_TITLE = 'Needs "quotes", and\nnewlines, plus commas'


def _require_modules(*names: str) -> None:
    """Skip the whole module when optional domain modules are missing/broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.events.store")


def _make_event(
    camera_id="cam_a",
    severity="high",
    state="open",
    rule_id="rule_1",
    offset=0.0,
    **overrides,
):
    body = dict(
        kind="rule",
        type="intrusion",
        severity=severity,
        state=state,
        title=HOSTILE_TITLE,
        description='desc, "quoted"',
        camera_id=camera_id,
        camera_name=f"Cam {camera_id}",
        rule_id=rule_id,
        rule_name="Export rule",
        confidence=0.9,
        track_ids=[1, 2],
        zone_names=["Zone 1", "Zone, 2"],
        payload={"dwell": 12.5, "nested": {"a": 1}},
        started_at=now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


@pytest.fixture()
def seeded(state):
    """Three events across cameras/severities plus one acked low event."""
    store = state.event_store
    events = [
        store.create(_make_event(camera_id="cam_a", offset=0.0)),  # oldest
        store.create(_make_event(camera_id="cam_a", offset=20.0, severity="low")),
        store.create(_make_event(camera_id="cam_b", offset=40.0, rule_id="rule_2")),
    ]
    return {"store": store, "events": events}


def _jsonl_events(response):
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_export_jsonl_default(client, seeded):
    response = client.get(API)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert re.search(r'filename="events-\d{4}-\d{2}-\d{2}\.jsonl"', disposition)
    events = _jsonl_events(response)
    assert len(events) == 3
    for event in events:
        assert event["title"] == HOSTILE_TITLE  # newline survived jsonl encoding
        assert event["payload"] == {"dwell": 12.5, "nested": {"a": 1}}
        assert "T" in event["started_at"]  # RFC 3339 via Event.to_api
    # newest first (store ordering)
    assert events[0]["started_at"] >= events[1]["started_at"] >= events[2]["started_at"]
    assert {e["id"] for e in events} == {e.id for e in seeded["events"]}


def test_export_jsonl_filters(client, seeded):
    only_cam_a = _jsonl_events(client.get(f"{API}?camera_id=cam_a"))
    assert len(only_cam_a) == 2
    assert {e["camera_id"] for e in only_cam_a} == {"cam_a"}

    only_low = _jsonl_events(client.get(f"{API}?severity=low"))
    assert len(only_low) == 1
    assert only_low[0]["severity"] == "low"

    # camera_id is exact-match (comma lists apply to severity/state only)
    both_cams = _jsonl_events(client.get(f"{API}?camera_id=cam_a,cam_b"))
    assert both_cams == []
    unknown_cam = _jsonl_events(client.get(f"{API}?camera_id=cam_zzz"))
    assert unknown_cam == []

    by_rule = _jsonl_events(client.get(f"{API}?rule_id=rule_2"))
    assert len(by_rule) == 1
    assert by_rule[0]["rule_id"] == "rule_2"

    by_state = _jsonl_events(client.get(f"{API}?state=open"))
    assert len(by_state) == 3


def test_export_jsonl_since_until(client, seeded):
    """since/until accept unix seconds and RFC 3339; window is inclusive."""
    # started_at: now-60, now-40, now-20 -> window (now-50, now) keeps the two newer
    recent = _jsonl_events(client.get(f"{API}?since={now_unix() - 50:.3f}"))
    assert len(recent) == 2

    rfc_since = iso(datetime_from_unix(now_unix() - 50.0))
    assert len(_jsonl_events(client.get(f"{API}?since={rfc_since}"))) == 2

    rfc_until = iso(datetime_from_unix(now_unix() - 50.0))
    older = _jsonl_events(client.get(f"{API}?until={rfc_until}"))
    assert len(older) == 1

    empty = _jsonl_events(client.get(f"{API}?since={now_unix() + 60:.3f}"))
    assert empty == []


def test_export_limit_and_clamp(client, seeded):
    limited = _jsonl_events(client.get(f"{API}?limit=2"))
    assert len(limited) == 2  # newest two

    # above the 50000 hard max: clamped, not rejected
    clamped = client.get(f"{API}?limit=999999")
    assert clamped.status_code == 200
    assert len(_jsonl_events(clamped)) == 3


def test_export_csv_shape_and_escaping(client, seeded):
    response = client.get(f"{API}?format=csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert re.search(r'filename="events-\d{4}-\d{2}-\d{2}\.csv"', response.headers["content-disposition"])
    rows = list(csv.reader(io.StringIO(response.text)))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 1 + 3
    for row in rows[1:]:
        assert len(row) == len(CSV_COLUMNS)
    titles = {row[CSV_COLUMNS.index("title")] for row in rows[1:]}
    # embedded quotes, commas and a newline round-trip through the csv module
    assert HOSTILE_TITLE in titles


def test_export_csv_container_cells_json_encoded(client, seeded):
    response = client.get(f"{API}?format=csv")
    rows = list(csv.reader(io.StringIO(response.text)))
    idx = {name: i for i, name in enumerate(CSV_COLUMNS)}
    for row in rows[1:]:
        assert json.loads(row[idx["payload"]]) == {"dwell": 12.5, "nested": {"a": 1}}
        assert json.loads(row[idx["zone_names"]]) == ["Zone 1", "Zone, 2"]
        assert json.loads(row[idx["track_ids"]]) == [1, 2]
        assert row[idx["dry_run"]] == "false"  # bools lowercase, never "False"


def test_export_csv_bad_format_and_filters_rejected(client, seeded):
    bad_format = client.get(f"{API}?format=xml")
    assert bad_format.status_code == 400
    assert bad_format.json()["error"]["code"] == "validation_failed"

    bad_since = client.get(f"{API}?since=not-a-timestamp")
    assert bad_since.status_code == 400
    assert bad_since.json()["error"]["code"] == "validation_failed"

    bad_until = client.get(f"{API}?until=///")
    assert bad_until.status_code == 400

    bad_limit = client.get(f"{API}?limit=abc")
    assert bad_limit.status_code == 400
    assert bad_limit.json()["error"]["code"] == "validation_failed"

    zero_limit = client.get(f"{API}?limit=0")
    assert zero_limit.status_code == 400


def test_export_matches_events_list(client, seeded):
    """Export rows agree with GET /events for the same filter."""
    listed = client.get("/api/v1/events?camera_id=cam_a&limit=200").json()["items"]
    exported = _jsonl_events(client.get(f"{API}?camera_id=cam_a"))
    assert {item["id"] for item in listed} == {event["id"] for event in exported}
