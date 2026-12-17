"""Unit tests for the SQLite event store."""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest

from nanovision.db import Database
from nanovision.events.store import EventStore
from nanovision.models import Event

BASE = 1_700_000_000.0  # fixed epoch for deterministic ordering tests


def make_store(tmp_path) -> EventStore:
    return EventStore(Database(tmp_path / "events.db"))


def make_event(index: int = 0, **overrides) -> Event:
    defaults: dict = {
        "type": "intrusion",
        "severity": "medium",
        "title": f"event {index}",
        "camera_id": "cam-1",
        "camera_name": "Front",
        "rule_id": "rule-1",
        "rule_name": "Perimeter",
        "zone_names": ["zone-a"],
        "track_ids": [1, 2],
        "payload": {"hits": index},
        "started_at": BASE + index,
    }
    defaults.update(overrides)
    return Event(**defaults)


def parse_iso_utc(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC).timestamp()


# --------------------------------------------------------------------------
# CRUD round-trip
# --------------------------------------------------------------------------


def test_create_get_roundtrip(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(1))
    assert event.id
    fetched = store.get(event.id)
    assert fetched is not None
    assert fetched.model_dump() == event.model_dump()
    # JSON columns survived the round trip
    assert fetched.zone_names == ["zone-a"]
    assert fetched.track_ids == [1, 2]
    assert fetched.payload == {"hits": 1}
    assert store.get("missing-id") is None


def test_update_full_row(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(2))
    event.title = "renamed"
    event.state = "acked"
    event.severity = "critical"
    event.payload["extra"] = True
    event.track_ids = [9]
    event.snapshot_path = "snapshots/evidence/x.jpg"
    store.update(event)

    fetched = store.get(event.id)
    assert fetched is not None
    assert fetched.model_dump() == event.model_dump()


def test_update_missing_raises_keyerror(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(KeyError):
        store.update(make_event(0))


# --------------------------------------------------------------------------
# State machine
# --------------------------------------------------------------------------


def test_end_is_idempotent(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(0))

    ended = store.end(event.id, BASE + 100)
    assert ended is not None and ended.ended_at == BASE + 100

    # second end() must not overwrite the first stamp
    again = store.end(event.id, BASE + 200)
    assert again is not None and again.ended_at == BASE + 100
    assert store.end("missing-id", BASE) is None


def test_ack_and_close_state_machine(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(0))

    acked = store.ack(event.id)
    assert acked is not None and acked.state == "acked"
    first_ack_at = acked.ack_at
    assert first_ack_at is not None

    # idempotent: re-ack keeps the original timestamp
    re_acked = store.ack(event.id)
    assert re_acked is not None and re_acked.ack_at == first_ack_at

    closed = store.close(event.id)
    assert closed is not None and closed.state == "closed"
    first_closed_at = closed.closed_at
    assert first_closed_at is not None
    # closing backfills ended_at when the engine never stamped it
    assert closed.ended_at == first_closed_at

    # closed is terminal for ack; re-close keeps timestamps
    assert store.ack(event.id).state == "closed"
    assert store.close(event.id).closed_at == first_closed_at

    assert store.ack("missing-id") is None
    assert store.close("missing-id") is None


# --------------------------------------------------------------------------
# Query filters + pagination
# --------------------------------------------------------------------------


@pytest.fixture()
def seeded_store(tmp_path):
    store = make_store(tmp_path)
    store.create(make_event(10, severity="medium", state="open"))  # BASE+10
    store.create(make_event(20, severity="high", state="open"))  # BASE+20
    store.create(
        make_event(30, camera_id="cam-2", camera_name="Back", severity="high", state="acked")
    )  # BASE+30
    store.create(
        make_event(40, kind="health", severity="critical", state="closed", rule_id="",
                   rule_name="")
    )  # BASE+40
    return store


def test_query_filter_camera(seeded_store):
    events, cursor = seeded_store.query(camera_id="cam-1")
    assert [e.started_at for e in events] == [BASE + 40, BASE + 20, BASE + 10]
    assert cursor is None


def test_query_filter_severity_single_and_list(seeded_store):
    events, _ = seeded_store.query(severity="high")
    assert [e.started_at for e in events] == [BASE + 30, BASE + 20]

    events, _ = seeded_store.query(severity="high,critical")
    assert [e.started_at for e in events] == [BASE + 40, BASE + 30, BASE + 20]

    events, _ = seeded_store.query(severity="high, critical")  # spaces tolerated
    assert len(events) == 3


def test_query_filter_state_kind(seeded_store):
    assert [e.started_at for e in seeded_store.query(state="acked")[0]] == [BASE + 30]
    assert [e.started_at for e in seeded_store.query(kind="health")[0]] == [BASE + 40]


def test_query_filter_rule(seeded_store):
    events, _ = seeded_store.query(rule_id="rule-1")
    assert len(events) == 3
    events, _ = seeded_store.query(rule_id="rule-x")
    assert events == []


def test_query_filter_since_until(seeded_store):
    events, _ = seeded_store.query(since=BASE + 25)
    assert [e.started_at for e in events] == [BASE + 40, BASE + 30]

    events, _ = seeded_store.query(until=BASE + 20)
    assert [e.started_at for e in events] == [BASE + 20, BASE + 10]

    events, _ = seeded_store.query(since=BASE + 15, until=BASE + 35)
    assert [e.started_at for e in events] == [BASE + 30, BASE + 20]


def test_query_pagination_walk_no_dupes(tmp_path):
    store = make_store(tmp_path)
    for i in range(7):
        store.create(make_event(i))

    collected: list[float] = []
    cursor = None
    pages = 0
    while True:
        events, cursor = store.query(limit=2, cursor=cursor)
        collected.extend(e.started_at for e in events)
        pages += 1
        if cursor is None:
            break

    assert collected == [BASE + i for i in range(6, -1, -1)]  # newest first
    assert len(collected) == len(set(collected))  # no dupes
    assert pages == 4


def test_query_pagination_with_tied_timestamps(tmp_path):
    store = make_store(tmp_path)
    for suffix in ("a", "b", "c"):
        store.create(make_event(0, title=suffix))
    # ids are uuidv7: deterministic tie-break is id DESC; walking must not dupe
    collected: list[str] = []
    cursor = None
    while True:
        events, cursor = store.query(limit=1, cursor=cursor)
        collected.extend(e.id for e in events)
        if cursor is None:
            break
    assert len(collected) == 3
    assert len(set(collected)) == 3


def test_query_limit_clamped_and_bad_cursor(tmp_path):
    store = make_store(tmp_path)
    for i in range(3):
        store.create(make_event(i))
    events, _ = store.query(limit=0)
    assert len(events) == 1  # clamped up to 1
    events, _ = store.query(limit=10_000)
    assert len(events) == 3  # clamped down (max 200)

    with pytest.raises(ValueError):
        store.query(cursor="not-a-cursor")


# --------------------------------------------------------------------------
# count_open / delete_for_camera
# --------------------------------------------------------------------------


def test_count_open(tmp_path):
    store = make_store(tmp_path)
    store.create(make_event(0, state="open"))
    store.create(make_event(1, state="open"))
    store.create(make_event(2, state="acked"))
    store.create(make_event(3, state="closed"))
    assert store.count_open() == 2


def test_delete_for_camera(tmp_path):
    store = make_store(tmp_path)
    store.create(make_event(0, camera_id="cam-1"))
    store.create(make_event(1, camera_id="cam-1"))
    store.create(make_event(2, camera_id="cam-2"))

    store.delete_for_camera("cam-1")
    events, _ = store.query()
    assert [e.camera_id for e in events] == ["cam-2"]


# --------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------


def _iso(value: float) -> str:
    from nanovision.clock import iso
    from nanovision.models import datetime_from_unix

    return iso(datetime_from_unix(value))


def test_stats_buckets_and_totals(tmp_path):
    store = make_store(tmp_path)
    now = time.time()
    # bucket 23 (last, hourly): four events; bucket 13: one event
    store.create(make_event(0, severity="high", started_at=now - 1800))
    store.create(make_event(1, severity="medium", started_at=now - 1700))
    store.create(make_event(2, severity="medium", started_at=now - 1600))
    store.create(make_event(3, severity="low", started_at=now - 1500))
    store.create(make_event(4, severity="medium", started_at=now - 37_800))

    stats = store.stats(hours=24)
    assert stats["hours"] == 24
    assert stats["total"] == 5
    assert len(stats["buckets"]) == 24

    buckets = stats["buckets"]
    # hourly buckets, oldest first
    for i in range(23):
        assert parse_iso_utc(buckets[i + 1]["from"]) == parse_iso_utc(buckets[i]["to"])
    for bucket in buckets:
        assert parse_iso_utc(bucket["to"]) - parse_iso_utc(bucket["from"]) == pytest.approx(3600.0)

    last = buckets[-1]
    assert last["total"] == 4
    assert last["by_severity"] == {
        "info": 0, "low": 1, "medium": 2, "high": 1, "critical": 0,
    }
    assert buckets[13]["total"] == 1
    assert sum(b["total"] for b in buckets) == 5
    assert sum(sum(b["by_severity"].values()) for b in buckets) == 5

    by_camera = {c["camera_id"]: c["count"] for c in stats["by_camera"]}
    assert by_camera == {"cam-1": 5}


def test_stats_by_camera_top10_sorted(tmp_path):
    store = make_store(tmp_path)
    now = time.time()
    for i in range(4):
        store.create(make_event(i, camera_id="cam-busy", camera_name="Busy",
                                started_at=now - 100 - i))
    store.create(make_event(10, camera_id="cam-quiet", camera_name="Quiet",
                            started_at=now - 100))

    stats = store.stats(hours=24)
    assert stats["by_camera"] == [
        {"camera_id": "cam-busy", "camera_name": "Busy", "count": 4},
        {"camera_id": "cam-quiet", "camera_name": "Quiet", "count": 1},
    ]


def test_stats_window_shapes(tmp_path):
    store = make_store(tmp_path)
    now = time.time()
    store.create(make_event(0, started_at=now - 1800))  # ~30min ago
    store.create(make_event(1, started_at=now - 37_800))  # ~10.5h ago
    store.create(make_event(2, started_at=now - 100_000))  # ~27.8h ago

    # 7d window: 24 buckets of 7h; the ~27.8h-old event lands inside
    stats = store.stats(hours=168)
    assert stats["hours"] == 168
    assert len(stats["buckets"]) == 24
    assert stats["total"] == 3
    span = parse_iso_utc(stats["buckets"][0]["to"]) - parse_iso_utc(stats["buckets"][0]["from"])
    assert span == pytest.approx(7 * 3600.0)

    # 2h window: 2 hourly buckets; only the ~30min-old event fits
    stats = store.stats(hours=2)
    assert len(stats["buckets"]) == 2
    assert stats["total"] == 1
    assert stats["buckets"][-1]["total"] == 1
