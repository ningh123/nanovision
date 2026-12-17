"""Event store v2: resolved lifecycle, comma state filters, purge, batch ops.

Covers the v2 store-level behavior.
"""

from __future__ import annotations

import time

from nanovision.db import Database
from nanovision.events.store import EventStore
from nanovision.models import Event

BASE = 1_700_000_000.0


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
        "started_at": BASE + index,
    }
    defaults.update(overrides)
    return Event(**defaults)


# --------------------------------------------------------------------------
# resolve()
# --------------------------------------------------------------------------


def test_resolve_moves_open_to_resolved(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(0))

    resolved = store.resolve(event.id, at=BASE + 100)
    assert resolved is not None
    assert resolved.state == "resolved"
    assert resolved.ended_at == BASE + 100
    assert resolved.closed_at == BASE + 100


def test_resolve_stamps_ended_at_only_when_null(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(0, ended_at=BASE + 5))

    resolved = store.resolve(event.id, at=BASE + 100)
    assert resolved is not None
    assert resolved.ended_at == BASE + 5  # engine timestamp preserved
    assert resolved.closed_at == BASE + 100


def test_resolve_is_idempotent(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(0))

    first = store.resolve(event.id, at=BASE + 100)
    assert first is not None and first.state == "resolved"

    again = store.resolve(event.id, at=BASE + 999)
    assert again is not None
    assert again.state == "resolved"
    assert again.closed_at == BASE + 100  # first stamp wins
    assert again.ended_at == BASE + 100


def test_resolve_is_noop_on_terminal_states(tmp_path):
    store = make_store(tmp_path)

    ev_acked = store.create(make_event(1))
    store.ack(ev_acked.id)
    resolved = store.resolve(ev_acked.id, at=BASE + 50)
    assert resolved is not None
    assert resolved.state == "acked"  # resolve applies to open only
    assert resolved.closed_at is None

    ev_closed = store.create(make_event(2))
    store.close(ev_closed.id)
    resolved = store.resolve(ev_closed.id, at=BASE + 50)
    assert resolved is not None
    assert resolved.state == "closed"
    assert store.resolve(ev_closed.id).state == "closed"

    ev_resolved = store.create(make_event(3))
    store.resolve(ev_resolved.id, at=BASE + 10)
    assert store.resolve(ev_resolved.id, at=BASE + 20).closed_at == BASE + 10


def test_resolve_unknown_id_returns_none(tmp_path):
    store = make_store(tmp_path)
    assert store.resolve("missing-id") is None


def test_resolve_defaults_to_now(tmp_path):
    store = make_store(tmp_path)
    event = store.create(make_event(0))
    before = time.time()
    resolved = store.resolve(event.id)
    after = time.time()
    assert resolved is not None and resolved.closed_at is not None
    assert before <= resolved.closed_at <= after


def test_count_open_excludes_resolved(tmp_path):
    store = make_store(tmp_path)
    e1 = store.create(make_event(0, state="open"))
    store.create(make_event(1, state="open"))
    store.resolve(e1.id)
    store.create(make_event(2, state="acked"))
    store.create(make_event(3, state="closed"))
    assert store.count_open() == 1


def test_query_state_comma_list(tmp_path):
    store = make_store(tmp_path)
    e_open = store.create(make_event(10, state="open"))
    e_resolved = store.create(make_event(20, state="open"))
    store.create(make_event(30, state="acked"))
    store.resolve(e_resolved.id, at=BASE + 21)

    events, _ = store.query(state="resolved")
    assert [e.id for e in events] == [e_resolved.id]

    events, _ = store.query(state="open,resolved")
    assert {e.id for e in events} == {e_open.id, e_resolved.id}

    events, _ = store.query(state="open, resolved")  # spaces tolerated
    assert {e.id for e in events} == {e_open.id, e_resolved.id}

    events, _ = store.query(state="open,acked,closed,resolved")
    assert len(events) == 3  # no closed events exist


def test_stats_unaffected_by_resolved_state(tmp_path):
    store = make_store(tmp_path)
    now = time.time()
    event = store.create(make_event(0, severity="high", started_at=now - 60))
    store.create(make_event(1, severity="low", started_at=now - 30))
    before = store.stats(hours=1)
    store.resolve(event.id)
    after = store.stats(hours=1)
    assert after["total"] == before["total"] == 2
    assert after["buckets"][-1]["by_severity"]["high"] == 1


# --------------------------------------------------------------------------
# ack_many / close_many / resolve_many
# --------------------------------------------------------------------------


def test_ack_many_mixed_ids(tmp_path):
    store = make_store(tmp_path)
    e1 = store.create(make_event(0))
    e2 = store.create(make_event(1))

    result = store.ack_many([e1.id, e2.id, "missing-id"])
    assert result["updated"] == 2
    assert result["failed"] == [{"id": "missing-id", "error": "event not found"}]
    assert {e.id for e in result["events"]} == {e1.id, e2.id}
    assert all(e.state == "acked" for e in result["events"])


def test_close_many_each_id_independent(tmp_path):
    store = make_store(tmp_path)
    ids = [store.create(make_event(i)).id for i in range(3)]

    result = store.close_many(ids + ["nope"])
    assert result["updated"] == 3
    assert len(result["failed"]) == 1
    assert all(e.state == "closed" for e in result["events"])

    # Idempotent re-application still counts as processed, no failures.
    again = store.close_many(ids)
    assert again["updated"] == 3 and again["failed"] == []


def test_resolve_many_skips_nothing_and_is_idempotent(tmp_path):
    store = make_store(tmp_path)
    e1 = store.create(make_event(0))
    e2 = store.create(make_event(1, state="acked"))  # terminal for resolve

    result = store.resolve_many([e1.id, e2.id])
    assert result["updated"] == 2  # no-ops still processed
    resolved = {e.id: e for e in result["events"]}
    assert resolved[e1.id].state == "resolved"
    assert resolved[e2.id].state == "acked"  # untouched
    assert result["failed"] == []


def test_many_accepts_any_iterable(tmp_path):
    store = make_store(tmp_path)
    e1 = store.create(make_event(0))
    e2 = store.create(make_event(1))
    result = store.ack_many(iter([e1.id, e2.id]))
    assert result["updated"] == 2


def test_many_empty_input(tmp_path):
    store = make_store(tmp_path)
    for op in (store.ack_many, store.close_many, store.resolve_many):
        result = op([])
        assert result == {"updated": 0, "failed": [], "events": []}


# --------------------------------------------------------------------------
# purge()
# --------------------------------------------------------------------------


def test_purge_deletes_only_older_rows(tmp_path):
    store = make_store(tmp_path)
    old_ids = [store.create(make_event(i)).id for i in range(5)]
    keep_id = store.create(make_event(100)).id  # newer than cutoff

    cutoff = BASE + 5
    count, ids = store.purge(cutoff)
    assert count == 5
    assert set(ids) == set(old_ids)
    remaining, _ = store.query()
    assert [e.id for e in remaining] == [keep_id]

    # Boundary is strict: started_at == cutoff survives.
    boundary = store.create(make_event(5))  # started_at == BASE + 5
    count, ids = store.purge(BASE + 5)
    assert count == 0 and ids == []
    assert store.get(boundary.id) is not None


def test_purge_camera_scoped(tmp_path):
    store = make_store(tmp_path)
    store.create(make_event(0, camera_id="cam-1"))
    store.create(make_event(1, camera_id="cam-1"))
    store.create(make_event(2, camera_id="cam-2"))

    count, ids = store.purge(BASE + 100, camera_id="cam-1")
    assert count == 2
    events, _ = store.query()
    assert [e.camera_id for e in events] == ["cam-2"]


def test_purge_batched_over_500_rows(tmp_path):
    store = make_store(tmp_path)
    total = 1200
    for i in range(total):
        store.create(make_event(i))

    count, ids = store.purge(BASE + total, batch=500)
    assert count == total
    assert len(ids) == total
    assert len(set(ids)) == total
    assert store.count_open() == 0
    assert store.query()[0] == []


def test_purge_nothing_to_do(tmp_path):
    store = make_store(tmp_path)
    assert store.purge(BASE - 1000) == (0, [])


def test_purge_batch_size_clamped(tmp_path):
    store = make_store(tmp_path)
    store.create(make_event(0))
    # batch < 1 must not loop forever
    count, ids = store.purge(BASE + 10, batch=0)
    assert count == 1 and len(ids) == 1
