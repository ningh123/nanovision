"""Edge cases for EventStore (events/store.py): purge boundary equality with
a camera scoping combination, and keyset cursor stability when newer events
are inserted mid-pagination.
"""

from __future__ import annotations

from nanovision.events.store import EventStore
from nanovision.models import Event


def _event(event_id: str, camera_id: str, started_at: float, rule_id="rule_1") -> Event:
    return Event(
        id=event_id,
        kind="rule",
        type="intrusion",
        severity="medium",
        state="open",
        title=f"E {event_id}",
        camera_id=camera_id,
        camera_name="Cam",
        rule_id=rule_id,
        rule_name="Rule",
        started_at=started_at,
    )


def test_purge_camera_scoped_boundary_equality(tmp_path):
    from nanovision.db import Database

    store = EventStore(Database(tmp_path / "ev.db"))
    store.create(_event("ev-a", "cam1", 100.0))
    store.create(_event("ev-b", "cam1", 200.0))  # exactly at the cutoff
    store.create(_event("ev-c", "cam2", 100.0))  # old, but another camera

    deleted, ids = store.purge(older_than_ts=200.0, camera_id="cam1")
    # Strict `<`: ev-b at exactly 200.0 survives; ev-c belongs to cam2.
    assert deleted == 1
    assert ids == ["ev-a"]
    assert [e.id for e in store.query(limit=10)[0]] == ["ev-b", "ev-c"]
    # Re-run is a no-op; widening the cutoff deletes the boundary row.
    assert store.purge(older_than_ts=200.0, camera_id="cam1") == (0, [])
    assert store.purge(older_than_ts=200.0001, camera_id="cam1")[0] == 1


def test_cursor_stable_when_new_events_inserted_mid_walk(tmp_path):
    from nanovision.db import Database

    store = EventStore(Database(tmp_path / "ev.db"))
    for i in range(10):
        store.create(_event(f"ev-old-{i:02d}", "cam1", 100.0 + i))

    page1, cursor = store.query(limit=3)
    assert [e.started_at for e in page1] == [109.0, 108.0, 107.0]

    # Newer events arrive while the client holds the cursor.
    store.create(_event("ev-new-1", "cam1", 200.0))
    store.create(_event("ev-new-2", "cam1", 201.0))

    # The cursor position is keyset-based: the new (newer) rows must NOT be
    # injected into later pages, and no old row may repeat.
    pages = [page1]
    while cursor is not None:
        page, cursor = store.query(limit=3, cursor=cursor)
        pages.append(page)
    walked = [e.id for page in pages for e in page]
    assert walked == [f"ev-old-{i:02d}" for i in range(9, -1, -1)]  # exact old order
    # A fresh query (no cursor) sees the new events at the head.
    fresh, _ = store.query(limit=3)
    assert [e.id for e in fresh] == ["ev-new-2", "ev-new-1", "ev-old-09"]
