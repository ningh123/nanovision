"""Unit tests: pipeline contributor merge writes exactly one event row.

``AnalysisEngine._handle_contributor`` merges new track ids into an open
event during the rule-engine merge window. Each accepted merge must persist
exactly one ``EventStore.update`` row write; a contributor whose tracks are
already merged must not write at all.
"""

import threading
from types import SimpleNamespace

import pytest

from nanovision.config import Settings
from nanovision.inference.pipeline import AnalysisEngine
from nanovision.models import Event

pytest.importorskip("nanovision.cameras.source", reason="capture module not available")


# ---------------------------------------------------------------------------
# Minimal fakes (only what _handle_contributor / _process_outcome touch)
# ---------------------------------------------------------------------------


class _FakeRegistry:
    def get(self, camera_id):
        return None

    def list(self):
        return []


class _FakeRuleStore:
    def list_for_camera(self, camera_id):
        return []


class _RecordingEventStore:
    """EventStore double that counts full-row updates."""

    def __init__(self):
        self._lock = threading.Lock()
        self.events: dict[str, Event] = {}
        self.update_calls = 0

    def create(self, event):
        with self._lock:
            self.events[event.id] = event
        return event

    def get(self, event_id):
        with self._lock:
            return self.events.get(event_id)

    def update(self, event):
        with self._lock:
            self.update_calls += 1
            self.events[event.id] = event

    def update_fields(self, event_id, fields):
        # Contributors land via the targeted-update path; count it
        # the same as a full-row update.
        with self._lock:
            event = self.events.get(event_id)
            if event is None:
                return None
            self.update_calls += 1
            if "track_ids" in fields:
                event.track_ids = fields["track_ids"]
            if "payload" in fields:
                event.payload = fields["payload"]
            self.events[event_id] = event
            return event


class _FakeBus:
    def __init__(self):
        self.messages: list[dict] = []

    def publish_threadsafe(self, message):
        self.messages.append(dict(message))


class _FakeStreamHub:
    def update_jpeg(self, camera_id, jpeg, ts):
        pass

    def update_raw(self, camera_id, jpeg, ts):
        pass

    def clients(self, camera_id):
        return 0


def _engine(store: _RecordingEventStore) -> AnalysisEngine:
    settings = Settings(data_dir="/tmp/nanovision-merge-test", model="mock", device="cpu")
    return AnalysisEngine(settings, _FakeRegistry(), _FakeRuleStore(), store, _FakeBus(), _FakeStreamHub())


def _open_event(track_ids) -> Event:
    return Event(
        type="intrusion",
        title="merge test",
        camera_id="cam-1",
        camera_name="Cam One",
        rule_id="rule-1",
        rule_name="Rule One",
        track_ids=list(track_ids),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_merge_updates_exactly_one_row() -> None:
    store = _RecordingEventStore()
    event = store.create(_open_event([1]))
    engine = _engine(store)

    engine._handle_contributor({"event_id": event.id, "track_ids": [2, 3]})

    assert store.update_calls == 1, "one accepted merge must be exactly one row update"
    merged = store.get(event.id)
    assert merged.track_ids == [1, 2, 3]


def test_process_outcome_with_two_contributors_updates_each_merge_once() -> None:
    store = _RecordingEventStore()
    event_a = store.create(_open_event([1]))
    event_b = store.create(_open_event([7]))
    engine = _engine(store)

    # Duck-typed outcome: _process_outcome only reads raised/ended/contributors.
    outcome = SimpleNamespace(raised=[], ended=[], contributors=[
        {"event_id": event_a.id, "track_ids": [2]},
        {"event_id": event_b.id, "track_ids": [8, 9]},
    ])
    engine._process_outcome(None, None, outcome, b"")

    assert store.update_calls == 2, "one row update per merged event"
    assert store.get(event_a.id).track_ids == [1, 2]
    assert store.get(event_b.id).track_ids == [7, 8, 9]


def test_noop_merge_writes_no_row() -> None:
    store = _RecordingEventStore()
    event = store.create(_open_event([1, 2]))
    engine = _engine(store)

    engine._handle_contributor({"event_id": event.id, "track_ids": [2]})

    assert store.update_calls == 0, "duplicate contributor must not rewrite the row"
    assert store.get(event.id).track_ids == [1, 2]


def test_merge_publishes_event_updated() -> None:
    store = _RecordingEventStore()
    event = store.create(_open_event([1]))
    engine = _engine(store)

    engine._handle_contributor({"event_id": event.id, "track_ids": [5]})

    updated = [m for m in engine._bus.messages if m.get("type") == "event.updated"]
    assert len(updated) == 1
    assert updated[0]["event"]["track_ids"] == [1, 5]


def test_contributor_for_unknown_event_is_ignored() -> None:
    store = _RecordingEventStore()
    engine = _engine(store)
    engine._handle_contributor({"event_id": "missing", "track_ids": [1]})
    assert store.update_calls == 0
