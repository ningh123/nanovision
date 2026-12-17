"""Unit tests for nanovision.rules.store (CRUD against a tmp SQLite database)."""

import pytest

from nanovision.db import Database
from nanovision.models import Rule
from nanovision.rules.store import RevisionConflict, RuleStore


def make_data(**over) -> dict:
    """A valid intrusion rule document (rectangle zone), tweakable."""
    data = {
        "name": "Back yard",
        "type": "intrusion",
        "camera_id": "cam1",
        "zones": [
            {
                "name": "yard",
                "kind": "rectangle",
                "points": [{"x": 0.1, "y": 0.1}, {"x": 0.9, "y": 0.9}],
            }
        ],
        "severity": "high",
        "objects": ["person"],
        "params": {"clear_after_seconds": 3.0},
    }
    data.update(over)
    return data


@pytest.fixture()
def db(tmp_path):
    database = Database(tmp_path / "rules.db")
    yield database
    database.close()


@pytest.fixture()
def store(db):
    return RuleStore(db)


def codes(exc: ValueError) -> str:
    return str(exc)


class TestCrud:
    def test_create_and_get(self, store):
        rule = store.create(make_data())
        assert rule.id
        assert rule.revision == 1
        assert rule.created_at > 0
        fetched = store.get(rule.id)
        assert fetched is not None
        assert fetched.name == "Back yard"
        assert fetched.zones[0].name == "yard"
        assert fetched.actions[0].type == "banner"  # model default applied

    def test_create_with_explicit_fields_roundtrip(self, store):
        rule = store.create(
            make_data(
                schedule={"timezone": "Asia/Shanghai", "days": [1], "windows": [{"start": "22:00", "end": "06:00"}]},
                params={"clear_after_seconds": 5.0},
                objects=["person", "car"],
                objects_match="all",
                cooldown_scope="subject",
                merge_window_seconds=10.0,
                notes="note",
            )
        )
        fetched = store.get(rule.id)
        assert fetched.schedule.timezone == "Asia/Shanghai"
        assert fetched.schedule.windows[0].start == "22:00"
        assert fetched.objects == ["person", "car"]
        assert fetched.objects_match == "all"
        assert fetched.params == {"clear_after_seconds": 5.0}
        assert fetched.cooldown_scope == "subject"
        assert fetched.merge_window_seconds == 10.0
        assert fetched.notes == "note"

    def test_list_and_count_and_camera_filter(self, store):
        store.create(make_data(name="a", camera_id="cam1"))
        store.create(make_data(name="b", camera_id="cam2"))
        assert store.count() == 2
        assert len(store.list()) == 2
        assert [r.name for r in store.list(camera_id="cam1")] == ["a"]
        assert len(store.list(camera_id="nope")) == 0

    def test_list_for_camera_enabled_only(self, store):
        store.create(make_data(name="on"))
        store.create(make_data(name="off", enabled=False))
        rules = store.list_for_camera("cam1")
        assert [r.name for r in rules] == ["on"]

    def test_update_bumps_revision(self, store):
        rule = store.create(make_data())
        updated = store.update(rule.id, {"name": "Renamed"}, revision=1)
        assert updated.name == "Renamed"
        assert updated.revision == 2
        assert store.get(rule.id).name == "Renamed"

    def test_update_without_revision_param(self, store):
        rule = store.create(make_data())
        updated = store.update(rule.id, {"severity": "low"})
        assert updated.revision == 2
        assert updated.severity == "low"

    def test_update_stale_revision_conflict(self, store):
        rule = store.create(make_data())
        store.update(rule.id, {"name": "x"}, revision=1)
        with pytest.raises(RevisionConflict):
            store.update(rule.id, {"name": "y"}, revision=1)

    def test_update_missing_raises_keyerror(self, store):
        with pytest.raises(KeyError):
            store.update("no-such-rule", {"name": "x"})

    def test_update_invalid_patch_rejected(self, store):
        rule = store.create(make_data())
        with pytest.raises(ValueError) as exc:
            store.update(rule.id, {"zones": []})
        assert "rule.zone_required" in codes(exc.value)
        # failed update leaves the stored rule untouched
        assert store.get(rule.id).revision == 1
        assert len(store.get(rule.id).zones) == 1

    def test_update_server_managed_fields_ignored(self, store):
        rule = store.create(make_data())
        updated = store.update(rule.id, {"revision": 99, "id": "hacked", "name": "ok"})
        assert updated.id == rule.id
        assert updated.revision == 2  # incremented, not patched

    def test_delete_and_delete_for_camera(self, store):
        r1 = store.create(make_data(name="a", camera_id="cam1"))
        store.create(make_data(name="b", camera_id="cam1"))
        store.create(make_data(name="c", camera_id="cam2"))
        store.delete(r1.id)
        assert store.get(r1.id) is None
        assert store.count() == 2
        store.delete_for_camera("cam1")
        assert store.count() == 1
        assert store.list()[0].camera_id == "cam2"

    def test_camera_exists_gate_on_create(self, store):
        with pytest.raises(ValueError) as exc:
            store.create(make_data(), camera_exists=lambda cid: False)
        assert "rule.camera_missing" in codes(exc.value)
        assert store.count() == 0

    def test_create_validates_minimal_camera_offline(self, store):
        rule = store.create({"name": "Watchdog", "type": "camera_offline", "camera_id": "cam1"})
        assert rule.type == "camera_offline"
        assert rule.zones == []
        assert rule.severity == "medium"

    def test_create_collects_all_error_codes(self, store):
        # unknown type means family zone requirements cannot be evaluated yet
        with pytest.raises(ValueError) as exc:
            store.create({})
        message = codes(exc.value)
        for code in ("rule.name_invalid", "rule.type_unknown", "rule.camera_missing"):
            assert code in message
        with pytest.raises(ValueError) as exc:
            store.create({"name": "R", "type": "intrusion", "camera_id": "cam1"})
        assert "rule.zone_required" in codes(exc.value)

    def test_list_returns_rule_model_instances(self, store):
        rule = store.create(make_data())
        assert isinstance(store.get(rule.id), Rule)
