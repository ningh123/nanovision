"""RuleStore v2 field validation.

resolve_mode whitelist, escalation ladder shape/range, pack/template
provenance ids, and registry-driven family validation for the NEW families
through ``RuleStore.create``/``update``.
"""

import pytest

from nanovision.db import Database
from nanovision.rules.registry import register_builtin_families, registry
from nanovision.rules.store import RULE_TYPES, RuleStore

register_builtin_families()

RECT_ZONE = {
    "name": "yard",
    "kind": "rectangle",
    "points": [{"x": 0.1, "y": 0.1}, {"x": 0.9, "y": 0.9}],
}


@pytest.fixture()
def store(tmp_path):
    database = Database(tmp_path / "store-v2.db")
    yield RuleStore(database)
    database.close()


def codes(exc: ValueError) -> str:
    return str(exc)


def make_data(**over) -> dict:
    data = {
        "name": "Presence rule",
        "type": "presence",
        "camera_id": "cam1",
        "zones": [dict(RECT_ZONE)],
        "params": {"clear_after_seconds": 2.0},
    }
    data.update(over)
    return data


class TestResolveModeValidation:
    def test_valid_modes(self, store):
        assert store.validate(make_data(resolve_mode="auto")) == []
        assert store.validate(make_data(resolve_mode="manual")) == []

    def test_invalid_mode_code(self, store):
        issues = store.validate(make_data(resolve_mode="never"))
        assert [i["code"] for i in issues] == ["rule.resolve_mode_invalid"]
        issues = store.validate(make_data(resolve_mode="Auto"))
        assert [i["code"] for i in issues] == ["rule.resolve_mode_invalid"]
        issues = store.validate(make_data(resolve_mode=None))
        assert [i["code"] for i in issues] == ["rule.resolve_mode_invalid"]

    def test_default_is_manual_on_create(self, store):
        rule = store.create(make_data())
        assert rule.resolve_mode == "manual"
        rule = store.create(make_data(resolve_mode="auto"))
        assert rule.resolve_mode == "auto"


class TestEscalationValidation:
    VALID = [{"after_seconds": 30, "severity": "critical"}]

    def test_valid_ladder(self, store):
        issues = store.validate(make_data(escalation=self.VALID))
        assert issues == []

    def test_not_a_list(self, store):
        issues = store.validate(make_data(escalation={"after_seconds": 5, "severity": "high"}))
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]

    def test_entry_not_object(self, store):
        issues = store.validate(make_data(escalation=["high"]))
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]

    def test_unknown_keys_rejected(self, store):
        issues = store.validate(
            make_data(escalation=[{"after_seconds": 5, "severity": "high", "bogus": 1}])
        )
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]

    @pytest.mark.parametrize("bad", [0, -1, 1.5, "5", True, None])
    def test_bad_after_seconds(self, store, bad):
        issues = store.validate(make_data(escalation=[{"after_seconds": bad, "severity": "high"}]))
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]

    def test_after_seconds_upper_bound(self, store):
        issues = store.validate(
            make_data(escalation=[{"after_seconds": 86401, "severity": "high"}])
        )
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]
        assert (
            store.validate(make_data(escalation=[{"after_seconds": 86400, "severity": "high"}]))
            == []
        )

    @pytest.mark.parametrize("bad", ["ultra", "", None, 5])
    def test_bad_severity(self, store, bad):
        issues = store.validate(make_data(escalation=[{"after_seconds": 5, "severity": bad}]))
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]

    def test_max_four_entries(self, store):
        ladder = [{"after_seconds": i + 1, "severity": "high"} for i in range(4)]
        assert store.validate(make_data(escalation=ladder)) == []
        ladder = [{"after_seconds": i + 1, "severity": "high"} for i in range(5)]
        issues = store.validate(make_data(escalation=ladder))
        assert [i["code"] for i in issues] == ["rule.escalation_invalid"]

    def test_create_rejects_and_collects(self, store):
        with pytest.raises(ValueError) as exc:
            store.create(make_data(escalation=[{"after_seconds": 0, "severity": "huge"}]))
        assert "rule.escalation_invalid" in codes(exc.value)

    def test_escalation_round_trip(self, store):
        rule = store.create(
            make_data(
                resolve_mode="auto",
                escalation=[
                    {"after_seconds": 30, "severity": "critical"},
                    {"after_seconds": 10, "severity": "high"},
                ],
            )
        )
        assert [(e.after_seconds, e.severity) for e in rule.escalation] == [
            (30, "critical"),
            (10, "high"),
        ]
        updated = store.update(rule.id, {"escalation": []})
        assert updated.escalation == []


class TestPackTemplateIds:
    @pytest.mark.parametrize("good", [None, "ppe", "pack.health", "tpl.ppe_missing.v1", "a" * 64])
    def test_valid_ids(self, store, good):
        assert store.validate(make_data(pack_id=good, template_id=good)) == []

    @pytest.mark.parametrize("bad", ["", "UPPER", "-lead", 1.0, "a" * 65, "has space", "x/y"])
    def test_invalid_ids(self, store, bad):
        issues = store.validate(make_data(pack_id=bad))
        assert [i["code"] for i in issues] == ["rule.pack_id_invalid"]
        issues = store.validate(make_data(template_id=bad))
        assert [i["code"] for i in issues] == ["rule.pack_id_invalid"]

    def test_ids_round_trip(self, store):
        rule = store.create(make_data(pack_id="ppe", template_id="tpl.ppe_missing.v1"))
        fetched = store.get(rule.id)
        assert fetched.pack_id == "ppe"
        assert fetched.template_id == "tpl.ppe_missing.v1"


class TestRegistryDrivenFamilies:
    def test_new_family_create_end_to_end(self, store):
        rule = store.create(
            make_data(
                type="no_parking",
                severity="high",
                resolve_mode="auto",
                objects=["car"],
                params={"objects": ["car"], "dwell_seconds": 60.0, "clear_after_seconds": 10.0},
            )
        )
        assert rule.type == "no_parking"
        assert rule.params["dwell_seconds"] == 60.0

    def test_new_family_unknown_param(self, store):
        issues = store.validate(make_data(type="presence", params={"parking_spot": 1}))
        assert [i["code"] for i in issues] == ["rule.unknown_param"]

    def test_new_family_param_range(self, store):
        issues = store.validate(make_data(type="no_parking", params={"dwell_seconds": 0.5}))
        assert [i["code"] for i in issues] == ["rule.param_range"]
        issues = store.validate(make_data(type="object_removed", params={"baseline_seconds": 0.0}))
        assert [i["code"] for i in issues] == ["rule.param_range"]

    def test_new_family_zone_requirements(self, store):
        issues = store.validate(make_data(type="counting", zones=[], params={}))
        assert [i["code"] for i in issues] == ["rule.zone_required"]
        issues = store.validate(make_data(type="zone_count", zones=[], params={}))
        assert issues == []  # 0 zones = full frame, allowed
        issues = store.validate(make_data(type="hotspot", zones=[dict(RECT_ZONE)] * 2, params={}))
        assert [i["code"] for i in issues] == ["rule.zone_limit"]

    def test_rule_types_alias_matches_registry(self):
        assert isinstance(RULE_TYPES, frozenset)
        assert RULE_TYPES == frozenset(registry.types())
        assert "presence" in RULE_TYPES and "hotspot" in RULE_TYPES
        assert "intrusion" in RULE_TYPES

    def test_update_revalidates_merged_document(self, store):
        rule = store.create(make_data())
        with pytest.raises(ValueError) as exc:
            store.update(rule.id, {"resolve_mode": "sometimes"})
        assert "rule.resolve_mode_invalid" in codes(exc.value)
        updated = store.update(
            rule.id,
            {"resolve_mode": "auto", "escalation": [{"after_seconds": 30, "severity": "critical"}]},
        )
        assert updated.resolve_mode == "auto"
        assert updated.escalation[0].severity == "critical"
