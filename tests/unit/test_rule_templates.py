"""Rule template contract tests.

The 9 classic template ids/defaults are exactly stable; the 9 additional
templates are valid through ``RuleStore.validate`` and carry pack/needs_zone
hints plus resolve_mode/escalation defaults.
"""

from nanovision.db import Database
from nanovision.rules.store import RuleStore
from nanovision.rules.templates import RULE_TEMPLATES, template_by_id

LEGACY_IDS = [
    "tpl.intrusion.v1",
    "tpl.line_crossing.v1",
    "tpl.loitering.v1",
    "tpl.dwell.v1",
    "tpl.region_entrance.v1",
    "tpl.region_exit.v1",
    "tpl.crowd_density.v1",
    "tpl.absence.v1",
    "tpl.camera_offline.v1",
]

NEW_IDS = [
    "tpl.presence.v1",
    "tpl.zone_count.v1",
    "tpl.counting.v1",
    "tpl.object_left.v1",
    "tpl.object_removed.v1",
    "tpl.no_parking.v1",
    "tpl.ppe_missing.v1",
    "tpl.smoking.v1",
    "tpl.hotspot.v1",
]

LINE_ZONE = {
    "name": "fence",
    "kind": "line",
    "points": [{"x": 0.1, "y": 0.5}, {"x": 0.9, "y": 0.5}],
    "width": 0.02,
}
RECT_ZONE = {
    "name": "yard",
    "kind": "rectangle",
    "points": [{"x": 0.1, "y": 0.1}, {"x": 0.9, "y": 0.9}],
}


def _zones_for(tpl: dict) -> list[dict]:
    if tpl["type"] in ("line_crossing", "counting"):
        return [dict(LINE_ZONE)]
    if tpl["type"] == "camera_offline":
        return []
    return [dict(RECT_ZONE)]


class TestLegacyTemplates:
    def test_legacy_ids_unchanged(self):
        ids = [tpl["id"] for tpl in RULE_TEMPLATES[:9]]
        assert ids == LEGACY_IDS

    def test_legacy_defaults_unchanged(self):
        # Pinned defaults (front-end rule form relies on these values).
        by_id = {tpl["id"]: tpl for tpl in RULE_TEMPLATES}
        assert by_id["tpl.intrusion.v1"]["defaults"] == {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 2.0,
            "cooldown_seconds": 30.0,
            "severity": "high",
            "params": {"clear_after_seconds": 2.0},
        }
        assert by_id["tpl.crowd_density.v1"]["defaults"]["params"] == {
            "count_threshold": 3,
            "clear_after_seconds": 10.0,
        }
        assert by_id["tpl.camera_offline.v1"]["defaults"]["severity"] == "critical"

    def test_legacy_template_count(self):
        assert len(RULE_TEMPLATES) == 18  # 9 legacy + 9 new


class TestNewTemplates:
    def test_new_ids_present(self):
        ids = {tpl["id"] for tpl in RULE_TEMPLATES}
        for tpl_id in NEW_IDS:
            assert tpl_id in ids

    def test_new_templates_validate_cleanly(self, tmp_path):
        db = Database(tmp_path / "tpl.db")
        store = RuleStore(db)
        for tpl in RULE_TEMPLATES:
            doc = {
                "name": tpl["name"],
                "type": tpl["type"],
                "camera_id": "cam1",
                "zones": _zones_for(tpl),
                **tpl["defaults"],
            }
            issues = store.validate(doc)
            errors = [i for i in issues if i["severity"] == "error"]
            assert errors == [], (tpl["id"], errors)
            created = store.create(doc)
            assert created.type == tpl["type"]
        db.close()

    def test_pack_and_zone_hints(self):
        by_id = {tpl["id"]: tpl for tpl in RULE_TEMPLATES}
        for tpl_id in NEW_IDS:
            tpl = by_id[tpl_id]
            assert "pack" in tpl and "needs_zone" in tpl, tpl_id
        assert by_id["tpl.ppe_missing.v1"]["pack"] == "ppe"
        assert by_id["tpl.smoking.v1"]["pack"] == "smoking"
        assert by_id["tpl.no_parking.v1"]["pack"] == "parking"
        assert by_id["tpl.counting.v1"]["pack"] == "footfall"
        assert by_id["tpl.hotspot.v1"]["pack"] == "footfall"
        assert by_id["tpl.zone_count.v1"]["needs_zone"] is False
        assert by_id["tpl.hotspot.v1"]["needs_zone"] is False
        assert by_id["tpl.counting.v1"]["needs_zone"] is True

    def test_resolve_mode_and_escalation_defaults(self):
        by_id = {tpl["id"]: tpl for tpl in RULE_TEMPLATES}
        assert by_id["tpl.no_parking.v1"]["defaults"]["resolve_mode"] == "auto"
        assert by_id["tpl.no_parking.v1"]["defaults"]["severity"] == "high"
        assert by_id["tpl.presence.v1"]["defaults"]["severity"] == "medium"
        assert by_id["tpl.presence.v1"]["defaults"]["resolve_mode"] == "manual"
        assert by_id["tpl.object_left.v1"]["defaults"]["severity"] == "high"
        assert by_id["tpl.object_left.v1"]["defaults"]["resolve_mode"] == "manual"
        assert by_id["tpl.object_removed.v1"]["defaults"]["severity"] == "critical"
        assert by_id["tpl.object_removed.v1"]["defaults"]["resolve_mode"] == "manual"
        assert by_id["tpl.object_removed.v1"]["defaults"]["params"]["rearm_seconds"] == 300.0
        for metric_only in ("tpl.zone_count.v1", "tpl.counting.v1", "tpl.hotspot.v1"):
            assert by_id[metric_only]["defaults"]["severity"] == "info"
        ppe = by_id["tpl.ppe_missing.v1"]["defaults"]
        assert ppe["severity"] == "high" and ppe["resolve_mode"] == "auto"
        assert ppe["escalation"] == [{"after_seconds": 30, "severity": "critical"}]
        assert ppe["params"]["mode"] == "require"
        assert ppe["params"]["require_labels"] == ["helmet"]
        assert ppe["params"]["label_stage"] == "ppe"
        smoking = by_id["tpl.smoking.v1"]["defaults"]
        assert smoking["params"]["mode"] == "forbid"
        assert smoking["params"]["require_labels"] == ["cigarette", "smoke"]

    def test_template_by_id_works_for_new_templates(self):
        assert template_by_id("tpl.hotspot.v1")["type"] == "hotspot"
        assert template_by_id("tpl.nope.v1") is None

    def test_metric_only_templates_never_emit_events(self):
        # Sanity: the families backing metric templates are emits_events=False.
        from nanovision.rules.registry import register_builtin_families, registry

        register_builtin_families()
        for tpl_id in ("tpl.zone_count.v1", "tpl.counting.v1", "tpl.hotspot.v1"):
            spec = registry.get(template_by_id(tpl_id)["type"])
            assert spec.emits_events is False
