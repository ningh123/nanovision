"""Validation matrix tests for nanovision.rules.store.validate.

Every error/warning code must trigger on exactly the kind of malformed input
it exists for. Uses a fresh RuleStore per test (tmp database).
"""

import pytest

from nanovision.db import Database
from nanovision.rules.store import RuleStore

VALID_ZONE = {
    "name": "yard",
    "kind": "rectangle",
    "points": [{"x": 0.1, "y": 0.1}, {"x": 0.9, "y": 0.9}],
}
LINE_ZONE = {
    "name": "fence",
    "kind": "line",
    "points": [{"x": 0.1, "y": 0.5}, {"x": 0.9, "y": 0.5}],
    "width": 0.02,
}
POINT_ZONE = {"name": "spot", "kind": "point", "points": [{"x": 0.5, "y": 0.5}]}


@pytest.fixture()
def store(tmp_path):
    database = Database(tmp_path / "validation.db")
    yield RuleStore(database)
    database.close()


def codes_of(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues}


def errors_of(issues: list[dict]) -> set[str]:
    return {i["code"] for i in issues if i["severity"] == "error"}


def base(**over) -> dict:
    data = {
        "name": "Back yard",
        "type": "intrusion",
        "camera_id": "cam1",
        "zones": [dict(VALID_ZONE)],
    }
    data.update(over)
    return data


class TestIdentityCodes:
    def test_valid_full_document_has_no_errors(self, store):
        assert errors_of(store.validate(base())) == set()

    def test_empty_document_reports_required_fields(self, store):
        found = codes_of(store.validate({}))
        assert {"rule.name_invalid", "rule.type_unknown", "rule.camera_missing"} <= found

    def test_name_invalid(self, store):
        assert "rule.name_invalid" in codes_of(store.validate(base(name="")))
        assert "rule.name_invalid" in codes_of(store.validate(base(name=123)))
        assert "rule.name_invalid" in codes_of(store.validate(base(name="x" * 121)))

    def test_type_unknown(self, store):
        assert "rule.type_unknown" in codes_of(store.validate(base(type="ghost_buster")))

    def test_camera_missing_when_absent(self, store):
        data = base()
        del data["camera_id"]
        assert "rule.camera_missing" in codes_of(store.validate(data))

    def test_camera_missing_when_unknown(self, store):
        issues = store.validate(base(), camera_exists=lambda cid: cid == "cam1")
        assert errors_of(issues) == set()
        issues = store.validate(base(camera_id="cam9"), camera_exists=lambda cid: cid == "cam1")
        assert "rule.camera_missing" in errors_of(issues)


class TestZoneCodes:
    def test_zone_required_intrusion_without_zones(self, store):
        assert "rule.zone_required" in errors_of(store.validate(base(zones=[])))

    def test_zone_required_wrong_kind(self, store):
        assert "rule.zone_required" in errors_of(store.validate(base(zones=[dict(LINE_ZONE)])))

    def test_line_crossing_requires_line_zone(self, store):
        ok = store.validate(base(type="line_crossing", zones=[dict(LINE_ZONE)]))
        assert errors_of(ok) == set()
        bad = store.validate(base(type="line_crossing", zones=[dict(VALID_ZONE)]))
        assert "rule.zone_required" in errors_of(bad)

    def test_absence_accepts_point_zone_only(self, store):
        ok = store.validate(base(type="absence", min_duration_seconds=5.0, zones=[dict(POINT_ZONE)]))
        assert errors_of(ok) == set()

    def test_zone_invalid_point_counts(self, store):
        poly2 = {"name": "p", "kind": "polygon", "points": [{"x": 0, "y": 0}, {"x": 1, "y": 1}]}
        rect1 = {"name": "r", "kind": "rectangle", "points": [{"x": 0, "y": 0}]}
        line_dup = {"name": "l", "kind": "line", "points": [{"x": 0.5, "y": 0.5}, {"x": 0.5, "y": 0.5}]}
        assert "rule.zone_invalid" in codes_of(store.validate(base(zones=[poly2])))
        assert "rule.zone_invalid" in codes_of(store.validate(base(zones=[rect1])))
        assert "rule.zone_invalid" in codes_of(store.validate(base(zones=[dict(POINT_ZONE, points=[])])))
        assert "rule.zone_invalid" in codes_of(store.validate(base(zones=[line_dup])))

    def test_zone_invalid_coords_and_kind(self, store):
        bad_coord = {"name": "z", "kind": "rectangle", "points": [{"x": 1.5, "y": 0.1}, {"x": 0.9, "y": 0.9}]}
        assert "rule.zone_invalid" in codes_of(store.validate(base(zones=[bad_coord])))
        assert "rule.zone_invalid" in codes_of(store.validate(base(zones=[{"name": "z", "kind": "circle", "points": []}])))

    def test_zone_limit(self, store):
        many = [dict(VALID_ZONE, name=f"z{i}") for i in range(17)]
        assert "rule.zone_limit" in errors_of(store.validate(base(zones=many)))
        ok = [dict(VALID_ZONE, name=f"z{i}") for i in range(16)]
        assert "rule.zone_limit" not in codes_of(store.validate(base(zones=ok)))

    def test_zone_direction_invalid(self, store):
        zone = dict(LINE_ZONE, direction="north")
        assert "rule.direction_invalid" in errors_of(store.validate(base(type="line_crossing", zones=[zone])))
        zone_ok = dict(LINE_ZONE, direction="a_to_b")
        assert "rule.direction_invalid" not in codes_of(
            store.validate(base(type="line_crossing", zones=[zone_ok]))
        )

    def test_camera_offline_with_zones_is_warning(self, store):
        issues = store.validate(base(type="camera_offline", zones=[dict(VALID_ZONE)]))
        assert errors_of(issues) == set()
        warnings = [i for i in issues if i["severity"] == "warning"]
        assert any(i["code"] == "rule.zone_required" for i in warnings)


class TestDirectionAndSchedule:
    def test_params_direction_invalid(self, store):
        # params.direction is an enum param -> rule.param_value (the
        # zone-level direction check keeps rule.direction_invalid).
        bad = store.validate(base(type="line_crossing", zones=[dict(LINE_ZONE)], params={"direction": "up"}))
        assert "rule.param_value" in errors_of(bad)

    def test_schedule_invalid_timezone(self, store):
        assert "rule.schedule_invalid" in errors_of(
            store.validate(base(schedule={"timezone": "Nowhere/Nowhere"}))
        )

    def test_schedule_invalid_window(self, store):
        assert "rule.schedule_invalid" in errors_of(
            store.validate(base(schedule={"windows": [{"start": "25:00", "end": "06:00"}]}))
        )
        assert "rule.schedule_invalid" in errors_of(
            store.validate(base(schedule={"windows": [{"start": "nine", "end": "17:00"}]}))
        )

    def test_schedule_invalid_days_and_exception(self, store):
        assert "rule.schedule_invalid" in errors_of(store.validate(base(schedule={"days": [0, 9]})))
        assert "rule.schedule_invalid" in errors_of(
            store.validate(base(schedule={"exceptions": [{"date": "2026-02-30", "windows": []}]}))
        )

    def test_schedule_not_object(self, store):
        assert "rule.schedule_invalid" in errors_of(store.validate(base(schedule="always")))

    def test_valid_schedule_passes(self, store):
        schedule = {
            "timezone": "Asia/Shanghai",
            "days": [1, 2, 3, 4, 5],
            "windows": [{"start": "22:00", "end": "06:00"}],
            "exceptions": [{"date": "2026-01-01", "windows": []}],
        }
        assert errors_of(store.validate(base(schedule=schedule))) == set()


class TestParamCodes:
    # Family param validation is GENERATED from the registry ParamSpecs
    # Codes: unknown key -> rule.unknown_param, range ->
    # rule.param_range, wrong enum/shape -> rule.param_value.
    def test_unknown_param_key_rejected(self, store):
        assert "rule.unknown_param" in errors_of(store.validate(base(params={"bogus": 1})))

    def test_unknown_param_allowed_for_other_family(self, store):
        # "bogus" is not whitelisted anywhere; but camera_offline accepts "offline_seconds"
        ok = store.validate(
            base(type="camera_offline", zones=[], params={"offline_seconds": 20.0})
        )
        assert errors_of(ok) == set()

    def test_crowd_threshold_min_two(self, store):
        bad = store.validate(base(type="crowd_density", params={"count_threshold": 1}))
        assert "rule.param_range" in errors_of(bad)
        ok = store.validate(base(type="crowd_density", params={"count_threshold": 2}))
        assert errors_of(ok) == set()

    def test_loitering_max_speed_positive(self, store):
        bad = store.validate(base(type="loitering", params={"max_speed": 0}))
        assert "rule.param_range" in errors_of(bad)
        ok = store.validate(base(type="loitering", params={"max_speed": 0.02}))
        assert errors_of(ok) == set()

    def test_line_crossing_count_mode_enum(self, store):
        bad = store.validate(
            base(type="line_crossing", zones=[dict(LINE_ZONE)], params={"count_mode": "every"})
        )
        assert "rule.param_value" in errors_of(bad)
        ok = store.validate(
            base(type="line_crossing", zones=[dict(LINE_ZONE)], params={"count_mode": "per_crossing"})
        )
        assert errors_of(ok) == set()

    def test_clear_after_non_negative(self, store):
        bad = store.validate(base(params={"clear_after_seconds": -1}))
        assert "rule.param_range" in errors_of(bad)
        ok = store.validate(base(params={"clear_after_seconds": 0}))
        assert errors_of(ok) == set()

    def test_bbox_area_filters(self, store):
        bad = store.validate(base(params={"min_area": -0.1}))
        assert "rule.param_range" in errors_of(bad)
        bad = store.validate(base(params={"min_area": 0.5, "max_area": 0.2}))
        assert "rule.param_range" in errors_of(bad)

    def test_params_not_object(self, store):
        assert "rule.params_invalid" in errors_of(store.validate(base(params=["x"])))


class TestScalarCodes:
    def test_objects_invalid(self, store):
        assert "rule.objects_invalid" in errors_of(store.validate(base(objects="person")))
        assert "rule.objects_invalid" in errors_of(store.validate(base(objects=[1, 2])))
        assert "rule.objects_invalid" in errors_of(store.validate(base(objects_match="some")))
        assert errors_of(store.validate(base(objects=["person", "car"], objects_match="all"))) == set()

    def test_confidence_invalid(self, store):
        assert "rule.confidence_invalid" in errors_of(store.validate(base(confidence=1.5)))
        assert "rule.confidence_invalid" in errors_of(store.validate(base(confidence=0.01)))
        assert "rule.confidence_invalid" in errors_of(store.validate(base(confidence="high")))

    def test_duration_invalid(self, store):
        assert "rule.duration_invalid" in errors_of(store.validate(base(min_duration_seconds=-1)))
        assert "rule.duration_invalid" in errors_of(store.validate(base(min_duration_seconds="soon")))
        # family minimum: dwell/absence require >= 1
        assert "rule.duration_invalid" in errors_of(
            store.validate(base(type="dwell", min_duration_seconds=0.5))
        )
        assert "rule.duration_invalid" in errors_of(
            store.validate(base(type="absence", min_duration_seconds=0.0, zones=[dict(POINT_ZONE)]))
        )
        # intrusion may use 0
        assert errors_of(store.validate(base(min_duration_seconds=0.0))) == set()

    def test_cooldown_invalid(self, store):
        assert "rule.cooldown_invalid" in errors_of(store.validate(base(cooldown_seconds=-5)))
        assert "rule.cooldown_invalid" in errors_of(store.validate(base(cooldown_seconds="later")))
        assert "rule.cooldown_invalid" in errors_of(store.validate(base(merge_window_seconds=9999)))
        assert errors_of(store.validate(base(merge_window_seconds=3600))) == set()


class TestPartialMode:
    def test_partial_validates_only_provided_fields(self, store):
        issues = store.validate({"name": ""}, partial=True)
        assert [i["code"] for i in issues] == ["rule.name_invalid"]

    def test_partial_ignores_missing_family_fields(self, store):
        # zones only, no type: family check cannot run
        issues = store.validate({"zones": []}, partial=True)
        assert issues == []

    def test_partial_checks_zone_payload(self, store):
        issues = store.validate({"zones": [{"name": "z", "kind": "bogus"}]}, partial=True)
        assert codes_of(issues) == {"rule.zone_invalid"}

    def test_full_mode_is_strict(self, store):
        assert len(store.validate({"name": ""}, partial=False)) >= 3


class TestTemplatesFitValidation:
    def test_all_templates_validate_cleanly(self, store):
        from nanovision.rules.templates import RULE_TEMPLATES

        for tpl in RULE_TEMPLATES:
            zones = []
            if tpl["type"] in ("line_crossing", "counting"):
                zones = [dict(LINE_ZONE)]
            elif tpl["type"] == "camera_offline":
                zones = []
            else:
                zones = [dict(VALID_ZONE)]
            doc = {
                "name": tpl["name"],
                "type": tpl["type"],
                "camera_id": "cam1",
                "zones": zones,
                **tpl["defaults"],
            }
            issues = store.validate(doc)
            assert errors_of(issues) == set(), (tpl["id"], issues)
