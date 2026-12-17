"""Registry validation matrix.

Positive/negative/edge coverage for every ParamSpec kind, ZoneSpec
requirement semantics, registration rules and the registry store API.
"""

import pytest

from nanovision.models import Zone
from nanovision.rules.registry import (
    FAMILY_CATEGORIES,
    FamilyRegistry,
    FamilySpec,
    ParamSpec,
    ZoneSpec,
    register_builtin_families,
    registry,
)


def issue_code(spec: ParamSpec, value) -> str | None:
    issue = spec.issue(value)
    return issue["code"] if issue else None


@pytest.fixture(autouse=True)
def _builtin_families():
    register_builtin_families()


class TestRegistration:
    def test_builtin_families_registered(self):
        types = registry.types()
        for expected in (
            "intrusion",
            "line_crossing",
            "loitering",
            "dwell",
            "region_entrance",
            "region_exit",
            "crowd_density",
            "absence",
            "camera_offline",
            "presence",
            "zone_count",
            "counting",
            "object_left",
            "object_removed",
            "no_parking",
            "label_rule",
            "hotspot",
        ):
            assert expected in types
        assert len(types) == 17

    def test_register_builtin_families_is_idempotent(self):
        register_builtin_families()
        register_builtin_families()
        assert len(registry.types()) == 17

    def test_get_and_has(self):
        spec = registry.get("intrusion")
        assert spec is not None and spec.type == "intrusion"
        assert registry.has("hotspot")
        assert not registry.has("ghost_buster")
        assert registry.get(123) is None
        assert registry.get(None) is None

    def test_metric_only_families_declared(self):
        for family in ("zone_count", "counting", "hotspot"):
            spec = registry.get(family)
            assert spec is not None
            assert spec.emits_events is False
            assert spec.metric_keys, f"{family} declares metric keys"

    def test_duplicate_registration_rejected(self):
        dup = FamilySpec(
            type="intrusion",
            name="Dup",
            category="perimeter",
            description="x",
            factory=lambda rule, ctx: None,
        )
        with pytest.raises(ValueError, match="already registered"):
            registry.add(dup)

    def test_bad_spec_rejected(self):
        with pytest.raises(ValueError):
            registry.add(
                FamilySpec(
                    type="x!",
                    name="X",
                    category="perimeter",
                    description="x",
                    factory=lambda r, c: None,
                )
            )
        with pytest.raises(ValueError, match="category"):
            registry.add(
                FamilySpec(
                    type="fresh_family",
                    name="X",
                    category="nope",
                    description="x",
                    factory=lambda r, c: None,
                )
            )
        with pytest.raises(ValueError, match="factory"):
            registry.add(
                FamilySpec(type="fresh_family", name="X", category="perimeter", description="x")
            )
        assert FAMILY_CATEGORIES == (
            "perimeter",
            "behavior",
            "capacity",
            "safety",
            "vehicle",
            "metric",
            "health",
        )

    def test_fresh_registry_isolated(self):
        fresh = FamilyRegistry()
        assert fresh.types() == ()
        assert fresh.get("intrusion") is None


class TestParamSpecEnum:
    SPEC = ParamSpec(kind="enum", choices=("per_track", "per_crossing"), default="per_track")

    def test_valid_choice(self):
        assert issue_code(self.SPEC, "per_track") is None

    def test_wrong_value(self):
        assert issue_code(self.SPEC, "every") == "rule.param_value"

    def test_missing_is_skipped_unless_required(self):
        assert issue_code(self.SPEC, None) is None
        required = ParamSpec(kind="enum", choices=("a",), required=True)
        assert issue_code(required, None) == "rule.param_value"


class TestParamSpecNumbers:
    def test_int_accepts_int_rejects_bool_and_float(self):
        spec = ParamSpec(kind="int", min=1, max=10)
        assert issue_code(spec, 5) is None
        assert issue_code(spec, True) == "rule.param_value"
        assert issue_code(spec, 1.5) == "rule.param_value"
        assert issue_code(spec, "5") == "rule.param_value"

    def test_int_range_edges(self):
        spec = ParamSpec(kind="int", min=2, max=4)
        assert issue_code(spec, 2) is None
        assert issue_code(spec, 4) is None
        assert issue_code(spec, 1) == "rule.param_range"
        assert issue_code(spec, 5) == "rule.param_range"

    def test_float_range_and_exclusive_min(self):
        inclusive = ParamSpec(kind="float", min=0.0)
        assert issue_code(inclusive, 0.0) is None
        exclusive = ParamSpec(kind="float", min=0.0, exclusive_min=True)
        assert issue_code(exclusive, 0.0) == "rule.param_range"
        assert issue_code(exclusive, 0.01) is None
        assert issue_code(exclusive, "x") == "rule.param_value"

    def test_seconds_negative_rejected(self):
        spec = ParamSpec(kind="seconds", min=0.0)
        assert issue_code(spec, 1.5) is None
        assert issue_code(spec, -0.1) == "rule.param_range"
        assert issue_code(spec, -1) == "rule.param_range"

    def test_float_rejects_bool(self):
        spec = ParamSpec(kind="float", min=0.0)
        assert issue_code(spec, True) == "rule.param_value"


class TestParamSpecStr:
    def test_str_rules(self):
        spec = ParamSpec(kind="str", default="ppe")
        assert issue_code(spec, "ppe") is None
        assert issue_code(spec, "") == "rule.param_value"
        assert issue_code(spec, "x" * 121) == "rule.param_value"
        assert issue_code(spec, 5) == "rule.param_value"

    def test_str_list_rules(self):
        spec = ParamSpec(kind="str_list", required=True)
        assert issue_code(spec, ["helmet"]) is None
        assert issue_code(spec, []) == "rule.param_value"
        assert issue_code(spec, None) == "rule.param_value"
        assert issue_code(spec, "helmet") == "rule.param_value"
        assert issue_code(spec, ["a", 2]) == "rule.param_value"
        assert issue_code(spec, ["x" * 65]) == "rule.param_value"

    def test_str_list_max_items(self):
        spec = ParamSpec(kind="str_list")
        assert issue_code(spec, [f"l{i}" for i in range(64)]) is None
        assert issue_code(spec, [f"l{i}" for i in range(65)]) == "rule.param_range"

    def test_bool_strict(self):
        spec = ParamSpec(kind="bool", default=True)
        assert issue_code(spec, True) is None
        assert issue_code(spec, False) is None
        assert issue_code(spec, 1) == "rule.param_value"
        assert issue_code(spec, "yes") == "rule.param_value"


class TestZoneSpec:
    def test_legacy_area_requirement(self):
        spec = ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1)
        assert spec.issues(["rectangle"], 1) == []
        assert spec.issues(["line"], 1)[0]["code"] == "rule.zone_required"
        assert spec.issues([], 0)[0]["code"] == "rule.zone_required"

    def test_extra_kinds_tolerated(self):
        # Legacy semantics: only matching kinds count; foreign kinds are ignored.
        spec = ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=1)
        assert spec.issues(["rectangle", "line", "point"], 3) == []

    def test_max_count(self):
        spec = ZoneSpec(kinds=frozenset({"polygon", "rectangle"}), min_count=0, max_count=1)
        assert spec.issues(["rectangle"], 1) == []
        issue = spec.issues(["rectangle", "polygon"], 2)
        assert issue[0]["code"] == "rule.zone_limit"

    def test_optional_warns_only(self):
        spec = ZoneSpec(kinds=frozenset(), min_count=0, optional=True)
        issues = spec.issues([], 0)
        assert issues == []
        issues = spec.issues(["rectangle"], 1)
        assert issues[0]["code"] == "rule.zone_required"
        assert issues[0]["severity"] == "warning"

    def test_full_frame_flag_documented(self):
        spec = ZoneSpec(
            kinds=frozenset({"polygon", "rectangle"}), min_count=0, full_frame_when_empty=True
        )
        assert spec.issues([], 0) == []
        assert spec.full_frame_when_empty is True


class TestValidateParams:
    def test_unknown_family_returns_empty(self):
        assert registry.validate_params("ghost_buster", {"x": 1}, []) == []

    def test_unknown_param_code(self):
        issues = registry.validate_params("intrusion", {"bogus": 1}, None)
        assert [i["code"] for i in issues] == ["rule.unknown_param"]
        assert "bogus" in issues[0]["message"]

    def test_range_and_value_codes(self):
        issues = registry.validate_params("intrusion", {"clear_after_seconds": -1}, None)
        assert [i["code"] for i in issues] == ["rule.param_range"]
        issues = registry.validate_params(
            "line_crossing", {"count_mode": "nope", "direction": "up"}, None
        )
        assert {i["code"] for i in issues} == {"rule.param_value"}

    def test_min_max_area_pair_check(self):
        issues = registry.validate_params("intrusion", {"min_area": 0.5, "max_area": 0.2}, None)
        assert [i["code"] for i in issues] == ["rule.param_range"]
        assert registry.validate_params("intrusion", {"min_area": 0.1, "max_area": 0.5}, None) == []

    def test_zone_requirements_combined(self):
        zones = [{"name": "f", "kind": "line"}]
        issues = registry.validate_params("intrusion", {}, zones)
        assert [i["code"] for i in issues] == ["rule.zone_required"]
        issues = registry.validate_params("counting", {}, zones)
        assert issues == []

    def test_zone_models_accepted(self):
        zone = Zone(
            name="r", kind="rectangle", points=[]
        )  # model kind check only; structural checks are the store's job
        assert registry.validate_params("intrusion", {}, [zone]) == []

    def test_camera_offline_zones_warn(self):
        issues = registry.validate_params("camera_offline", {}, [{"kind": "rectangle"}])
        assert issues[0]["severity"] == "warning"
        assert issues[0]["code"] == "rule.zone_required"

    def test_new_family_zone_bounds(self):
        # zone_count: 0..8 area zones (0 = full frame)
        assert registry.validate_params("zone_count", {}, []) == []
        assert registry.validate_params("zone_count", {}, [{"kind": "rectangle"}] * 8) == []
        assert (
            registry.validate_params("zone_count", {}, [{"kind": "rectangle"}] * 9)[0]["code"]
            == "rule.zone_limit"
        )
        # hotspot: at most one area zone
        assert registry.validate_params("hotspot", {}, [{"kind": "rectangle"}]) == []
        assert (
            registry.validate_params("hotspot", {}, [{"kind": "rectangle"}] * 2)[0]["code"]
            == "rule.zone_limit"
        )
        # object_left / object_removed: 1..4
        assert registry.validate_params("object_left", {}, [{"kind": "rectangle"}] * 4) == []
        assert (
            registry.validate_params("object_left", {}, [{"kind": "rectangle"}] * 5)[0]["code"]
            == "rule.zone_limit"
        )

    def test_templates_for(self):
        tpls = registry.templates_for("label_rule")
        assert {t["id"] for t in tpls} == {"tpl.ppe_missing.v1", "tpl.smoking.v1"}
        assert registry.templates_for("intrusion")[0]["id"] == "tpl.intrusion.v1"
        assert registry.templates_for("object_left") != []
        assert registry.templates_for("ghost_buster") == []
