"""FamilySpec/ParamSpec ``to_api`` serializers — unit level."""

from __future__ import annotations

import json

from nanovision.rules.registry import (
    FamilySpec,
    ParamSpec,
    ZoneSpec,
    _jsonify,
    register_builtin_families,
    registry,
)

PARAM_API_KEYS = {
    "kind",
    "title",
    "help",
    "default",
    "required",
    "min",
    "max",
    "exclusive_min",
    "choices",
}


def _demo_family(**overrides) -> FamilySpec:
    """Minimal spec with the fields the serializer must expose."""
    fields = dict(
        type="demo_family",
        name="Demo Family",
        category="metric",
        description="A demo family for serializer tests.",
        params={"p": ParamSpec(kind="int", default=1, min=0, max=10)},
        metric_keys=("demo.count",),
        factory=lambda rule=None, ctx=None: None,
    )
    fields.update(overrides)
    return FamilySpec(**fields)


# ---------------------------------------------------------------- jsonify


def test_jsonify_scalars_pass_through():
    assert _jsonify(None) is None
    assert _jsonify(True) is True
    assert _jsonify(7) == 7
    assert _jsonify(0.5) == 0.5
    assert _jsonify("text") == "text"


def test_jsonify_containers_to_lists():
    assert _jsonify((1, 2, 3)) == [1, 2, 3]
    assert _jsonify(["a", ("b",)]) == ["a", ["b"]]
    assert _jsonify({"a": (1,)}) == {"a": [1]}


def test_jsonify_sets_sorted():
    assert _jsonify(frozenset({"b", "a", "c"})) == ["a", "b", "c"]
    assert _jsonify({2, 1}) == [1, 2]


# ------------------------------------------------------------ ParamSpec


def test_param_spec_to_api_field_set():
    spec = ParamSpec(
        kind="seconds",
        default=60.0,
        min=1.0,
        max=3600.0,
        title="Dwell seconds",
        help="How long to dwell",
        required=False,
    )
    data = spec.to_api()
    assert set(data) == PARAM_API_KEYS
    assert data["kind"] == "seconds"
    assert data["default"] == 60.0
    assert data["min"] == 1.0
    assert data["max"] == 3600.0
    assert data["exclusive_min"] is False
    assert data["required"] is False
    assert data["choices"] is None


def test_param_spec_choices_tuple_to_list():
    spec = ParamSpec(kind="enum", choices=("require", "forbid"), default="require")
    data = spec.to_api()
    assert data["choices"] == ["require", "forbid"]


def test_param_spec_default_tuple_to_list():
    spec = ParamSpec(kind="str_list", default=("helmet", "vest"))
    assert spec.to_api()["default"] == ["helmet", "vest"]


def test_param_spec_exclusive_min_flag():
    spec = ParamSpec(kind="float", min=0.0, exclusive_min=True)
    assert spec.to_api()["exclusive_min"] is True


# ----------------------------------------------------------- FamilySpec


def test_family_spec_to_api_shape():
    spec = _demo_family()
    data = spec.to_api()
    assert data["id"] == "demo_family"
    assert data["name"] == "Demo Family"
    assert data["category"] == "metric"
    assert data["emits_events"] is True
    assert data["metric_keys"] == ["demo.count"]
    assert data["requires_labels"] is None
    assert [p["key"] for p in data["params"]] == ["p"]
    # FamilySpec.to_api() adds "key" on top of the ParamSpec field set
    assert set(data["params"][0]) == {"key", *PARAM_API_KEYS}


def test_family_spec_to_api_never_serializes_factory():
    """Declaration fields only: the factory callable must not leak."""
    spec = _demo_family(factory=object())
    assert "factory" not in spec.to_api()


def test_family_spec_requires_labels_to_lists():
    spec = _demo_family(requires_labels={"ppe": ("helmet", "vest")})
    assert spec.to_api()["requires_labels"] == {"ppe": ["helmet", "vest"]}


def test_family_spec_zones_kinds_sorted():
    spec = _demo_family(zones=ZoneSpec(kinds=frozenset({"line", "polygon", "rectangle"}), min_count=1))
    zones = spec.to_api()["zones"]
    assert zones["kinds"] == ["line", "polygon", "rectangle"]
    assert zones["min_count"] == 1
    assert zones["max_count"] is None
    assert zones["optional"] is False
    assert zones["full_frame_when_empty"] is False


def test_family_spec_param_declaration_order():
    spec = _demo_family(
        params={
            "zebra": ParamSpec(kind="int"),
            "alpha": ParamSpec(kind="bool"),
            "middle": ParamSpec(kind="str"),
        }
    )
    assert [p["key"] for p in spec.to_api()["params"]] == ["zebra", "alpha", "middle"]


# ------------------------------------------------------- built-in families


def test_builtin_families_to_api_json_safe():
    register_builtin_families()
    families = [spec.to_api() for spec in registry.families()]
    assert len(families) == 17
    assert json.loads(json.dumps(families)) == families


def test_builtin_no_parking_dwell_spec():
    register_builtin_families()
    spec = registry.get("no_parking")
    assert spec is not None
    dwell = spec.to_api()
    params = {p["key"]: p for p in dwell["params"]}
    assert params["dwell_seconds"]["kind"] == "seconds"
    assert params["dwell_seconds"]["default"] == 60
    assert params["dwell_seconds"]["min"] == 1
    assert params["dwell_seconds"]["required"] is False


def test_builtin_label_rule_require_labels_required():
    register_builtin_families()
    api = registry.get("label_rule").to_api()
    params = {p["key"]: p for p in api["params"]}
    assert params["require_labels"]["required"] is True
    assert api["requires_labels"] is not None


def test_builtin_metric_only_families():
    register_builtin_families()
    for family_type in ("zone_count", "counting", "hotspot"):
        api = registry.get(family_type).to_api()
        assert api["emits_events"] is False, family_type
        assert api["metric_keys"], family_type
