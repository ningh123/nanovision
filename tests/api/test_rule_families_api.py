"""GET /rule/families: family spec serialization for the UI rule form."""

from __future__ import annotations

import json
import sys

API = "/api/v1/rule/families"

#: The pinned 17-family registry set.
EXPECTED_FAMILY_IDS = {
    "absence",
    "camera_offline",
    "counting",
    "crowd_density",
    "dwell",
    "hotspot",
    "intrusion",
    "label_rule",
    "line_crossing",
    "loitering",
    "no_parking",
    "object_left",
    "object_removed",
    "presence",
    "region_entrance",
    "region_exit",
    "zone_count",
}
METRIC_ONLY_IDS = {"counting", "hotspot", "zone_count"}

FAMILY_KEYS = {
    "id",
    "name",
    "category",
    "description",
    "emits_events",
    "metric_keys",
    "zones",
    "requires_labels",
    "params",
}
ZONE_KEYS = {"kinds", "min_count", "max_count", "optional", "full_frame_when_empty"}
PARAM_KEYS = {
    "key",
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
PARAM_KINDS = {"enum", "int", "float", "bool", "seconds", "str", "str_list"}


def test_families_shape_all_17(client):
    response = client.get(API)
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 17
    assert len(data["families"]) == data["total"]
    families = data["families"]
    assert {f["id"] for f in families} == EXPECTED_FAMILY_IDS
    for family in families:
        assert FAMILY_KEYS <= set(family), family["id"]
        assert isinstance(family["name"], str) and family["name"]
        assert isinstance(family["description"], str) and family["description"]
        assert isinstance(family["emits_events"], bool)
        assert isinstance(family["metric_keys"], list)
        assert ZONE_KEYS <= set(family["zones"]), family["id"]
        # camera_offline legitimately has kinds=[] (zones fully optional)
        assert isinstance(family["zones"]["kinds"], list)
        assert isinstance(family["zones"]["min_count"], int)
        assert family["zones"]["max_count"] is None or isinstance(family["zones"]["max_count"], int)
        assert isinstance(family["zones"]["optional"], bool)
        assert isinstance(family["zones"]["full_frame_when_empty"], bool)
        assert family["requires_labels"] is None or isinstance(family["requires_labels"], dict)
        assert family["params"], f"family {family['id']} has no params"
        for param in family["params"]:
            assert PARAM_KEYS <= set(param), (family["id"], param)
            assert param["kind"] in PARAM_KINDS
            assert isinstance(param["key"], str) and param["key"]
            assert isinstance(param["required"], bool)
            assert isinstance(param["exclusive_min"], bool)
            assert param["choices"] is None or isinstance(param["choices"], list)
    # deterministic ordering: families sorted by id
    assert [f["id"] for f in families] == sorted(EXPECTED_FAMILY_IDS)


def test_no_parking_dwell_spec_values(client):
    """Spot-check the no_parking dwell_seconds ParamSpec."""
    families = client.get(API).json()["families"]
    family = next(f for f in families if f["id"] == "no_parking")
    assert family["name"] == "No Parking"
    assert family["category"] == "vehicle"
    assert family["emits_events"] is True
    dwell = next(p for p in family["params"] if p["key"] == "dwell_seconds")
    assert dwell["kind"] == "seconds"
    assert dwell["default"] == 60
    assert dwell["min"] == 1
    assert dwell["max"] is None
    assert dwell["required"] is False
    clear_after = next(p for p in family["params"] if p["key"] == "clear_after_seconds")
    assert clear_after["kind"] == "seconds"
    assert clear_after["default"] == 10
    assert clear_after["min"] == 0


def test_label_rule_require_labels_required(client):
    """require_labels must surface as required=True (UI depends on it)."""
    families = client.get(API).json()["families"]
    family = next(f for f in families if f["id"] == "label_rule")
    assert family["category"] == "safety"
    assert isinstance(family["requires_labels"], dict)
    require_labels = next(p for p in family["params"] if p["key"] == "require_labels")
    assert require_labels["required"] is True
    assert require_labels["kind"] == "str_list"
    mode = next(p for p in family["params"] if p["key"] == "mode")
    assert mode["kind"] == "enum"
    assert mode["choices"] == ["require", "forbid"]  # tuple -> list


def test_metric_only_families_emit_no_events(client):
    families = client.get(API).json()["families"]
    for family in families:
        expected = family["id"] not in METRIC_ONLY_IDS
        assert family["emits_events"] is expected, family["id"]
        if not expected:
            assert family["metric_keys"], family["id"]
    counting = next(f for f in families if f["id"] == "counting")
    assert counting["metric_keys"] == [
        "counting.count_in",
        "counting.count_out",
        "counting.count_net",
        "counting.rate_per_min",
    ]
    zone_count = next(f for f in families if f["id"] == "zone_count")
    assert "zone.count" in zone_count["metric_keys"]


def test_zone_semantics_from_registry(client):
    """Zone specs the UI validation relies on."""
    families = client.get(API).json()["families"]
    counting = next(f for f in families if f["id"] == "counting")
    assert counting["zones"]["kinds"] == ["line"]
    assert counting["zones"]["min_count"] == 1
    intrusion = next(f for f in families if f["id"] == "intrusion")
    assert intrusion["zones"]["min_count"] >= 1
    assert {"polygon", "rectangle"} <= set(intrusion["zones"]["kinds"])
    camera_offline = next(f for f in families if f["id"] == "camera_offline")
    assert camera_offline["zones"]["optional"] is True
    label_rule = next(f for f in families if f["id"] == "label_rule")
    assert label_rule["zones"]["min_count"] == 0
    assert label_rule["zones"]["full_frame_when_empty"] is True


def test_specs_json_safe_round_trip(client):
    """Serialized specs survive json.dumps/loads unchanged (no tuples/sets)."""
    data = client.get(API).json()
    reparsed = json.loads(json.dumps(data))
    assert reparsed == data
    # declaration fields only: the factory callable is never serialized
    assert "factory" not in json.dumps(data)


def test_families_503_when_registry_unavailable(client, monkeypatch):
    """Registry import failure answers the 503 dependency_unavailable envelope."""
    monkeypatch.setitem(sys.modules, "nanovision.rules.registry", None)
    response = client.get(API)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "dependency_unavailable"
