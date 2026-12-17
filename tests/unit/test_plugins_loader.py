"""Unit tests for the capability-pack loader: builtin packs, external packs,
and the invalid-pack validation matrix (never raises)."""

from __future__ import annotations

import json
import logging

import pytest

from nanovision.plugins.loader import get_pack, load_pack, load_packs

EXPECTED_BUILTIN = {"ppe", "smoking", "parking", "footfall"}


def _write_pack(root, pack_id, manifest=None, templates=None, *, raw_pack_json=None):
    """Write a pack directory; returns its path. templates: {filename: doc|raw_str}."""
    pack_dir = root / pack_id
    (pack_dir / "templates").mkdir(parents=True)
    if raw_pack_json is not None:
        (pack_dir / "pack.json").write_text(raw_pack_json, encoding="utf-8")
    else:
        (pack_dir / "pack.json").write_text(
            json.dumps(manifest if manifest is not None else _valid_manifest(pack_id)),
            encoding="utf-8",
        )
    for filename, doc in (templates or {}).items():
        payload = doc if isinstance(doc, str) else json.dumps(doc)
        (pack_dir / "templates" / filename).write_text(payload, encoding="utf-8")
    return pack_dir


def _valid_manifest(pack_id="custom", template_ids=None):
    return {
        "id": pack_id,
        "name": f"Pack {pack_id}",
        "version": "1.0.0",
        "description": "test pack",
        "categories": ["safety"],
        "stages": [
            {
                "name": "s1",
                "kind": "detector",
                "input": "crop:person",
                "model": "custom:m.pt",
                "classes": ["a"],
                "confidence": 0.5,
            }
        ],
        "labels": {"s1": ["a"]},
        "template_ids": template_ids if template_ids is not None else ["tpl.custom.t1.v1"],
        "metrics": [],
        "requirements": {"family_types": ["intrusion"]},
    }


def _valid_template(template_id="tpl.custom.t1.v1"):
    return {
        "id": template_id,
        "type": "intrusion",
        "name": "Custom template",
        "category": "perimeter",
        "description": "d",
        "defaults": {"objects": ["person"], "severity": "medium"},
        "zone_hint": "draw it",
    }


# --------------------------------------------------------------------------
# Builtin packs
# --------------------------------------------------------------------------


def test_builtin_packs_load():
    packs, errors = load_packs(None)
    assert errors == []
    assert {p.id for p in packs} == EXPECTED_BUILTIN
    assert all(p.source == "builtin" for p in packs)


@pytest.mark.parametrize(
    "pack_id,count",
    [("ppe", 1), ("smoking", 1), ("parking", 2), ("footfall", 3)],
)
def test_builtin_template_counts(pack_id, count):
    pack, _ = get_pack(pack_id)
    assert pack is not None
    assert len(pack.templates) == count
    assert len(pack.template_ids) == count
    assert {t["id"] for t in pack.templates} == set(pack.template_ids)


def test_builtin_manifest_shape():
    packs, _ = load_packs(None)
    for pack in packs:
        manifest = pack.manifest_dict()
        for key in (
            "id",
            "name",
            "version",
            "description",
            "categories",
            "stages",
            "labels",
            "template_ids",
            "metrics",
            "requirements",
            "source",
            "path",
            "templates_count",
        ):
            assert key in manifest, f"{pack.id} missing {key}"
        assert manifest["version"].count(".") == 2


def test_builtin_template_document_shape():
    """Template docs match the rule-template document shape (loader-validated)."""
    packs, _ = load_packs(None)
    for pack in packs:
        for doc in pack.templates:
            for key in ("id", "type", "name", "category", "description", "defaults"):
                assert key in doc, f"{pack.id}/{doc.get('id')} missing {key}"
            assert isinstance(doc["defaults"], dict)
            assert isinstance(doc.get("zone_hint"), str)
            assert doc.get("pack") == pack.id
            assert isinstance(doc.get("needs_zone"), bool)


def test_builtin_stage_packs_have_custom_models():
    ppe, _ = get_pack("ppe")
    assert ppe.stages[0]["model"].startswith("custom:")
    assert ppe.stages[0]["input"] == "crop:person"
    smoking, _ = get_pack("smoking")
    assert smoking.stages[0]["model"].startswith("custom:")
    parking, _ = get_pack("parking")
    assert parking.stages == ()  # main-detector pack: no extra stage
    footfall, _ = get_pack("footfall")
    assert footfall.stages == ()
    assert "counting.count_in" in footfall.metrics


def test_builtin_needs_zone_flags():
    parking, _ = get_pack("parking")
    assert parking.needs_zone_by_template["tpl.no_parking.v1"] is True
    assert parking.needs_zone_by_template["tpl.counting.v1"] is True
    footfall, _ = get_pack("footfall")
    assert footfall.needs_zone_by_template["tpl.zone_count.v1"] is False
    assert footfall.needs_zone_by_template["tpl.hotspot.v1"] is False


# --------------------------------------------------------------------------
# External packs
# --------------------------------------------------------------------------


def test_external_pack_loads(tmp_path):
    _write_pack(tmp_path, "custom", templates={"tpl.custom.t1.v1.json": _valid_template()})
    packs, errors = load_packs(str(tmp_path))
    assert errors == []
    custom = [p for p in packs if p.id == "custom"]
    assert len(custom) == 1
    assert custom[0].source == "external"
    assert custom[0].templates[0]["id"] == "tpl.custom.t1.v1"


def test_get_pack_finds_builtin_and_external(tmp_path):
    pack, _ = get_pack("ppe")
    assert pack.id == "ppe"
    _write_pack(tmp_path, "custom", templates={"tpl.custom.t1.v1.json": _valid_template()})
    pack, _errors = get_pack("custom", str(tmp_path))
    assert pack is not None and pack.id == "custom"
    missing, _errors = get_pack("nope", str(tmp_path))
    assert missing is None


# --------------------------------------------------------------------------
# Invalid-pack matrix: bad json, missing fields, unknown refs, dups, shadowing
# --------------------------------------------------------------------------


def test_invalid_json_reported_never_raises(tmp_path):
    _write_pack(tmp_path, "broken", raw_pack_json="{not json")
    packs, errors = load_packs(str(tmp_path))
    assert [p.id for p in packs if p.source == "external"] == []
    assert len(errors) == 1
    assert errors[0]["id"] == "broken"
    assert "not valid JSON" in errors[0]["error"]
    assert errors[0]["path"].endswith("broken")


def test_missing_required_field(tmp_path):
    manifest = _valid_manifest()
    del manifest["template_ids"]
    _write_pack(tmp_path, "nofields", manifest=manifest)
    _packs, errors = load_packs(str(tmp_path))
    assert "missing field: template_ids" in errors[0]["error"]


def test_unknown_template_reference(tmp_path):
    manifest = _valid_manifest(template_ids=["tpl.custom.t1.v1", "tpl.custom.missing.v1"])
    _write_pack(
        tmp_path,
        "unknownref",
        manifest=manifest,
        templates={"tpl.custom.t1.v1.json": _valid_template()},
    )
    _packs, errors = load_packs(str(tmp_path))
    assert "unknown template reference" in errors[0]["error"]
    assert "tpl.custom.missing.v1" in errors[0]["error"]


def test_duplicate_template_ids_in_manifest(tmp_path):
    manifest = _valid_manifest(template_ids=["tpl.custom.t1.v1", "tpl.custom.t1.v1"])
    _write_pack(
        tmp_path,
        "dupids",
        manifest=manifest,
        templates={"tpl.custom.t1.v1.json": _valid_template()},
    )
    _packs, errors = load_packs(str(tmp_path))
    assert "duplicate template_ids" in errors[0]["error"]


def test_duplicate_template_documents(tmp_path):
    doc = _valid_template()
    _write_pack(tmp_path, "dupdocs", templates={"a.json": doc, "b.json": dict(doc)})
    _packs, errors = load_packs(str(tmp_path))
    assert "duplicate template id" in errors[0]["error"]


def test_template_file_not_listed_in_manifest(tmp_path):
    _write_pack(
        tmp_path,
        "undeclared",
        templates={"undeclared.json": _valid_template("tpl.custom.other.v1")},
    )
    _packs, errors = load_packs(str(tmp_path))
    assert "not listed in template_ids" in errors[0]["error"]


def test_invalid_template_document(tmp_path):
    doc = _valid_template()
    del doc["type"]
    _write_pack(tmp_path, "baddoc", templates={"t.json": doc})
    _packs, errors = load_packs(str(tmp_path))
    assert "template 'type'" in errors[0]["error"]


def test_invalid_stage(tmp_path):
    manifest = _valid_manifest()
    manifest["stages"] = [{"name": "", "model": "x"}]
    _write_pack(tmp_path, "badstage", manifest=manifest, templates={"t.json": _valid_template()})
    _packs, errors = load_packs(str(tmp_path))
    assert "stages[0].name" in errors[0]["error"]


def test_external_cannot_shadow_builtin_template_ids(tmp_path):
    manifest = _valid_manifest("clone", template_ids=["tpl.ppe_missing.v1"])
    _write_pack(
        tmp_path,
        "clone",
        manifest=manifest,
        templates={"t.json": _valid_template("tpl.ppe_missing.v1")},
    )
    _packs, errors = load_packs(str(tmp_path))
    assert "reserved by builtin packs" in errors[0]["error"]


def test_missing_plugin_dir_reported(tmp_path):
    packs, errors = load_packs(str(tmp_path / "does-not-exist"))
    assert {p.id for p in packs} == EXPECTED_BUILTIN  # builtins unaffected
    assert len(errors) == 1
    assert "does not exist" in errors[0]["error"]


def test_error_entry_also_logged(tmp_path, caplog):
    _write_pack(tmp_path, "broken2", raw_pack_json="nope")
    with caplog.at_level(logging.WARNING, logger="nanovision.plugins.loader"):
        _packs, errors = load_packs(str(tmp_path))
    assert errors
    assert any("broken2" in r.getMessage() for r in caplog.records)


def test_load_pack_missing_directory(tmp_path):
    pack, err = load_pack(tmp_path / "ghost", "external")
    assert pack is None
    assert "not a directory" in err
