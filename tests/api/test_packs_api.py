"""API tests for /packs: builtin listing, external-dir errors, and the apply
matrix (create/kept/idempotent/dry_run/404/custom-model warning/409 passthrough)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

API = "/api/v1/packs"


def _with_plugins(settings, plugin_dir, **extra):
    """Frozen dataclass Settings -> copy with plugin_dir (and extras) applied."""
    import dataclasses

    return dataclasses.replace(settings, plugin_dir=plugin_dir, **extra)


def _write_pack(
    root,
    pack_id,
    template_type="camera_offline",
    template_id=None,
    needs_zone=False,
    *,
    manifest=None,
    templates=None,
    raw_pack_json=None,
):
    """Write a pack dir; defaults to a zone-free camera_offline template so
    creation works against ANY build state (legacy + registry families)."""
    template_id = template_id or f"tpl.{pack_id}.t1.v1"
    pack_dir = root / pack_id
    (pack_dir / "templates").mkdir(parents=True)
    if raw_pack_json is not None:
        (pack_dir / "pack.json").write_text(raw_pack_json, encoding="utf-8")
    else:
        manifest = manifest or {
            "id": pack_id,
            "name": f"Pack {pack_id}",
            "version": "1.0.0",
            "description": "test",
            "categories": ["health"],
            "stages": [],
            "labels": {},
            "template_ids": [template_id],
            "metrics": [],
            "requirements": {},
        }
        (pack_dir / "pack.json").write_text(json.dumps(manifest), encoding="utf-8")
    for filename, doc in (
        templates
        or {
            f"{template_id}.json": {
                "id": template_id,
                "type": template_type,
                "name": f"T {template_id}",
                "category": "health",
                "description": "d",
                "defaults": {
                    "objects": [],
                    "severity": "low",
                    "cooldown_seconds": 30.0,
                    "params": {"offline_seconds": 15.0},
                },
                "zone_hint": "No zones needed.",
                "needs_zone": needs_zone,
                "pack": pack_id,
            }
        }
    ).items():
        payload = doc if isinstance(doc, str) else json.dumps(doc)
        (pack_dir / "templates" / filename).write_text(payload, encoding="utf-8")
    return pack_dir


@pytest.fixture()
def camera(client):
    """One synthetic camera created through the API; returns its id."""
    response = client.post(
        "/api/v1/cameras",
        json={"name": "Pack Cam", "source_kind": "synthetic", "source_url": "street"},
    )
    assert response.status_code in (200, 201), response.text
    return response.json()["id"]


# --------------------------------------------------------------------------
# GET /packs
# --------------------------------------------------------------------------


def test_list_packs_builtins(client):
    response = client.get(API)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 4
    ids = {item["id"] for item in body["items"]}
    assert ids == {"ppe", "smoking", "parking", "footfall"}
    for item in body["items"]:
        assert item["installed"] is False
        assert isinstance(item["template_ids"], list) and item["template_ids"]
        assert item["source"] == "builtin"
    assert body["errors"] == []


def test_list_packs_installed_flag(client, camera):
    state = client.app.state.nanovision
    state.rule_store.create(
        {
            "name": "installed rule",
            "type": "camera_offline",
            "camera_id": camera,
            "pack_id": "ppe",
            "template_id": "tpl.ppe_missing.v1",
        }
    )
    body = client.get(API).json()
    installed = {item["id"]: item["installed"] for item in body["items"]}
    assert installed["ppe"] is True
    assert installed["smoking"] is False


def test_list_packs_invalid_external_pack_surfaced(client, settings, tmp_path):
    (tmp_path / "ext" / "broken").mkdir(parents=True)
    (tmp_path / "ext" / "broken" / "pack.json").write_text("{bad json", encoding="utf-8")
    _write_pack(tmp_path / "ext", "goodpack")
    settings_obj = _with_plugins(settings, str(tmp_path / "ext"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        body = c.get(API).json()
    assert body["total"] == 5  # 4 builtin + goodpack
    assert {item["id"] for item in body["items"]} >= {"goodpack"}
    assert len(body["errors"]) == 1
    assert body["errors"][0]["id"] == "broken"
    assert "not valid JSON" in body["errors"][0]["error"]


# --------------------------------------------------------------------------
# POST /packs/{id}/apply — validation
# --------------------------------------------------------------------------


def _apply(client, pack_id, camera_ids, **extra):
    return client.post(f"{API}/{pack_id}/apply", json={"camera_ids": camera_ids, **extra})


def test_apply_unknown_pack_404(client, camera):
    response = _apply(client, "no-such-pack", [camera])
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_apply_requires_camera_ids(client, camera):
    for bad in ([], "cam", [{"x": 1}], [""]):
        response = _apply(client, "ppe", bad)
        assert response.status_code == 400, bad
        assert response.json()["error"]["code"] == "validation_failed"


def test_apply_unknown_camera_404_listing_id(client):
    response = _apply(client, "ppe", ["ghost-cam"])
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "unknown_camera"
    assert body["error"]["details"]["unknown_camera_ids"] == ["ghost-cam"]


def test_apply_rejects_bad_flags(client, camera):
    assert _apply(client, "ppe", [camera], armed="maybe").status_code == 400
    assert _apply(client, "ppe", [camera], dry_run="maybe").status_code == 400
    assert _apply(client, "ppe", [camera], model_path="   ").status_code == 400


def test_apply_caps_camera_ids_at_max_cameras(settings, tmp_path):
    settings_obj = _with_plugins(settings, None, max_cameras=2)
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        response = c.post(f"{API}/ppe/apply", json={"camera_ids": ["a", "b", "c"]})
    assert response.status_code == 400
    assert "at most 2" in response.json()["error"]["message"]


# --------------------------------------------------------------------------
# POST /packs/{id}/apply — create / kept / idempotent / dry_run
# --------------------------------------------------------------------------


def test_apply_creates_rules_with_provenance(client, camera, settings, tmp_path):
    _write_pack(tmp_path / "packs", "healthz", needs_zone=False)
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        response = c.post(f"{API}/healthz/apply", json={"camera_ids": [cam_id], "armed": True})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["pack_id"] == "healthz"
        assert result["dry_run"] is False
        per_cam = result["results"][0]
        assert per_cam["camera_id"] == cam_id
        rule_entry = per_cam["rules"][0]
        assert rule_entry["status"] == "created"
        assert rule_entry["needs_zone"] is False
        assert rule_entry["id"]
        # Provenance + armed state persisted.
        state = c.app.state.nanovision
        rules = state.rule_store.list(cam_id)
        assert len(rules) == 1
        assert rules[0].pack_id == "healthz"
        assert rules[0].template_id == "tpl.healthz.t1.v1"
        assert rules[0].armed is True


def test_apply_idempotent_reapply_keeps_rules(client, settings, tmp_path):
    _write_pack(tmp_path / "packs", "healthz")
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        first = c.post(f"{API}/healthz/apply", json={"camera_ids": [cam_id]}).json()
        created_id = first["results"][0]["rules"][0]["id"]
        second = c.post(f"{API}/healthz/apply", json={"camera_ids": [cam_id]}).json()
        entry = second["results"][0]["rules"][0]
        assert entry["status"] == "kept"  # re-apply updates nothing on existing rules
        assert entry["id"] == created_id
        state = c.app.state.nanovision
        assert state.rule_store.count() == 1  # never duplicates


def test_apply_dry_run_returns_plan_without_writes(client, settings, tmp_path):
    _write_pack(tmp_path / "packs", "healthz")
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        response = c.post(f"{API}/healthz/apply", json={"camera_ids": [cam_id], "dry_run": True})
        assert response.status_code == 200
        body = response.json()
        assert body["dry_run"] is True
        entry = body["results"][0]["rules"][0]
        assert entry["status"] == "would_create"
        assert entry["id"] is None
        state = c.app.state.nanovision
        assert state.rule_store.count() == 0  # no writes happened


def test_apply_armed_false_creates_disarmed(client, settings, tmp_path):
    _write_pack(tmp_path / "packs", "healthz")
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        c.post(f"{API}/healthz/apply", json={"camera_ids": [cam_id], "armed": False})
        state = c.app.state.nanovision
        assert state.rule_store.list(cam_id)[0].armed is False


def test_apply_zone_requiring_template_reports_error_per_template(client, settings, tmp_path):
    """Counting needs a line zone: the template fails without one, the request
    still succeeds (per-template error entry, deterministic in every build)."""
    _write_pack(
        tmp_path / "packs",
        "lines",
        template_type="counting",
        template_id="tpl.lines.t1.v1",
        needs_zone=True,
    )
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        response = c.post(f"{API}/lines/apply", json={"camera_ids": [cam_id]})
    assert response.status_code == 200
    entry = response.json()["results"][0]["rules"][0]
    assert entry["status"] == "error"
    assert "zone" in entry["error"].lower()
    assert entry["needs_zone"] is True
    assert entry["id"] is None


def test_apply_template_with_default_zone_creates(client, settings, tmp_path):
    """A template carrying a default line zone creates cleanly."""
    tid = "tpl.lines2.t1.v1"
    doc = {
        "id": tid,
        "type": "counting",
        "name": "count line",
        "category": "metric",
        "description": "d",
        "defaults": {
            "objects": ["person"],
            "severity": "low",
            "zones": [
                {
                    "name": "gate",
                    "kind": "line",
                    "points": [{"x": 0.1, "y": 0.5}, {"x": 0.9, "y": 0.5}],
                    "direction": "both",
                }
            ],
            "params": {"direction": "both", "interval_seconds": 1},
        },
        "zone_hint": "line",
        "needs_zone": False,
        "pack": "lines2",
    }
    _write_pack(
        tmp_path / "packs",
        "lines2",
        template_type="counting",
        template_id=tid,
        needs_zone=False,
        templates={f"{tid}.json": doc},
    )
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        response = c.post(f"{API}/lines2/apply", json={"camera_ids": [cam_id]})
    assert response.status_code == 200
    entry = response.json()["results"][0]["rules"][0]
    assert entry["status"] == "created"


# --------------------------------------------------------------------------
# POST /packs/{id}/apply — builtin pack stage warnings
# --------------------------------------------------------------------------


def test_apply_ppe_warns_stage_pending_model(client, camera):
    response = _apply(client, "ppe", [camera])
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert any(w.startswith("stage_pending_model") for w in result["warnings"])
    assert "ppe" in result["warnings"][0]  # names the stage
    # The stage is still configured (with its custom: model) so the UI can
    # prompt for weights.
    assert result["camera_updated"] is True
    state = client.app.state.nanovision
    stages = state.registry.get(camera).analysis.model_dump().get("stages") or []
    assert stages and stages[0]["model"].startswith("custom:")
    # Rules still processed (created or gracefully errored per build state).
    assert {r["template_id"] for r in result["rules"]} == {"tpl.ppe_missing.v1"}
    assert all(r["status"] in ("created", "kept", "error") for r in result["rules"])


def test_apply_ppe_with_model_path_clears_pending_warning(client, camera):
    response = _apply(client, "ppe", [camera], model_path="data/models/ppe.pt")
    assert response.status_code == 200
    warnings = response.json()["results"][0]["warnings"]
    assert not any(w.startswith("stage_pending_model") for w in warnings)


def test_apply_pack_without_stages_has_no_warnings(client, settings, tmp_path):
    _write_pack(tmp_path / "packs", "healthz")
    settings_obj = _with_plugins(settings, str(tmp_path / "packs"))
    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    with TestClient(create_app(settings_obj)) as c:
        c.post(
            "/api/v1/cameras",
            json={"name": "Cam X", "source_kind": "synthetic", "source_url": "street"},
        )
        cam_id = c.get("/api/v1/cameras").json()["items"][0]["id"]
        result = c.post(f"{API}/healthz/apply", json={"camera_ids": [cam_id]}).json()
    assert result["results"][0]["warnings"] == []


# --------------------------------------------------------------------------
# Revision conflict passthrough (409 envelope flows from the registry)
# --------------------------------------------------------------------------


def test_apply_camera_revision_conflict_passes_through(client, camera, monkeypatch):
    """The handler never catches RevisionConflict: the app handler 409s it."""
    from nanovision.cameras.registry import RevisionConflict

    state = client.app.state.nanovision

    def boom(camera_id, patch, revision=None):
        raise RevisionConflict("revision mismatch: expected 99, got 1")

    monkeypatch.setattr(state.registry, "update", boom)
    response = _apply(client, "ppe", [camera])  # ppe has stages -> update path
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "revision_mismatch"


def test_apply_patches_camera_stages_idempotently(client, camera):
    """Stage merge: pack stage persisted, custom model replaced, re-apply is a no-op."""
    response = _apply(client, "ppe", [camera], model_path="data/models/ppe.pt")
    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["camera_updated"] is True
    state = client.app.state.nanovision
    cam = state.registry.get(camera)
    stages = cam.analysis.model_dump().get("stages")
    assert stages and stages[0]["name"] == "ppe"
    assert stages[0]["model"] == "data/models/ppe.pt"  # custom: replaced
    # Re-apply is idempotent: same stages, no revision churn.
    revision_before = cam.revision
    response2 = _apply(client, "ppe", [camera], model_path="data/models/ppe.pt")
    assert response2.json()["results"][0]["camera_updated"] is False
    assert state.registry.get(camera).revision == revision_before
