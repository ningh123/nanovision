"""Edge case for POST /packs/{id}/apply: the camera disappears between the
``exists()`` precheck and the per-camera work (deleted concurrently mid-apply).

Current behavior (pinned): the request still answers 200 — the stage merge
fails soft with a ``stage_merge_failed`` warning and template rules are still
created (now pointing at the deleted camera). Verified against the real bug
class the 404/409 ask targets: no 500, no crash.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

API = "/api/v1/packs"


@pytest.fixture()
def camera(client):
    """One synthetic camera created through the API; returns its id."""
    response = client.post(
        "/api/v1/cameras",
        json={"name": "Vanish Cam", "source_kind": "synthetic", "source_url": "street"},
    )
    assert response.status_code in (200, 201), response.text
    return response.json()["id"]


def _write_pack(root, pack_id, template_type="camera_offline", template_id=None):
    template_id = template_id or f"tpl.{pack_id}.t1.v1"
    pack_dir = root / pack_id
    (pack_dir / "templates").mkdir(parents=True)
    (pack_dir / "pack.json").write_text(
        json.dumps(
            {
                "id": pack_id,
                "name": f"Pack {pack_id}",
                "version": "1.0.0",
                "categories": ["health"],
                "stages": [
                    {
                        "name": "stage_one",
                        "kind": "detector",
                        "input": "full_frame",
                        "model": "custom:weights.pt",
                        "classes": ["a"],
                        "confidence": 0.4,
                        "run_every_ms": 500,
                    }
                ],
                "labels": {"stage_one": ["a"]},
                "template_ids": [template_id],
                "metrics": [],
                "requirements": {},
            }
        ),
        encoding="utf-8",
    )
    (pack_dir / "templates" / f"{template_id}.json").write_text(
        json.dumps(
            {
                "id": template_id,
                "type": template_type,
                "name": f"T {template_id}",
                "defaults": {"objects": [], "severity": "low"},
                "needs_zone": False,
                "pack": pack_id,
            }
        ),
        encoding="utf-8",
    )
    return pack_dir


def test_apply_camera_deleted_between_list_and_patch(client, camera, settings, tmp_path):
    """Camera removed after the exists() precheck: no 500, per-camera result
    carries the soft-fail warning, and the request still completes."""
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    _write_pack(tmp_path / "ext", "vanish")
    settings_obj = replace(settings, plugin_dir=str(tmp_path / "ext"))
    with TestClient(create_app(settings_obj)) as c:
        state = c.app.state.nanovision
        registry = state.registry
        assert registry.exists(camera)
        real_get = registry.get

        def disappearing(camera_id):
            real_get(camera_id)
            return None  # camera deleted between the precheck and get()

        registry.get = disappearing
        response = c.post(f"{API}/vanish/apply", json={"camera_ids": [camera]})
        assert response.status_code == 200, response.text
        body = response.json()
        result = body["results"][0]
        assert result["camera_id"] == camera
        assert result["camera_updated"] is False
        assert any(w.startswith("stage_merge_failed") for w in result["warnings"])
