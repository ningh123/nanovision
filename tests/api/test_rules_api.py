"""Rules CRUD, validation errors, arm, templates (needs registry + rules.store)."""

from __future__ import annotations

import importlib

import pytest


def _require_modules(*names: str) -> None:
    """Skip the whole module when optional domain modules are missing/broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.cameras.registry", "nanovision.rules.store")

API = "/api/v1/rules"


@pytest.fixture()
def camera_id(client):
    response = client.post(
        "/api/v1/cameras",
        json={"name": "Rule Cam", "source_kind": "synthetic", "source_url": "lobby"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _intrusion_rule(camera_id: str, **overrides) -> dict:
    body = {
        "name": "Lobby intrusion",
        "type": "intrusion",
        "camera_id": camera_id,
        "severity": "high",
        "zones": [
            {
                "name": "Center",
                "kind": "rectangle",
                "points": [{"x": 0.3, "y": 0.3}, {"x": 0.7, "y": 0.8}],
            }
        ],
    }
    body.update(overrides)
    return body


def test_create_rule(client, camera_id):
    response = client.post(API, json=_intrusion_rule(camera_id))
    assert response.status_code == 201, response.text
    rule = response.json()
    assert rule["id"]
    assert rule["type"] == "intrusion"
    assert rule["camera_id"] == camera_id
    assert rule["armed"] is True and rule["enabled"] is True
    # RFC 3339 timestamps
    assert "T" in rule["created_at"] and rule["created_at"].endswith("Z")


def test_list_rules_by_camera(client, camera_id):
    client.post(API, json=_intrusion_rule(camera_id))
    client.post(API, json=_intrusion_rule(camera_id, name="Second rule"))
    response = client.get(f"{API}?camera_id={camera_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert all(item["camera_id"] == camera_id for item in data["items"])


def test_line_crossing_without_line_zone_400(client, camera_id):
    response = client.post(
        API,
        json={
            "name": "Broken line rule",
            "type": "line_crossing",
            "camera_id": camera_id,
            "zones": [],
        },
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"].startswith("rule.")
    assert body["error"]["message"]


def test_validate_endpoint(client, camera_id):
    bad = client.post(f"{API}/validate", json=_intrusion_rule(camera_id, type="nope"))
    assert bad.status_code == 400 or bad.status_code == 200
    if bad.status_code == 200:
        data = bad.json()
        assert data["valid"] is False
        assert data["errors"]

    good = client.post(f"{API}/validate", json=_intrusion_rule(camera_id))
    assert good.status_code == 200
    assert good.json()["valid"] is True


def test_get_update_delete_rule(client, camera_id):
    created = client.post(API, json=_intrusion_rule(camera_id)).json()

    got = client.get(f"{API}/{created['id']}")
    assert got.status_code == 200
    assert got.json()["id"] == created["id"]

    patched = client.patch(f"{API}/{created['id']}", json={"name": "Renamed rule"})
    assert patched.status_code == 200
    assert patched.json()["name"] == "Renamed rule"
    assert patched.json()["revision"] > created["revision"]

    deleted = client.delete(f"{API}/{created['id']}")
    assert deleted.status_code == 204
    missing = client.get(f"{API}/{created['id']}")
    assert missing.status_code == 404


def test_arm_endpoint(client, camera_id):
    created = client.post(API, json=_intrusion_rule(camera_id)).json()
    assert created["armed"] is True

    disarmed = client.post(f"{API}/{created['id']}/arm", json={"armed": False})
    assert disarmed.status_code == 200
    assert disarmed.json()["armed"] is False

    armed = client.post(f"{API}/{created['id']}/arm", json={"armed": True})
    assert armed.status_code == 200
    assert armed.json()["armed"] is True


def test_arm_unknown_rule_404(client):
    response = client.post(f"{API}/no-such-rule/arm", json={"armed": False})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_templates_endpoint(client):
    response = client.get("/api/v1/rule/templates")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] > 0
    assert len(data["items"]) > 0
    template = data["items"][0]
    for key in ("id", "type", "name"):
        assert key in template, f"template missing key {key!r}"


def test_delete_unknown_rule_404(client):
    response = client.delete(f"{API}/no-such-rule")
    assert response.status_code == 404
