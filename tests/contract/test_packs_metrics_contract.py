"""Contract tests for the /metrics and /packs endpoints.

Kept deliberately small: pins the error-envelope shape, the auth gate, and
the 404-free list contract for the new routers. Full behavioral coverage
lives in tests/api/test_metrics_api.py and tests/api/test_packs_api.py.
"""

from __future__ import annotations

import importlib
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _require_modules(*names: str) -> None:
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.metrics", "nanovision.plugins")

API = "/api/v1"


# ---------------------------------------------------------------------------
# Fixtures (mirrors tests/api/conftest.py: hermetic per-test data dir)
# ---------------------------------------------------------------------------


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    for var in list(os.environ):
        if var.startswith("NV_"):
            monkeypatch.delenv(var, raising=False)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    from nanovision.config import Settings

    return Settings(data_dir=data_dir)


@pytest.fixture()
def app(settings):
    from nanovision.server.app import create_app

    return create_app(settings)


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Contract pins
# ---------------------------------------------------------------------------


def test_metrics_endpoints_exist_and_enveloped(client):
    client.get(f"{API}/system/ping")  # warmup
    for path in ("/metrics/latest", "/metrics/keys", "/metrics/series"):
        response = client.get(f"{API}{path}")
        # Before pipeline wiring these 503 with the standard envelope; with a
        # missing required param the answer is a 400 validation envelope.
        assert response.status_code in (200, 400, 503), (path, response.status_code)
        body = response.json()
        if response.status_code != 200:
            assert set(body) == {"error"}
            assert {"code", "message", "details"} <= set(body["error"])


def test_packs_list_contract(client):
    response = client.get(f"{API}/packs")
    assert response.status_code == 200
    body = response.json()
    assert {"items", "total", "errors"} <= set(body)
    assert body["total"] == len(body["items"])
    for item in body["items"]:
        for key in ("id", "name", "version", "template_ids", "installed"):
            assert key in item


def test_packs_apply_unknown_pack_envelope(client):
    response = client.post(f"{API}/packs/no-such-pack/apply", json={"camera_ids": ["whatever"]})
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert body["error"]["details"] == {}


def test_new_routers_require_api_token(settings):
    """With NV_API_TOKEN set, the new routers require the bearer token too."""
    import dataclasses

    from fastapi.testclient import TestClient

    from nanovision.server.app import create_app

    settings_obj = dataclasses.replace(settings, api_token="sekrit")
    with TestClient(create_app(settings_obj)) as c:
        assert c.get(f"{API}/metrics/latest").status_code == 401
        assert c.get(f"{API}/packs").status_code == 401
        assert c.post(f"{API}/packs/ppe/apply", json={"camera_ids": ["x"]}).status_code == 401
        ok = c.get(f"{API}/metrics/latest", headers={"Authorization": "Bearer sekrit"})
        assert ok.status_code in (200, 503)  # 503 when metrics not yet wired
