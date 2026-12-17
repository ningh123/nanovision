"""Shared fixtures for the API test suite.

Every test gets an isolated temp data dir: ``NV_*`` environment variables are
cleared and the app is built from an explicit ``Settings`` so host/user env
cannot leak in. The ``client`` fixture runs the full lifespan
(``with TestClient(app)``).
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Hermetic Settings rooted in a per-test temp directory."""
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


@pytest.fixture()
def state(client):
    """The AppState built by the lifespan (registry/stores/engine may be None)."""
    return client.app.state.nanovision
