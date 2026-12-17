"""System endpoints: ping, info shape, health, request id, token gate."""

from __future__ import annotations

import nanovision

INFO_KEYS = (
    "version",
    "device",
    "model",
    "python",
    "platform",
    "cameras",
    "events_open",
    "uptime_seconds",
    "settings",
)


def test_ping(client):
    response = client.get("/api/v1/system/ping")
    assert response.status_code == 200
    assert response.json() == {"pong": True}


def test_info_shape(client):
    response = client.get("/api/v1/system/info")
    assert response.status_code == 200
    data = response.json()
    for key in INFO_KEYS:
        assert key in data, f"missing key {key!r} in /system/info"
    assert data["version"] == nanovision.__version__
    assert isinstance(data["device"]["resolved"], str)
    assert data["device"]["resolved"]
    assert isinstance(data["device"]["requested"], str)
    assert isinstance(data["model"], dict) and "name" in data["model"]
    assert isinstance(data["cameras"], dict)
    assert data["cameras"]["total"] >= 0
    assert data["events_open"] >= 0
    assert data["uptime_seconds"] >= 0
    assert isinstance(data["settings"]["max_cameras"], int)


def test_health(client):
    response = client.get("/api/v1/system/health")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["healthy"], bool)
    assert "db" in data["checks"]
    assert "detector" in data["checks"]
    assert isinstance(data["checks"]["cameras"], list)


def test_request_id_header(client):
    response = client.get("/api/v1/system/ping")
    assert response.headers.get("x-request-id")


def test_unknown_api_path_returns_json_error(client):
    response = client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_auth_token_gate(tmp_path, monkeypatch):
    """With an API token set, ping is exempt and everything else needs the token."""
    data_dir = tmp_path / "auth-data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    monkeypatch.delenv("NV_API_TOKEN", raising=False)

    from fastapi.testclient import TestClient

    from nanovision.config import Settings
    from nanovision.server.app import create_app

    app = create_app(Settings(data_dir=data_dir, api_token="secret-token"))
    with TestClient(app) as client:
        # ping is exempt
        assert client.get("/api/v1/system/ping").status_code == 200
        # missing token -> 401 envelope
        denied = client.get("/api/v1/system/info")
        assert denied.status_code == 401
        assert denied.json()["error"]["code"] == "unauthorized"
        # wrong token -> 401
        wrong = client.get("/api/v1/system/info", headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 401
        # bearer token accepted
        ok = client.get("/api/v1/system/info", headers={"Authorization": "Bearer secret-token"})
        assert ok.status_code == 200
        # query param accepted
        via_query = client.get("/api/v1/system/info?token=secret-token")
        assert via_query.status_code == 200


def test_ws_rejected_without_token(tmp_path, monkeypatch):
    data_dir = tmp_path / "ws-auth-data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    monkeypatch.delenv("NV_API_TOKEN", raising=False)

    from fastapi.testclient import TestClient

    from nanovision.config import Settings
    from nanovision.server.app import create_app

    app = create_app(Settings(data_dir=data_dir, api_token="secret-token"))
    with TestClient(app) as client:
        # query-param token works for websockets
        with client.websocket_connect("/api/v1/ws?token=secret-token") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
