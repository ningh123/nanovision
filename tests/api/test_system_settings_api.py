"""GET /system/settings: read-only effective config + storage usage."""

from __future__ import annotations

import json
import shutil

from fastapi.testclient import TestClient

API = "/api/v1/system/settings"

SERVER_KEYS = (
    "host",
    "port",
    "api_token_set",
    "max_cameras",
    "log_level",
    "allow_private_webhooks",
)
ANALYSIS_KEYS = ("device", "model", "confidence", "image_size", "analysis_max_fps", "workers")
RETENTION_KEYS = ("mode", "rules")
RULE_KEYS = (
    "enabled",
    "event_keep_days",
    "event_max_mb",
    "reid_keep_days",
    "reid_max_mb",
    "metrics_keep_days",
    "metrics_max_mb",
    "logs_keep_days",
    "logs_max_mb",
    "global_max_mb",
    "sweep_interval_seconds",
    "updated_at",
)
MEDIA_KEYS = (
    "jpeg_quality",
    "clip_ring_seconds",
    "clip_post_seconds",
    "clip_width",
    "rtsp_transport",
)
REID_KEYS = ("mode", "max_tracks", "embedder")
STORAGE_KEYS = (
    "db_bytes",
    "clips_bytes",
    "snapshots_bytes",
    "evidence_bytes",
    "reid_bytes",
    "models_bytes",
    "data_free_bytes",
)
GROUP_KEYS = (
    "server",
    "analysis",
    "retention",
    "media",
    "reid",
    "metrics_push",
    "storage",
    "paths",
)


def test_settings_shape(client):
    response = client.get(API)
    assert response.status_code == 200
    data = response.json()
    for group in GROUP_KEYS:
        assert group in data, f"missing group {group!r}"
    for key in SERVER_KEYS:
        assert key in data["server"], f"missing server.{key}"
    assert isinstance(data["server"]["api_token_set"], bool)
    assert isinstance(data["server"]["port"], int)
    assert isinstance(data["server"]["max_cameras"], int)
    assert isinstance(data["server"]["allow_private_webhooks"], bool)
    for key in ANALYSIS_KEYS:
        assert key in data["analysis"], f"missing analysis.{key}"
    assert set(data["analysis"]["device"]) == {"requested", "resolved"}
    assert isinstance(data["analysis"]["workers"], int)
    assert data["analysis"]["confidence"] == 0.35
    assert data["analysis"]["image_size"] == 640
    for key in RETENTION_KEYS:
        assert key in data["retention"]
    assert set(data["retention"]) == set(RETENTION_KEYS)
    assert data["retention"]["mode"] == "runtime"
    rules = data["retention"]["rules"]
    assert set(rules) == set(RULE_KEYS)
    assert rules["enabled"] is True
    assert rules["event_keep_days"] == 30
    assert rules["reid_keep_days"] == 7
    assert rules["metrics_keep_days"] == 7
    assert rules["logs_keep_days"] == 14
    assert rules["global_max_mb"] == 0
    assert rules["sweep_interval_seconds"] == 3600
    assert rules["updated_at"] is None
    for key in MEDIA_KEYS:
        assert key in data["media"], f"missing media.{key}"
    assert data["media"]["rtsp_transport"] == "tcp"
    for key in REID_KEYS:
        assert key in data["reid"]
    assert data["reid"]["mode"] == "auto"
    assert data["reid"]["max_tracks"] == 50000
    assert data["metrics_push"]["max_rate"] == 20
    for key in STORAGE_KEYS:
        assert key in data["storage"], f"missing storage.{key}"
        assert isinstance(data["storage"][key], int) and data["storage"][key] >= 0
    assert set(data["paths"]) == {"data_dir", "db_path"}
    assert data["paths"]["data_dir"].endswith("data")
    assert data["paths"]["db_path"].endswith("nanovision.db")


def test_settings_token_redacted_when_unset(client):
    data = client.get(API).json()
    assert data["server"]["api_token_set"] is False
    # never a token value, only the boolean
    assert "token_value" not in json.dumps(data)


def test_settings_token_boolean_only(tmp_path, monkeypatch):
    """With a token configured the endpoint reports True and never the token."""
    data_dir = tmp_path / "settings-token-data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    monkeypatch.delenv("NV_API_TOKEN", raising=False)

    from nanovision.config import Settings
    from nanovision.server.app import create_app

    app = create_app(Settings(data_dir=data_dir, api_token="super-secret-value"))
    with TestClient(app) as client:
        response = client.get(API, headers={"Authorization": "Bearer super-secret-value"})
        assert response.status_code == 200
        server = response.json()["server"]
        assert server["api_token_set"] is True
        assert set(server) == set(SERVER_KEYS)  # no extra token-bearing field
        assert "super-secret-value" not in json.dumps(response.json())


def test_settings_storage_math(client, settings):
    """Directory walks sum file sizes; evidence is not double-counted."""
    data_dir = settings.data_dir
    (data_dir / "models").mkdir(parents=True, exist_ok=True)
    (data_dir / "models" / "weights.bin").write_bytes(b"x" * 1234)
    (data_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    (data_dir / "snapshots" / "frame.jpg").write_bytes(b"y" * 50)
    (data_dir / "snapshots" / "evidence").mkdir(parents=True, exist_ok=True)
    (data_dir / "snapshots" / "evidence" / "ev.jpg").write_bytes(b"z" * 100)
    (data_dir / "reid" / "crops").mkdir(parents=True, exist_ok=True)
    (data_dir / "reid" / "crops" / "c.jpg").write_bytes(b"w" * 7)
    (data_dir / "clips").mkdir(parents=True, exist_ok=True)
    (data_dir / "clips" / "e.mp4").write_bytes(b"v" * 999)

    storage = client.get(API).json()["storage"]
    assert storage["models_bytes"] == 1234
    assert storage["snapshots_bytes"] == 50  # evidence subtree excluded here
    assert storage["evidence_bytes"] == 100
    assert storage["reid_bytes"] == 7
    assert storage["clips_bytes"] == 999
    assert storage["db_bytes"] > 0  # db file exists after the lifespan
    assert storage["data_free_bytes"] > 0


def test_settings_missing_dirs_tolerated(client, settings):
    """Deleted storage directories yield 0, never an error."""
    shutil.rmtree(settings.clips_dir, ignore_errors=True)
    shutil.rmtree(settings.models_dir, ignore_errors=True)
    shutil.rmtree(settings.snapshots_dir, ignore_errors=True)
    response = client.get(API)
    assert response.status_code == 200
    storage = response.json()["storage"]
    assert storage["clips_bytes"] == 0
    assert storage["models_bytes"] == 0
    assert storage["snapshots_bytes"] == 0
    assert storage["evidence_bytes"] == 0


def test_settings_read_only_view_no_secret_fields(client, settings):
    """Read-only view: exact key sets, no secret-bearing or patch fields."""
    data = client.get(API).json()
    assert set(data["server"]) == set(SERVER_KEYS)
    assert set(data["paths"]) == {"data_dir", "db_path"}  # no plugin_dir etc.
    assert settings.api_token is None
    assert data["server"]["api_token_set"] is False
