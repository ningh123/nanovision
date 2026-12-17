"""Settings construction-time env reading.

The five historically import-time fields (host, device, model, log_level,
api_token) must now be read at construction, so monkeypatching env AFTER
import takes effect. New vars validate/clamp like the existing ones.
"""

from __future__ import annotations

import logging

from nanovision.config import Settings, load_settings


def test_env_read_at_construction_not_import(monkeypatch):
    """Setting env after importing nanovision.config must still be honored."""
    monkeypatch.setenv("NV_HOST", "0.0.0.0")
    monkeypatch.setenv("NV_DEVICE", "cpu")
    monkeypatch.setenv("NV_MODEL", "custom.pt")
    monkeypatch.setenv("NV_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("NV_API_TOKEN", "secret")
    settings = Settings()
    assert settings.host == "0.0.0.0"
    assert settings.device == "cpu"
    assert settings.model == "custom.pt"
    assert settings.log_level == "DEBUG"
    assert settings.api_token == "secret"


def test_explicit_kwargs_win_over_env(monkeypatch):
    monkeypatch.setenv("NV_HOST", "from-env")
    settings = Settings(host="from-kwarg")
    assert settings.host == "from-kwarg"


def test_defaults_when_env_absent(monkeypatch):
    for var in ("NV_HOST", "NV_DEVICE", "NV_MODEL", "NV_LOG_LEVEL", "NV_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings()
    assert settings.host == "127.0.0.1"
    assert settings.device == "auto"
    assert settings.model == "yolo11n.pt"
    assert settings.log_level == "INFO"
    assert settings.api_token is None


def test_empty_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("NV_HOST", "")
    monkeypatch.setenv("NV_API_TOKEN", "")
    settings = Settings()
    assert settings.host == "127.0.0.1"
    assert settings.api_token is None


def test_load_settings_reads_env(monkeypatch):
    monkeypatch.setenv("NV_HOST", "from-load")
    assert load_settings().host == "from-load"


# --------------------------------------------------------------------------
# Env vars: defaults, overrides, clamping, invalid fallbacks
# --------------------------------------------------------------------------


def test_new_vars_defaults(monkeypatch):
    for name in (
        "NV_ANALYSIS_WORKERS",
        "NV_REID_ENABLED",
        "NV_REID_MAX_TRACKS",
        "NV_REID_EMBEDDER",
        "NV_RTSP_TRANSPORT",
        "NV_PLUGIN_DIR",
        "NV_METRICS_MAX_RATE",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = Settings()
    assert settings.analysis_workers == 1
    assert settings.reid_enabled == "auto"
    assert settings.reid_max_tracks == 50000
    assert settings.reid_embedder == "auto"
    assert settings.rtsp_transport == "tcp"
    assert settings.plugin_dir is None
    assert settings.metrics_max_rate == 20


def test_new_vars_env_overrides(monkeypatch):
    monkeypatch.setenv("NV_ANALYSIS_WORKERS", "4")
    monkeypatch.setenv("NV_REID_ENABLED", "1")
    monkeypatch.setenv("NV_REID_MAX_TRACKS", "1000")
    monkeypatch.setenv("NV_REID_EMBEDDER", "osnet")
    monkeypatch.setenv("NV_RTSP_TRANSPORT", "udp")
    monkeypatch.setenv("NV_PLUGIN_DIR", "/opt/nv-packs")
    monkeypatch.setenv("NV_METRICS_MAX_RATE", "5")
    settings = Settings()
    assert settings.analysis_workers == 4
    assert settings.reid_enabled == "1"
    assert settings.reid_max_tracks == 1000
    assert settings.reid_embedder == "osnet"
    assert settings.rtsp_transport == "udp"
    assert settings.plugin_dir == "/opt/nv-packs"
    assert settings.metrics_max_rate == 5


def test_int_vars_clamped(monkeypatch):
    monkeypatch.setenv("NV_ANALYSIS_WORKERS", "99")
    monkeypatch.setenv("NV_METRICS_MAX_RATE", "0")
    monkeypatch.setenv("NV_REID_MAX_TRACKS", "-3")
    settings = Settings()
    assert settings.analysis_workers == 8  # clamped to max
    assert settings.metrics_max_rate == 1  # clamped to min
    assert settings.reid_max_tracks == 1  # clamped to min

    monkeypatch.setenv("NV_ANALYSIS_WORKERS", "0")
    assert Settings().analysis_workers == 1  # clamped up to min


def test_removed_env_retention_and_recording_fields_are_gone(monkeypatch):
    """Env-driven retention/recording settings do not exist (runtime rules instead)."""
    monkeypatch.setenv("NV_EVENT_RETENTION_HOURS", "12")
    monkeypatch.setenv("NV_METRICS_RETENTION_HOURS", "12")
    monkeypatch.setenv("NV_RECORDING", "on")
    settings = Settings()
    for removed in (
        "event_retention_hours",
        "metrics_retention_hours",
        "recording_enabled",
        "recording_segment_seconds",
        "recording_retention_hours",
        "recording_max_width",
        "recording_fps",
        "recording_max_gb",
    ):
        assert not hasattr(settings, removed), removed


def test_invalid_values_fall_back_with_warning(monkeypatch, caplog):
    monkeypatch.setenv("NV_ANALYSIS_WORKERS", "many")
    monkeypatch.setenv("NV_REID_ENABLED", "sometimes")
    monkeypatch.setenv("NV_REID_EMBEDDER", "resnet")
    monkeypatch.setenv("NV_RTSP_TRANSPORT", "quic")
    monkeypatch.setenv("NV_METRICS_MAX_RATE", "lots")
    with caplog.at_level(logging.WARNING, logger="nanovision.config"):
        settings = Settings()
    assert settings.analysis_workers == 1
    assert settings.reid_enabled == "auto"
    assert settings.reid_embedder == "auto"
    assert settings.rtsp_transport == "tcp"
    assert settings.metrics_max_rate == 20
    warning_text = " ".join(r.getMessage() for r in caplog.records)
    assert "NV_ANALYSIS_WORKERS" in warning_text
    assert "NV_REID_EMBEDDER" in warning_text


def test_choice_vars_accept_exact_values(monkeypatch):
    monkeypatch.setenv("NV_REID_ENABLED", "0")
    monkeypatch.setenv("NV_REID_EMBEDDER", "colorhist")
    monkeypatch.setenv("NV_RTSP_TRANSPORT", "UDP")  # normalized to lowercase
    settings = Settings()
    assert settings.reid_enabled == "0"
    assert settings.reid_embedder == "colorhist"
    assert settings.rtsp_transport == "udp"


def test_float_and_int_existing_vars_still_validate(monkeypatch):
    monkeypatch.setenv("NV_CONFIDENCE", "nope")
    monkeypatch.setenv("NV_PORT", "nope")
    settings = Settings()
    assert settings.confidence == 0.35
    assert settings.port == 8000
