"""Settings and runtime paths.

Every field is read from the environment **at construction time** (via
``default_factory``), so ``load_settings()`` sees env vars set by the process
right before it is called (``python -m nanovision`` sets ``NV_HOST``/``NV_PORT``
that way) and tests can monkeypatch env after import.

Environment variables (all optional, prefix ``NV_``):

==========================  ==============  ==========================================
Variable                    Default         Meaning
==========================  ==============  ==========================================
NV_DATA_DIR                 ./data          State directory (db, snapshots, logs)
NV_HOST                     127.0.0.1       HTTP bind address
NV_PORT                     8000            HTTP port
NV_DEVICE                   auto            Inference device: auto|cpu|cuda|mps|rocm
NV_MODEL                    yolo11n.pt      Ultralytics model weights (name or path)
NV_CONFIDENCE               0.35            Default detector confidence
NV_IMAGE_SIZE               640             Inference input size
NV_API_TOKEN                (none)          When set, require ``Authorization: Bearer``
NV_LOG_LEVEL                INFO            Log level
NV_MAX_CAMERAS              64              Camera limit
NV_ANALYSIS_MAX_FPS         15              Global cap on per-camera analysis FPS
NV_JPEG_QUALITY             70              MJPEG/snapshot JPEG quality
NV_CLIP_RING_SECONDS        12              Event clip pre-event ring length (s)
NV_CLIP_POST_SECONDS        5               Event clip post-event capture length (s)
NV_CLIP_WIDTH               640             Event clip pixel width
NV_ANALYSIS_WORKERS         1               Per-camera analysis worker threads (1..8)
NV_REID_ENABLED             auto            ReID on/off: auto|1|0 (auto = torch present)
NV_REID_MAX_TRACKS          50000           LRU cap of embedded tracks in the ReID store
NV_REID_EMBEDDER            auto            Embedder: auto|osnet|colorhist
NV_RTSP_TRANSPORT           tcp             OpenCV RTSP transport: tcp|udp
NV_PLUGIN_DIR               (none)          Extra capability-pack directory
NV_METRICS_MAX_RATE         20              Max metric writes/camera/second (drops beyond)
==========================  ==============  ==========================================
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean env var; invalid values fall back with a warning."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("", "0", "false", "no", "off"):
        return False
    log.warning("invalid %s=%r; using default %s", name, raw, default)
    return default


def _env_float(name: str, default: float) -> float:
    """Read a float env var; invalid values fall back with a warning."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning("invalid %s=%r; using default %s", name, raw, default)
        return default


def _env_int(
    name: str, default: int, minimum: int | None = None, maximum: int | None = None
) -> int:
    """Read an int env var with optional clamping; invalid values fall back."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        log.warning("invalid %s=%r; using default %s", name, raw, default)
        return default
    if minimum is not None and value < minimum:
        log.warning("%s=%s below minimum %s; clamping", name, value, minimum)
        return minimum
    if maximum is not None and value > maximum:
        log.warning("%s=%s above maximum %s; clamping", name, value, maximum)
        return maximum
    return value


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    """Read a whitelist-validated env var; unknown values fall back."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value not in choices:
        log.warning(
            "invalid %s=%r; using default %r (choices: %s)", name, raw, default, ", ".join(choices)
        )
        return default
    return value


def _env_str(name: str, default: str) -> str:
    """Read a string env var at construction time; empty falls back."""
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    """Immutable process settings. Built once at startup from env + defaults."""

    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("NV_DATA_DIR", "data")).expanduser().resolve()
    )
    host: str = field(default_factory=lambda: _env_str("NV_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("NV_PORT", 8000))
    device: str = field(default_factory=lambda: _env_str("NV_DEVICE", "auto"))
    model: str = field(default_factory=lambda: _env_str("NV_MODEL", "yolo11n.pt"))
    confidence: float = field(default_factory=lambda: _env_float("NV_CONFIDENCE", 0.35))
    image_size: int = field(default_factory=lambda: _env_int("NV_IMAGE_SIZE", 640))
    api_token: str | None = field(default_factory=lambda: os.environ.get("NV_API_TOKEN") or None)
    log_level: str = field(default_factory=lambda: _env_str("NV_LOG_LEVEL", "INFO"))
    max_cameras: int = field(default_factory=lambda: _env_int("NV_MAX_CAMERAS", 64))
    analysis_max_fps: float = field(default_factory=lambda: _env_float("NV_ANALYSIS_MAX_FPS", 15.0))
    jpeg_quality: int = field(default_factory=lambda: _env_int("NV_JPEG_QUALITY", 70))
    clip_ring_seconds: float = field(
        default_factory=lambda: _env_float("NV_CLIP_RING_SECONDS", 12.0)
    )
    clip_post_seconds: float = field(
        default_factory=lambda: _env_float("NV_CLIP_POST_SECONDS", 5.0)
    )
    clip_width: int = field(default_factory=lambda: _env_int("NV_CLIP_WIDTH", 640))
    # -- Analysis workers / ReID / RTSP transport / metrics ------------------
    analysis_workers: int = field(
        default_factory=lambda: _env_int("NV_ANALYSIS_WORKERS", 1, minimum=1, maximum=8)
    )
    reid_enabled: str = field(
        default_factory=lambda: _env_choice("NV_REID_ENABLED", "auto", ("auto", "1", "0"))
    )
    reid_max_tracks: int = field(
        default_factory=lambda: _env_int("NV_REID_MAX_TRACKS", 50000, minimum=1)
    )
    reid_embedder: str = field(
        default_factory=lambda: _env_choice(
            "NV_REID_EMBEDDER", "auto", ("auto", "osnet", "colorhist")
        )
    )
    rtsp_transport: str = field(
        default_factory=lambda: _env_choice("NV_RTSP_TRANSPORT", "tcp", ("tcp", "udp"))
    )
    plugin_dir: str | None = field(default_factory=lambda: os.environ.get("NV_PLUGIN_DIR") or None)
    metrics_max_rate: int = field(
        default_factory=lambda: _env_int("NV_METRICS_MAX_RATE", 20, minimum=1)
    )
    # Master switch for webhook SSRF-guard bypasses: a rule action's
    # allow_private flag only takes effect when the deployment enables it
    # here. Local-first default keeps it off.
    allow_private_webhooks: bool = field(default_factory=lambda: _env_bool("NV_ALLOW_PRIVATE_WEBHOOKS", False))

    # ---- Derived paths -----------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "nanovision.db"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def evidence_dir(self) -> Path:
        return self.data_dir / "snapshots" / "evidence"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    def ensure_dirs(self) -> None:
        for p in (
            self.data_dir,
            self.snapshots_dir,
            self.evidence_dir,
            self.logs_dir,
            self.models_dir,
            self.clips_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Build settings from the environment."""
    return Settings()
