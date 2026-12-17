"""Unit tests for the camera registry (CRUD, validation, persistence)."""

import json

import pytest

from nanovision.cameras.registry import CameraRegistry, RevisionConflict, public_camera_dict
from nanovision.clock import parse_iso
from nanovision.config import Settings
from nanovision.db import Database
from nanovision.models import Camera

PUBLIC_KEYS = {
    "id",
    "name",
    "source_kind",
    "enabled",
    "location",
    "tags",
    "analysis",
    "stream",
    "status",
    "has_onvif",
    "ptz",
    "onvif_endpoint",
    "source_url",
    "revision",
    "created_at",
    "updated_at",
}


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "nv.db")
    yield database
    database.close()


@pytest.fixture
def registry(db, settings) -> CameraRegistry:
    reg = CameraRegistry(db, settings, max_cameras=3)
    reg.load()
    return reg


def _synthetic(name: str = "Front Door", scene: str = "street") -> dict:
    return {"name": name, "source_kind": "synthetic", "source_url": scene, "location": "entrance"}


# ---------------------------------------------------------------------------
# CRUD round-trip
# ---------------------------------------------------------------------------


def test_create_and_get_round_trip(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    assert cam.id and cam.name == "Front Door"
    assert cam.source_kind == "synthetic" and cam.source_url == "street"
    assert cam.enabled is True and cam.revision == 1
    assert cam.analysis.target_fps == 8.0  # defaults applied
    assert registry.get(cam.id) is cam
    assert registry.exists(cam.id) is True
    assert registry.exists("missing") is False
    assert registry.count() == 1
    assert registry.list()[0].id == cam.id
    assert registry.get("missing") is None


def test_create_persists_and_reloads(db, settings) -> None:
    reg1 = CameraRegistry(db, settings)
    reg1.load()
    cam = reg1.create(
        {
            "name": "Gate RTSP",
            "source_kind": "rtsp",
            "source_url": "rtsp://cam.local/stream",
            "tags": ["gate", "outdoor"],
            "analysis": {"confidence": 0.62, "target_fps": 5.0},
            "stream": {"max_width": 960},
            "location": "north",
        }
    )
    reg1.set_status(cam.id, "online", "streaming")
    reg1.set_status_stats(cam.id, fps_capture=14.2, last_frame_at=123.5)

    reg2 = CameraRegistry(db, settings)
    reg2.load()
    loaded = reg2.get(cam.id)
    assert loaded is not None
    assert loaded.name == "Gate RTSP"
    assert loaded.tags == ["gate", "outdoor"]
    assert loaded.analysis.confidence == 0.62
    assert loaded.analysis.target_fps == 5.0
    assert loaded.stream.max_width == 960
    assert loaded.location == "north"
    assert loaded.status.state == "online"
    assert loaded.status.detail == "streaming"
    assert loaded.status.fps_capture == 14.2
    assert loaded.status.last_frame_at == 123.5


def test_delete(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic("To Delete"))
    registry.delete(cam.id)
    assert registry.count() == 0
    assert registry.get(cam.id) is None
    with pytest.raises(KeyError):
        registry.delete(cam.id)


# ---------------------------------------------------------------------------
# create() validation
# ---------------------------------------------------------------------------


def test_create_unknown_source_kind(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="unknown source_kind"):
        registry.create({"name": "X", "source_kind": "webcam"})


def test_create_empty_or_missing_name(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="name"):
        registry.create({"source_kind": "synthetic", "source_url": "street"})
    with pytest.raises(ValueError, match="name"):
        registry.create({"name": "   ", "source_kind": "synthetic"})


def test_create_duplicate_name(registry: CameraRegistry) -> None:
    registry.create(_synthetic("Lobby Cam"))
    with pytest.raises(ValueError, match="already exists"):
        registry.create(_synthetic("Lobby Cam"))
    # Case-insensitive duplicate detection.
    with pytest.raises(ValueError, match="already exists"):
        registry.create(_synthetic("lobby cam"))


def test_create_rtsp_requires_source_url(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="source_url is required"):
        registry.create({"name": "Cam", "source_kind": "rtsp"})
    with pytest.raises(ValueError, match="source_url is required"):
        registry.create({"name": "Cam", "source_kind": "file"})


def test_create_unknown_synthetic_scene(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="unknown synthetic scene"):
        registry.create({"name": "Cam", "source_kind": "synthetic", "source_url": "beach"})
    # Missing scene defaults to "street".
    cam = registry.create({"name": "Cam", "source_kind": "synthetic"})
    assert cam.source_url == "street"


def test_create_max_cameras(registry: CameraRegistry) -> None:
    for i in range(3):
        registry.create(_synthetic(f"Cam {i}"))
    with pytest.raises(ValueError, match="camera limit reached"):
        registry.create(_synthetic("Cam 3"))


def test_create_onvif_requires_endpoint(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="endpoint"):
        registry.create({"name": "Onvif", "source_kind": "onvif"})
    cam = registry.create(
        {
            "name": "Onvif",
            "source_kind": "onvif",
            "onvif": {
                "endpoint": "http://192.168.1.64/onvif/device_service",
                "username": "admin",
                "password": "s3cret",
                "stream_uri": "rtsp://192.168.1.64/stream1",
            },
        }
    )
    assert cam.onvif.stream_uri == "rtsp://192.168.1.64/stream1"


def test_create_invalid_analysis_stream(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="invalid analysis"):
        registry.create({"name": "Cam", "source_kind": "synthetic", "analysis": {"target_fps": "fast"}})
    with pytest.raises(ValueError, match="invalid analysis"):
        registry.create({"name": "Cam", "source_kind": "synthetic", "analysis": {"target_fps": 500.0}})
    with pytest.raises(ValueError, match="invalid stream"):
        registry.create({"name": "Cam", "source_kind": "synthetic", "stream": {"jpeg_quality": 999}})
    with pytest.raises(ValueError, match="invalid analysis"):
        registry.create({"name": "Cam", "source_kind": "synthetic", "analysis": [1, 2]})


def test_create_onvif_payload_rejected_for_rtsp(registry: CameraRegistry) -> None:
    with pytest.raises(ValueError, match="onvif config only applies"):
        registry.create(
            {
                "name": "Cam",
                "source_kind": "rtsp",
                "source_url": "rtsp://x",
                "onvif": {"endpoint": "http://x"},
            }
        )


# ---------------------------------------------------------------------------
# update()
# ---------------------------------------------------------------------------


def test_update_fields_and_revision(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    updated = registry.update(cam.id, {"name": "Renamed", "enabled": False, "tags": ["x"]})
    assert updated.name == "Renamed"
    assert updated.enabled is False
    assert updated.tags == ["x"]
    assert updated.revision == 2
    assert updated.updated_at >= cam.updated_at
    # status untouched by update()
    assert updated.status.state == "offline"


def test_update_analysis_partial_merge(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    updated = registry.update(cam.id, {"analysis": {"confidence": 0.8}})
    assert updated.analysis.confidence == 0.8
    assert updated.analysis.target_fps == 8.0  # untouched
    assert updated.stream.target_fps == 12.0  # untouched


def test_update_stream_partial_merge(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    updated = registry.update(cam.id, {"stream": {"jpeg_quality": 85}})
    assert updated.stream.jpeg_quality == 85
    assert updated.stream.max_width == 1280


def test_update_unknown_camera_raises(registry: CameraRegistry) -> None:
    with pytest.raises(KeyError):
        registry.update("nope", {"name": "X"})


def test_update_unknown_field_raises(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    with pytest.raises(ValueError, match="unknown field"):
        registry.update(cam.id, {"bogus": 1})


def test_update_invalid_analysis_raises(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    with pytest.raises(ValueError, match="invalid analysis"):
        registry.update(cam.id, {"analysis": {"confidence": 5.0}})


def test_update_duplicate_name_raises(registry: CameraRegistry) -> None:
    registry.create(_synthetic("Alpha"))
    beta = registry.create(_synthetic("Beta"))
    with pytest.raises(ValueError, match="already exists"):
        registry.update(beta.id, {"name": "alpha"})  # case-insensitive


def test_update_revision_conflict(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    registry.update(cam.id, {"location": "a"}, revision=cam.revision)
    with pytest.raises(RevisionConflict):
        registry.update(cam.id, {"location": "b"}, revision=cam.revision)  # now stale (2 != 1)
    # revision=None skips the check.
    updated = registry.update(cam.id, {"location": "c"}, revision=None)
    assert updated.location == "c"


def test_update_onvif_full_replace(registry: CameraRegistry) -> None:
    cam = registry.create(
        {
            "name": "Onvif",
            "source_kind": "onvif",
            "onvif": {"endpoint": "http://10.0.0.1/onvif/device_service"},
        }
    )
    updated = registry.update(
        cam.id,
        {"onvif": {"endpoint": "http://10.0.0.2/onvif/device_service", "ptz": True}},
        revision=cam.revision,
    )
    assert updated.onvif.endpoint == "http://10.0.0.2/onvif/device_service"
    assert updated.onvif.ptz is True


# ---------------------------------------------------------------------------
# status setters
# ---------------------------------------------------------------------------


def test_set_status_state_and_since(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status(cam.id, "online", "streaming")
    online = registry.get(cam.id)
    assert online.status.state == "online"
    assert online.status.detail == "streaming"
    assert online.status.since > 0

    since = online.status.since
    registry.set_status(cam.id, "online", "still streaming")  # same state: since preserved
    again = registry.get(cam.id)
    assert again.status.since == since
    assert again.status.detail == "still streaming"

    registry.set_status(cam.id, "offline", "lost")
    off = registry.get(cam.id)
    assert off.status.state == "offline"
    assert off.status.since >= since

    with pytest.raises(ValueError, match="unknown camera state"):
        registry.set_status(cam.id, "banana")
    with pytest.raises(KeyError):
        registry.set_status("missing", "online")


def test_set_status_stats(registry: CameraRegistry) -> None:
    cam = registry.create(_synthetic())
    registry.set_status_stats(cam.id, fps_capture=24.5, fps_inference=7.9, last_frame_at=999.0)
    got = registry.get(cam.id)
    assert got.status.fps_capture == 24.5
    assert got.status.fps_inference == 7.9
    assert got.status.last_frame_at == 999.0
    # Only the provided fields change.
    registry.set_status_stats(cam.id, fps_capture=10.0)
    got2 = registry.get(cam.id)
    assert got2.status.fps_capture == 10.0
    assert got2.status.fps_inference == 7.9
    assert got2.status.last_frame_at == 999.0
    with pytest.raises(KeyError):
        registry.set_status_stats("missing", fps_capture=1.0)


# ---------------------------------------------------------------------------
# public_camera_dict
# ---------------------------------------------------------------------------


def test_public_camera_dict_shape(registry: CameraRegistry) -> None:
    cam = registry.create(
        {
            "name": "Door",
            "source_kind": "synthetic",
            "source_url": "lobby",
            "tags": ["demo"],
            "location": "lobby",
        }
    )
    registry.set_status(cam.id, "online", "")
    registry.set_status_stats(cam.id, fps_capture=29.9, last_frame_at=1700000000.0)
    data = public_camera_dict(registry.get(cam.id))

    assert set(data) == PUBLIC_KEYS
    assert data["id"] == cam.id
    assert data["name"] == "Door"
    assert data["source_kind"] == "synthetic"
    assert data["source_url"] == "lobby"
    assert data["enabled"] is True
    assert data["tags"] == ["demo"]
    assert data["status"]["state"] == "online"
    assert data["status"]["fps_capture"] == 29.9
    assert data["status"]["last_frame_at"] is not None
    assert data["has_onvif"] is False
    assert data["ptz"] is False
    assert data["onvif_endpoint"] is None
    assert data["revision"] == 1
    # RFC 3339 timestamps parse cleanly.
    assert parse_iso(data["created_at"]) is not None
    assert parse_iso(data["updated_at"]) is not None


def test_public_camera_dict_hides_onvif_credentials(registry: CameraRegistry) -> None:
    cam = registry.create(
        {
            "name": "Onvif Cam",
            "source_kind": "onvif",
            "onvif": {
                "endpoint": "http://192.168.1.64:80/onvif/device_service",
                "username": "admin",
                "password": "super-secret",
                "stream_uri": "rtsp://admin:super-secret@192.168.1.64/stream1",
                "ptz": True,
            },
        }
    )
    data = public_camera_dict(registry.get(cam.id))

    blob = json.dumps(data)
    assert "super-secret" not in blob
    assert "admin" not in blob
    assert "rtsp://" not in blob
    assert "source_url" not in data  # onvif cameras do not expose source_url
    assert data["has_onvif"] is True
    assert data["ptz"] is True
    assert data["onvif_endpoint"] == "192.168.1.64"  # host only


def test_models_camera_validation() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Camera(name="", source_kind="synthetic", source_url="street")
