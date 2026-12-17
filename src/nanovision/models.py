"""Domain models shared by every module.

Conventions
-----------
- Coordinates: all zone geometry and detection boxes use *normalized* frame
  coordinates in ``[0, 1]`` with the origin at the top-left of the frame.
  Detection boxes are ``bbox = (x1, y1, x2, y2)`` normalized tuples.
- Timestamps: UTC unix seconds (float) inside the engine; RFC 3339 strings on
  the API boundary.
- All models are pydantic v2 models, so they round-trip JSON cleanly for the
  REST API and SQLite JSON columns.
"""

from __future__ import annotations

from datetime import UTC
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .clock import iso, now_unix
from .ids import new_id

# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------

# Camera.source_kind is a broad str constrained at registry-validation time:
# the product ships the built-in kinds in SOURCE_KINDS_BUILTIN; test suites
# and plugins may add more through ``nanovision.cameras.source.register_source_kind``
# (same pattern as Rule.type below — new kinds need no model change).
CameraSourceKind = str
SOURCE_KINDS_BUILTIN = ("rtsp", "onvif")
CameraStatusKind = Literal["online", "offline", "connecting", "disabled", "error"]
Direction = Literal["both", "a_to_b", "b_to_a"]
ZoneKind = Literal["polygon", "rectangle", "line", "point"]
SeverityKind = Literal["info", "low", "medium", "high", "critical"]
EventStateKind = Literal["open", "acked", "closed", "resolved"]
ResolveModeKind = Literal["auto", "manual"]
# Rule.type is a broad str constrained by the family REGISTRY at
# store-validation time (nanovision.rules.registry.types()), so new families
# need no model change. ``RuleType`` stays importable as an alias; the classic
# literal values are documented below.
RuleType = str
RULE_TYPE_LEGACY = (
    "intrusion",
    "line_crossing",
    "loitering",
    "dwell",
    "region_entrance",
    "region_exit",
    "crowd_density",
    "absence",
    "camera_offline",
)
ActionType = Literal["banner", "snapshot", "webhook", "log"]
CooldownScope = Literal["rule", "subject"]
AnalysisMode = Literal["off", "always_on"]

SEVERITY_ORDER: dict[str, int] = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


class Point(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class Zone(BaseModel):
    """Zone geometry in normalized coordinates.

    ``points`` meaning by kind:

    - ``polygon``: 3..64 points, simple polygon, last point is NOT repeated.
    - ``rectangle``: exactly 2 points (any two opposite corners).
    - ``line``: exactly 2 points (A then B; direction applies to A->B).
    - ``point``: exactly 1 point plus ``radius``.
    """

    id: str = Field(default_factory=new_id)
    name: str = Field(min_length=1, max_length=80)
    kind: ZoneKind
    points: list[Point] = Field(default_factory=list)
    radius: float = Field(default=0.05, ge=0.001, le=0.5)  # point kind only
    width: float = Field(default=0.01, ge=0.001, le=0.1)  # line tolerance band
    direction: Direction = "both"  # line zones only


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------


class OnvifConfig(BaseModel):
    endpoint: str  # device service URL, e.g. http://host/onvif/device_service
    username: str = ""
    password: str = ""
    profile_token: str | None = None
    stream_uri: str | None = None  # resolved RTSP URI (may embed credentials)
    snapshot_uri: str | None = None
    ptz: bool = False
    device_info: dict[str, Any] = Field(default_factory=dict)


class AnalysisConfig(BaseModel):
    """Per-camera AI settings."""

    mode: AnalysisMode = "always_on"
    target_fps: float = Field(default=8.0, ge=0.1, le=60.0)
    decode_width: int = Field(default=960, ge=160, le=3840)
    model: str | None = None  # None => server default model
    confidence: float = Field(default=0.5, ge=0.05, le=0.99)
    classes: list[str] = Field(default_factory=list)  # empty => all classes
    enabled_preview: bool = True  # draw boxes/zones/tracks into the MJPEG stream
    # Multi-stage detectors: loose dict tuples here; strict
    # validation happens at pipeline level (nanovision.inference.stages).
    stages: tuple[dict, ...] = ()


class StreamConfig(BaseModel):
    """MJPEG presentation settings."""

    max_width: int = Field(default=1280, ge=160, le=3840)
    jpeg_quality: int = Field(default=70, ge=20, le=95)
    target_fps: float = Field(default=12.0, ge=1.0, le=30.0)


class CameraStatus(BaseModel):
    state: CameraStatusKind = "offline"
    detail: str = ""
    since: float = 0.0
    fps_capture: float = 0.0
    fps_inference: float = 0.0
    last_frame_at: float = 0.0


class Camera(BaseModel):
    id: str = Field(default_factory=new_id)
    name: str = Field(min_length=1, max_length=120)
    source_kind: CameraSourceKind
    source_url: str  # rtsp://... | the probe-resolved ONVIF stream URI
    enabled: bool = True
    location: str = ""
    tags: list[str] = Field(default_factory=list)
    onvif: OnvifConfig | None = None
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    status: CameraStatus = Field(default_factory=CameraStatus)
    revision: int = 1
    created_at: float = Field(default_factory=now_unix)
    updated_at: float = Field(default_factory=now_unix)

    def display_status(self) -> str:
        return self.status.state if self.enabled else "disabled"


# --------------------------------------------------------------------------
# Detections / tracks
# --------------------------------------------------------------------------


class Detection(BaseModel):
    """Raw detector output. ``bbox`` is normalized ``xyxy``."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in [0,1]


class Track(BaseModel):
    """Tracked object; ``track_id`` is stable while the object persists."""

    track_id: int
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    age: float = 0.0  # seconds since first seen
    velocity: tuple[float, float] = (0.0, 0.0)  # normalized units / second
    labels: dict[str, list[str]] = Field(
        default_factory=dict
    )  # stage name -> stage labels


class DetectionFrame(BaseModel):
    """One analysis tick for one camera."""

    camera_id: str
    seq: int
    ts: float  # unix seconds of the source frame
    width: int  # source pixel width of the analyzed frame
    height: int
    fps: float = 0.0  # measured inference fps
    detections: list[Detection] = Field(default_factory=list)
    tracks: list[Track] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


class TimeWindow(BaseModel):
    start: str  # "HH:MM"
    end: str  # "HH:MM"; end <= start means the window crosses midnight


class ScheduleException(BaseModel):
    date: str  # "YYYY-MM-DD"
    windows: list[TimeWindow] = Field(default_factory=list)  # empty => inactive


class Schedule(BaseModel):
    timezone: str = "local"  # IANA name or "local"
    days: list[int] = Field(default_factory=list)  # ISO weekdays 1..7; empty => all
    windows: list[TimeWindow] = Field(default_factory=list)  # empty => always active
    exceptions: list[ScheduleException] = Field(default_factory=list)


class RuleAction(BaseModel):
    type: ActionType
    config: dict[str, Any] = Field(default_factory=dict)


class Escalation(BaseModel):
    """One rung of a rule's sustained-condition escalation ladder.

    While a stateful event is open and the condition still holds, the first
    entry with ``now - started_at >= after_seconds`` whose ``severity``
    outranks the event's current severity (per ``SEVERITY_ORDER``) upgrades it.
    Shape is validated strictly: unknown keys are rejected.
    """

    model_config = ConfigDict(extra="forbid")

    after_seconds: int = Field(ge=1, le=86400, description="Seconds after event start")
    severity: SeverityKind


class Rule(BaseModel):
    id: str = Field(default_factory=new_id)
    name: str = Field(min_length=1, max_length=120)
    type: RuleType
    camera_id: str
    enabled: bool = True
    armed: bool = True
    severity: SeverityKind = "medium"
    objects: list[str] = Field(default_factory=list)  # class names; empty => any
    objects_match: Literal["any", "all"] = "any"
    confidence: float = Field(default=0.5, ge=0.05, le=0.99)
    min_duration_seconds: float = Field(default=0.0, ge=0.0, le=86400.0)
    cooldown_seconds: float = Field(default=30.0, ge=0.0, le=86400.0)
    cooldown_scope: CooldownScope = "rule"
    merge_window_seconds: float = Field(default=0.0, ge=0.0, le=3600.0)
    zones: list[Zone] = Field(default_factory=list)
    schedule: Schedule | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    actions: list[RuleAction] = Field(default_factory=lambda: [RuleAction(type="banner")])
    resolve_mode: ResolveModeKind = "manual"
    escalation: list[Escalation] = Field(default_factory=list, max_length=4)
    pack_id: str | None = None  # capability pack provenance
    template_id: str | None = None  # rule template provenance
    notes: str = Field(default="", max_length=2000)
    revision: int = 1
    created_at: float = Field(default_factory=now_unix)
    updated_at: float = Field(default_factory=now_unix)


# --------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------


class Event(BaseModel):
    id: str = Field(default_factory=new_id)
    kind: Literal["rule", "health"] = "rule"
    type: str  # rule family, e.g. "intrusion", or "camera_offline"
    severity: SeverityKind = "medium"
    # Lifecycle: open -> acked -> closed (manual) and open -> resolved (auto,
    # engine-driven). Terminal states: closed, resolved.
    state: EventStateKind = "open"
    title: str
    description: str = ""
    camera_id: str = ""
    camera_name: str = ""
    rule_id: str = ""
    rule_name: str = ""
    zone_names: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    track_ids: list[int] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    snapshot_path: str | None = None  # evidence JPEG path relative to data dir
    dry_run: bool = False
    started_at: float = Field(default_factory=now_unix)
    ended_at: float | None = None
    ack_at: float | None = None
    closed_at: float | None = None

    def to_api(self) -> dict[str, Any]:
        """API JSON shape: timestamps as RFC 3339 strings."""
        data = self.model_dump()
        for key in ("started_at", "ended_at", "ack_at", "closed_at"):
            if key in data and isinstance(data[key], float):
                data[key] = iso(datetime_from_unix(data[key])) if data[key] > 0 else None
        return data


def datetime_from_unix(unix: float):
    from datetime import datetime

    return datetime.fromtimestamp(unix, tz=UTC)


# --------------------------------------------------------------------------
# Shared API envelope
# --------------------------------------------------------------------------


class ApiError(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


def bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_bottom_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Default zone reference point for area rules (feet position)."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)
