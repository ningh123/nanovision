"""Async ONVIF Profile G client for NVR recording search and replay.

Wraps ``onvif-zeep-async`` (via the same lazy-import helpers as
:mod:`nanovision.cameras.onvif_client`) to provide:

- NVR connection config resolution with inheritance from ``camera.onvif``
  when the NVR endpoint is blank,
- capability/service discovery (GetServices + GetCapabilities extension
  fallback) and Profile G search/replay detection,
- recording search (``FindRecordings`` -> ``GetRecordingSearchResults``
  polling -> ``GetRecordingInformation``) mapped to time ranges,
- replay URI resolution (``GetReplayUri``) combined with the vendor adapter
  layer (:mod:`nanovision.cameras.nvr_adapters`).

All heavy third-party imports (``onvif``/``zeep``/``aiohttp``) stay lazy, so
importing this module never pulls the SOAP stack at package import time.
Passwords are never included in errors or API-visible values; ``probe_nvr``
never raises (device failures become ``NvrProbeResult(ok=False, error=...)``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import re
import time
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from nanovision.cameras import nvr_adapters
from nanovision.cameras.onvif_client import (
    apply_credentials_to_uri,
    build_camera,
    parse_device_service_url,
)

log = logging.getLogger(__name__)

#: ONVIF service namespaces used for Profile G discovery.
SEARCH_SERVICE_NS = "http://www.onvif.org/ver10/search/wsdl"
REPLAY_SERVICE_NS = "http://www.onvif.org/ver10/replay/wsdl"

DEFAULT_DEVICE_SERVICE_PATH = "/onvif/device_service"
DEFAULT_TIMEOUT_S = 6.0
DEFAULT_PROBE_TIMEOUT_S = 8.0
MAX_SEARCH_POLLS = 10
MAX_RECORDING_RESULTS = 200  # hard cap for one search session

_USERINFO_RE = re.compile(r"((?:https?|rtsp)://)([^/\s@]+)@")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class NvrError(Exception):
    """Base class for NVR/Profile G errors (mapped to API envelopes)."""


class NvrValidationError(NvrError):
    """Invalid NVR configuration or request parameter (400 validation_failed)."""


class NvrNotConfiguredError(NvrError):
    """No usable NVR endpoint/credentials configured (400 nvr_not_configured)."""


class NvrUnsupportedError(NvrError):
    """Device does not expose the required Profile G service (501)."""


class NvrRecordingNotFoundError(NvrError):
    """No recording covers the requested time (404 not_found)."""


class NvrDeviceError(NvrError):
    """Device/transport failure while talking to the NVR (502 onvif_error)."""


class NvrDependencyError(NvrError):
    """Optional runtime dependency is missing (503 dependency_unavailable)."""


# ---------------------------------------------------------------------------
# Config + validation helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NvrClientConfig:
    """Effective connection config for one NVR endpoint (never API-visible)."""

    endpoint: str = ""
    username: str = ""
    password: str = field(default="", repr=False)
    vendor: str = "auto"
    channel: str = ""
    recording_token: str | None = None
    transport: str = "tcp"
    vendor_detected: str | None = None
    timeout: float = DEFAULT_TIMEOUT_S

    def effective_vendor(self, detected: str | None = None) -> str:
        """Resolve ``vendor`` (``auto`` -> detected or generic)."""
        configured = str(self.vendor or "auto").strip().lower()
        if configured and configured not in ("auto", "generic"):
            if configured in nvr_adapters.ADAPTERS:
                return configured
        if configured == "generic":
            return "generic"
        found = detected or self.vendor_detected
        if found and found in nvr_adapters.ADAPTERS:
            return found
        return nvr_adapters.DEFAULT_VENDOR


def validate_vendor(value: Any) -> str:
    """Validate a vendor selector; returns a canonical lowercase value."""
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError("vendor must be a string")
    vendor = value.strip().lower() or "auto"
    if vendor not in nvr_adapters.VENDOR_CHOICES:
        raise ValueError(
            f"invalid vendor {value!r} (expected one of {', '.join(nvr_adapters.VENDOR_CHOICES)})"
        )
    return vendor


def validate_transport(value: Any) -> str:
    """Validate the replay RTSP transport (``tcp`` or ``udp``)."""
    if value is None:
        return "tcp"
    if not isinstance(value, str):
        raise ValueError("transport must be a string")
    transport = value.strip().lower() or "tcp"
    if transport not in ("tcp", "udp"):
        raise ValueError(f"invalid transport {value!r} (expected 'tcp' or 'udp')")
    return transport


def validate_nvr_endpoint(value: Any, *, allow_empty: bool = True) -> str:
    """Validate an ONVIF device-service endpoint URL; returns stripped URL."""
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError("endpoint must be a string")
    endpoint = value.strip()
    if not endpoint:
        if allow_empty:
            return ""
        raise ValueError("endpoint is required")
    try:
        parsed = urllib.parse.urlsplit(endpoint)
    except ValueError as exc:
        raise ValueError(f"invalid endpoint {value!r}: {exc}") from exc
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("endpoint must not contain credentials; use username/password fields")
    try:
        parse_device_service_url(endpoint)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    return endpoint


def _coerce_vendor(value: Any) -> str:
    """Lenient vendor coercion for stored/legacy config (falls back to auto)."""
    try:
        return validate_vendor(value)
    except ValueError:
        return "auto"


def _coerce_transport(value: Any) -> str:
    try:
        return validate_transport(value)
    except ValueError:
        return "tcp"


def _normalize_token(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    token = value.strip()
    return token or None


def resolve_client_config(
    camera: Any,
    stored: Mapping[str, Any] | None = None,
    *,
    timeout: float | None = None,
) -> NvrClientConfig:
    """Build the effective :class:`NvrClientConfig` for a camera.

    Inheritance rules:

    - Explicit ``stored['endpoint']`` wins; blank endpoint inherits
      ``camera.onvif.endpoint`` (and, when the stored username is blank or
      equal to the camera's, the camera's username/password as well).
    - Explicit endpoint never inherits camera credentials.
    - ``vendor_detected`` comes from the cached ``last_probe`` when present.
    """
    stored = stored if isinstance(stored, Mapping) else {}
    endpoint = str(stored.get("endpoint") or "").strip()
    username = str(stored.get("username") or "")
    password = str(stored.get("password") or "")
    onvif = getattr(camera, "onvif", None) if camera is not None else None
    if not endpoint and onvif is not None:
        onvif_endpoint = str(getattr(onvif, "endpoint", "") or "").strip()
        if onvif_endpoint:
            endpoint = onvif_endpoint
            onvif_user = str(getattr(onvif, "username", "") or "")
            onvif_password = str(getattr(onvif, "password", "") or "")
            if not username:
                username = onvif_user
                if not password:
                    password = onvif_password
            elif not password and username == onvif_user:
                password = onvif_password
    last_probe = stored.get("last_probe")
    detected = None
    if isinstance(last_probe, Mapping):
        raw_detected = last_probe.get("vendor_detected")
        if raw_detected:
            detected = str(raw_detected)
    effective_timeout = (
        float(timeout)
        if timeout is not None
        else default_timeout()
    )
    return NvrClientConfig(
        endpoint=endpoint,
        username=username,
        password=password,
        vendor=_coerce_vendor(stored.get("vendor")),
        channel=str(stored.get("channel") or "").strip(),
        recording_token=_normalize_token(stored.get("recording_token")),
        transport=_coerce_transport(stored.get("transport")),
        vendor_detected=detected,
        timeout=effective_timeout,
    )


def default_timeout() -> float:
    return DEFAULT_TIMEOUT_S


def onvif_available() -> bool:
    """True when the optional ONVIF SOAP stack is importable (cheap check)."""
    try:
        return (
            importlib.util.find_spec("onvif") is not None
            and importlib.util.find_spec("zeep") is not None
        )
    except (ImportError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


def _iso_from_ts(ts: float | None) -> str | None:
    if ts is None:
        return None
    try:
        dt = datetime.fromtimestamp(float(ts), tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


@dataclass
class NvrRecording:
    """One ONVIF Profile G recording mapped to a time range."""

    recording_token: str
    source_id: str = ""
    name: str = ""
    start_ts: float | None = None
    end_ts: float | None = None
    status: str = ""
    content: str = ""

    @property
    def duration_seconds(self) -> float:
        if self.start_ts is None or self.end_ts is None:
            return 0.0
        return max(0.0, float(self.end_ts) - float(self.start_ts))

    def covers(self, ts: float, epsilon: float = 1.0) -> bool:
        """True when ``ts`` lies inside [start, end] (open ends allowed)."""
        start = self.start_ts if self.start_ts is not None else float("-inf")
        end = self.end_ts if self.end_ts is not None else float("inf")
        return start - epsilon <= ts <= end + epsilon

    def to_dict(self) -> dict[str, Any]:
        """API item shape: RFC 3339 timestamps + duration seconds."""
        return {
            "recording_token": self.recording_token,
            "source_id": self.source_id,
            "name": self.name,
            "start_ts": _iso_from_ts(self.start_ts),
            "end_ts": _iso_from_ts(self.end_ts),
            "duration_seconds": round(self.duration_seconds, 3),
        }


class NvrProbeResult(BaseModel):
    """Outcome of :func:`probe_nvr` / ``POST /cameras/{id}/nvr/probe``."""

    ok: bool = False
    error: str = ""
    endpoint_used: str = ""
    device_info: dict[str, Any] = Field(default_factory=dict)
    vendor: str = "generic"
    vendor_detected: str | None = None
    capabilities: dict[str, bool] = Field(
        default_factory=lambda: {"search": False, "replay": False}
    )
    supported: bool = False
    recording_token: str | None = None
    recordings_info: dict[str, Any] = Field(default_factory=dict)


def empty_recordings_info() -> dict[str, Any]:
    """Default (no recordings / unsupported) ``recordings_info`` payload."""
    return {
        "available": False,
        "count": 0,
        "recording_token": None,
        "source_id": "",
        "name": "",
        "earliest": None,
        "latest": None,
        "status": "",
    }


# ---------------------------------------------------------------------------
# Mapping / parsing helpers (tolerant of zeep objects and plain fakes)
# ---------------------------------------------------------------------------


def _concise_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    if len(text) > 240:
        text = text[:237] + "..."
    return text


def redact_uri(uri: str) -> str:
    """Strip userinfo from a URL for logs/errors/API payloads."""
    if not uri or not isinstance(uri, str):
        return ""
    try:
        parsed = urllib.parse.urlsplit(uri)
    except ValueError:
        return _USERINFO_RE.sub(r"\1***@", uri)
    if parsed.username is None and parsed.password is None:
        return uri
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = f"{host}:{port}" if port else host
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _scrub(text: str, password: str = "") -> str:
    """Remove passwords/URL userinfo from an error string."""
    if not text:
        return ""
    result = _USERINFO_RE.sub(r"\1***@", str(text))
    if password:
        result = result.replace(password, "***")
        quoted = urllib.parse.quote(password, safe="")
        if quoted and quoted != password:
            result = result.replace(quoted, "***")
    return result


def scrub_text(text: str, password: str = "") -> str:
    """Public helper: strip embedded credentials/password from log/error text."""
    return _scrub(text, password)


def concise_error(exc: BaseException) -> str:
    """Public helper: short one-line error string."""
    return _concise_error(exc)


def _get(data: Any, *names: str, default: Any = None) -> Any:
    """Look up the first present key (case-insensitive) or attribute."""
    if data is None:
        return default
    for name in names:
        if isinstance(data, Mapping):
            if name in data and data[name] is not None:
                return data[name]
            lowered = name.lower()
            for key, value in data.items():
                if str(key).lower() == lowered and value is not None:
                    return value
        else:
            value = getattr(data, name, None)
            if value is not None:
                return value
    return default


def _to_plain(obj: Any) -> dict[str, Any]:
    """Convert a zeep response object to a plain dict ({} on failure)."""
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, (str, bytes, int, float, bool, list, tuple)):
        return {}
    try:
        from zeep.helpers import serialize_object  # lazy heavy import

        data = serialize_object(obj)
    except Exception as exc:
        log.debug("zeep serialization failed: %s", exc)
        return {}
    if isinstance(data, Mapping):
        return dict(data)
    return {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _to_unix(value: Any) -> float | None:
    """Parse xs:dateTime/datetime/unix seconds into unix seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        try:
            return dt.timestamp()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, (int, float)):
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):  # NaN/inf
            return None
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    try:
        return dt.timestamp()
    except (OverflowError, OSError, ValueError):
        return None


def _extract_uri(response: Any) -> str:
    """Extract the URI from a GetReplayUri/MediaUri response."""
    if response is None:
        return ""
    if isinstance(response, bytes):
        return response.decode("utf-8", "ignore").strip()
    if isinstance(response, str):
        return response.strip()
    data = _to_plain(response)
    uri = _get(data, "Uri", "uri")
    if uri is None:
        uri = getattr(response, "Uri", None)
    return str(uri).strip() if uri else ""


def _extract_search_token(response: Any) -> str:
    """Extract ``SearchToken`` from a FindRecordings response (str or object)."""
    if response is None:
        return ""
    if isinstance(response, bytes):
        return response.decode("utf-8", "ignore").strip()
    if isinstance(response, (str, int, float)):
        return str(response).strip()
    data = _to_plain(response)
    for key in ("SearchToken", "search_token", "JobToken", "job_token", "token"):
        value = _get(data, key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    for attr in ("SearchToken", "JobToken", "token"):
        value = getattr(response, attr, None)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _recording_from_info(raw: Any) -> NvrRecording | None:
    """Map a ``tt:RecordingInformation`` payload to :class:`NvrRecording`."""
    data = raw if isinstance(raw, Mapping) else _to_plain(raw)
    if not data:
        return None
    inner = _get(data, "RecordingInformation", "recording_information")
    if isinstance(inner, Mapping):
        return _recording_from_info(inner)
    if isinstance(inner, (list, tuple)) and inner:
        return _recording_from_info(inner[0])
    token = _get(data, "RecordingToken", "recording_token", "token", "Token")
    if token is None:
        return None
    token = str(token).strip()
    if not token:
        return None
    source = _get(data, "Source", "source")
    source_data = source if isinstance(source, Mapping) else _to_plain(source)
    source_id = str(_get(source_data, "SourceId", "source_id") or "")
    name = str(_get(source_data, "Name", "name") or "")
    content = str(_get(data, "Content", "content") or "")
    if not name:
        name = content or token
    start = _to_unix(
        _get(data, "EarliestRecording", "earliest_recording", "Earliest", "start_ts", "start")
    )
    end = _to_unix(
        _get(data, "LatestRecording", "latest_recording", "Latest", "end_ts", "end")
    )
    tracks = _as_list(_get(data, "Track", "tracks"))
    for track in tracks:
        track_data = track if isinstance(track, Mapping) else _to_plain(track)
        data_from = _to_unix(_get(track_data, "DataFrom", "data_from", "From", "from"))
        data_to = _to_unix(_get(track_data, "DataTo", "data_to", "To", "to"))
        if data_from is not None and (start is None or data_from < start):
            start = data_from
        if data_to is not None and (end is None or data_to > end):
            end = data_to
    status = str(_get(data, "RecordingStatus", "recording_status", "status") or "")
    return NvrRecording(
        recording_token=token,
        source_id=source_id,
        name=name,
        start_ts=start,
        end_ts=end,
        status=status,
        content=content,
    )


def _default_device_endpoint(endpoint: str) -> str:
    """Rebuild a default-path endpoint for a custom-path URL ('' when default)."""
    try:
        host, port, path = parse_device_service_url(endpoint)
    except ValueError:
        return ""
    if path == DEFAULT_DEVICE_SERVICE_PATH:
        return ""
    try:
        scheme = urllib.parse.urlsplit(endpoint.strip()).scheme or "http"
    except ValueError:
        scheme = "http"
    host_part = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host_part}:{port}{DEFAULT_DEVICE_SERVICE_PATH}"


async def _close_camera(camera: Any) -> None:
    """Close an ONVIFCamera transport without raising."""
    if camera is None:
        return
    try:
        close = getattr(camera, "close", None)
        if close is not None:
            result = close()
            if hasattr(result, "__await__"):
                await result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.debug("closing ONVIF NVR camera client failed: %s", exc)


def _looks_unsupported(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "doesn't support service",
            "doesn`t support service",
            "does not support service",
            "unsupported service",
            "unknown service",
        )
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class NvrClient:
    """Reusable async ONVIF Profile G client for one NVR endpoint."""

    def __init__(self, config: NvrClientConfig) -> None:
        self.config = config
        self._timeout = max(float(config.timeout or DEFAULT_TIMEOUT_S), 0.1)
        self._camera: Any = None
        self._devicemgmt: Any = None
        self._search: Any = None
        self._replay: Any = None
        self._working_endpoint = ""
        self._capabilities_augmented = False
        self._detected_vendor: str | None = config.vendor_detected

    # -- properties ----------------------------------------------------------

    @property
    def working_endpoint(self) -> str:
        return self._working_endpoint or self.config.endpoint

    @property
    def detected_vendor(self) -> str | None:
        return self._detected_vendor

    # -- connection ----------------------------------------------------------

    async def _ensure_camera(self) -> Any:
        if self._camera is not None:
            return self._camera
        endpoint = (self.config.endpoint or "").strip()
        if not endpoint:
            raise NvrNotConfiguredError("NVR ONVIF endpoint is not configured")
        try:
            validate_nvr_endpoint(endpoint, allow_empty=False)
        except ValueError as exc:
            raise NvrValidationError(str(exc)) from exc
        candidates = [endpoint]
        fallback = _default_device_endpoint(endpoint)
        if fallback and fallback not in candidates:
            candidates.append(fallback)
        started = time.monotonic()
        last_exc: BaseException | None = None
        for candidate in candidates:
            remaining = self._timeout - (time.monotonic() - started)
            if remaining < 0.1:
                break
            try:
                camera = build_camera(candidate, self.config.username, self.config.password)
            except ImportError as exc:
                raise NvrDependencyError(
                    "ONVIF support is not installed (onvif-zeep-async missing)"
                ) from exc
            except ValueError as exc:
                raise NvrValidationError(_scrub(str(exc), self.config.password)) from exc
            except Exception as exc:
                last_exc = exc
                continue
            try:
                await asyncio.wait_for(camera.update_xaddrs(), remaining)
            except asyncio.CancelledError:
                await _close_camera(camera)
                raise
            except ImportError as exc:
                await _close_camera(camera)
                raise NvrDependencyError(
                    "ONVIF support is not installed (onvif-zeep-async missing)"
                ) from exc
            except Exception as exc:
                await _close_camera(camera)
                last_exc = exc
                continue
            self._camera = camera
            self._working_endpoint = candidate
            return camera
        if isinstance(last_exc, (asyncio.TimeoutError, TimeoutError)):
            raise NvrDeviceError(
                f"ONVIF NVR at {redact_uri(endpoint)} did not answer within {self._timeout:.1f}s"
            )
        detail = _scrub(_concise_error(last_exc), self.config.password) if last_exc else "unknown"
        raise NvrDeviceError(
            f"could not connect to ONVIF NVR at {redact_uri(endpoint)}: {detail}"
        )

    async def _augment_xaddrs_from_capabilities(self, camera: Any) -> None:
        """Fill missing search/replay xaddrs from GetCapabilities Extension."""
        if self._capabilities_augmented:
            return
        self._capabilities_augmented = True
        xaddrs = getattr(camera, "xaddrs", None)
        if not isinstance(xaddrs, dict):
            return
        missing = [ns for ns in (SEARCH_SERVICE_NS, REPLAY_SERVICE_NS) if ns not in xaddrs]
        if not missing:
            return
        get_caps = getattr(camera, "get_capabilities", None)
        if not callable(get_caps):
            return
        try:
            caps = await asyncio.wait_for(get_caps(), self._timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("get_capabilities failed on %s: %s", self.working_endpoint, exc)
            return
        data = _to_plain(caps)
        if not data:
            data = _to_plain(getattr(camera, "_capabilities", None))
        extension = _get(data, "Extension", "extension")
        if not isinstance(extension, Mapping):
            return
        for namespace, key in ((SEARCH_SERVICE_NS, "Search"), (REPLAY_SERVICE_NS, "Replay")):
            if namespace not in missing:
                continue
            section = _get(extension, key, key.lower())
            if not isinstance(section, Mapping):
                continue
            xaddr = _get(section, "XAddr", "xaddr")
            if xaddr:
                xaddrs[namespace] = str(xaddr).strip()

    async def _service(self, kind: str) -> Any:
        """Return (creating lazily) the search or replay service client."""
        if kind == "search":
            if self._search is not None:
                return self._search
            attr = "_search"
        elif kind == "replay":
            if self._replay is not None:
                return self._replay
            attr = "_replay"
        else:  # pragma: no cover - internal misuse
            raise ValueError(f"unknown ONVIF service kind {kind!r}")
        camera = await self._ensure_camera()
        await self._augment_xaddrs_from_capabilities(camera)
        factory_name = "create_search_service" if kind == "search" else "create_replay_service"
        factory = getattr(camera, factory_name, None)
        if not callable(factory):
            raise NvrUnsupportedError(f"device does not expose ONVIF {kind} service")
        try:
            service = await asyncio.wait_for(factory(), self._timeout)
        except asyncio.CancelledError:
            raise
        except ImportError as exc:
            raise NvrDependencyError(
                "ONVIF support is not installed (onvif-zeep-async missing)"
            ) from exc
        except NvrError:
            raise
        except Exception as exc:
            if _looks_unsupported(exc):
                raise NvrUnsupportedError(
                    f"device does not expose ONVIF {kind} service"
                ) from exc
            raise NvrDeviceError(
                f"ONVIF {kind} service unavailable: {_scrub(_concise_error(exc), self.config.password)}"
            ) from exc
        setattr(self, attr, service)
        return service

    async def _try_service(self, kind: str) -> Any | None:
        try:
            return await self._service(kind)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("ONVIF %s service not available: %s", kind, exc)
            return None

    # -- device info ---------------------------------------------------------

    async def _get_device_info(self) -> dict[str, Any]:
        camera = await self._ensure_camera()
        try:
            if self._devicemgmt is None:
                creator = getattr(camera, "create_devicemgmt_service", None)
                if not callable(creator):
                    return {}
                self._devicemgmt = await asyncio.wait_for(creator(), self._timeout)
            raw = await asyncio.wait_for(self._devicemgmt.GetDeviceInformation(), self._timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("GetDeviceInformation failed: %s", exc)
            return {}
        data = _to_plain(raw)
        return {
            "manufacturer": str(_get(data, "Manufacturer", "manufacturer") or ""),
            "model": str(_get(data, "Model", "model") or ""),
            "firmware_version": str(
                _get(data, "FirmwareVersion", "firmware_version") or ""
            ),
            "serial_number": str(_get(data, "SerialNumber", "serial_number") or ""),
            "hardware_id": str(_get(data, "HardwareId", "hardware_id") or ""),
        }

    # -- search --------------------------------------------------------------

    async def _get_recording_search_results(
        self, service: Any, search_token: str, max_results: int, timeout: float
    ) -> tuple[str, list[NvrRecording]]:
        params: dict[str, Any] = {
            "SearchToken": search_token,
            "MaxResults": int(max_results),
            "WaitTime": "PT1S",
        }
        raw = await asyncio.wait_for(
            service.GetRecordingSearchResults(params), timeout
        )
        data = _to_plain(raw)
        if not data:
            # A few fakes/older stack versions return plain mappings directly.
            if isinstance(raw, Mapping):
                data = dict(raw)
        result_list = _get(data, "ResultList", "result_list")
        if isinstance(result_list, Mapping):
            data = dict(result_list)
        state = str(_get(data, "SearchState", "search_state") or "")
        infos_raw = _get(data, "RecordingInformation", "recording_information")
        records: list[NvrRecording] = []
        for item in _as_list(infos_raw):
            recording = _recording_from_info(item)
            if recording is not None:
                records.append(recording)
        return state, records

    async def _run_recording_search(
        self, service: Any, *, max_results: int, timeout: float
    ) -> list[NvrRecording]:
        max_results = max(1, min(int(max_results), MAX_RECORDING_RESULTS))
        try:
            find_raw = await asyncio.wait_for(
                service.FindRecordings(
                    {
                        "Scope": {},
                        "KeepAliveTime": "PT10S",
                        "MaxMatches": max_results,
                    }
                ),
                timeout,
            )
        except asyncio.CancelledError:
            raise
        except NvrError:
            raise
        except ImportError as exc:
            raise NvrDependencyError(
                "ONVIF support is not installed (onvif-zeep-async missing)"
            ) from exc
        except Exception as exc:
            raise NvrDeviceError(
                f"recording search failed: {_scrub(_concise_error(exc), self.config.password)}"
            ) from exc
        search_token = _extract_search_token(find_raw)
        if not search_token:
            raise NvrDeviceError("recording search returned no search token")
        results: list[NvrRecording] = []
        seen: set[str] = set()
        try:
            stagnant = 0
            for _ in range(MAX_SEARCH_POLLS):
                try:
                    state, batch = await self._get_recording_search_results(
                        service, search_token, max_results, timeout
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    raise NvrDeviceError(
                        "recording search results failed: "
                        f"{_scrub(_concise_error(exc), self.config.password)}"
                    ) from exc
                added = 0
                for recording in batch:
                    if recording.recording_token in seen:
                        continue
                    seen.add(recording.recording_token)
                    results.append(recording)
                    added += 1
                if state.strip().lower() == "completed" or len(results) >= max_results:
                    break
                if added == 0:
                    stagnant += 1
                    if not batch and stagnant >= 2:
                        break
                else:
                    stagnant = 0
                await asyncio.sleep(0.05)
        finally:
            await self._end_search(service, search_token, timeout)
        return results[:max_results]

    async def _end_search(self, service: Any, search_token: str, timeout: float) -> None:
        """Best-effort EndSearch; never fails the caller."""
        end = getattr(service, "EndSearch", None)
        if not callable(end):
            return
        try:
            await asyncio.wait_for(end({"SearchToken": search_token}), min(timeout, 1.0))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _search_recordings(
        self, *, max_results: int = MAX_RECORDING_RESULTS, timeout: float | None = None
    ) -> list[NvrRecording]:
        service = await self._service("search")
        return await self._run_recording_search(
            service, max_results=max_results, timeout=timeout or self._timeout
        )

    async def find_recordings(
        self, from_ts: float, to_ts: float, limit: int = 100
    ) -> list[NvrRecording]:
        """List recordings overlapping ``[from_ts, to_ts]`` sorted by start."""
        limit = max(1, min(int(limit), MAX_RECORDING_RESULTS))
        service = await self._service("search")
        recordings = await self._run_recording_search(
            service, max_results=MAX_RECORDING_RESULTS, timeout=self._timeout
        )
        matching: list[NvrRecording] = []
        for recording in recordings:
            if recording.start_ts is not None and recording.start_ts > to_ts:
                continue
            if recording.end_ts is not None and recording.end_ts < from_ts:
                continue
            matching.append(recording)
        matching.sort(
            key=lambda r: (
                r.start_ts if r.start_ts is not None else float("inf"),
                r.recording_token,
            )
        )
        return matching[:limit]

    async def find_recording_at(self, start_ts: float) -> NvrRecording | None:
        """Resolve a recording covering ``start_ts`` (``None`` when none does)."""
        service = await self._service("search")
        recordings = await self._run_recording_search(
            service, max_results=MAX_RECORDING_RESULTS, timeout=self._timeout
        )
        covering = [rec for rec in recordings if rec.covers(start_ts)]
        if covering:
            covering.sort(
                key=lambda rec: (
                    rec.start_ts if rec.start_ts is not None else float("-inf"),
                    rec.recording_token,
                )
            )
            return covering[-1]
        unknown = [
            rec
            for rec in recordings
            if rec.start_ts is None and rec.end_ts is None
        ]
        if len(recordings) == 1 and len(unknown) == 1:
            return recordings[0]
        return None

    async def get_recording_information(self, recording_token: str) -> NvrRecording | None:
        """Fetch ``GetRecordingInformation`` for one recording token."""
        token = str(recording_token or "").strip()
        if not token:
            raise NvrValidationError("recording_token is required")
        service = await self._service("search")
        try:
            raw = await asyncio.wait_for(
                service.GetRecordingInformation({"RecordingToken": token}), self._timeout
            )
        except asyncio.CancelledError:
            raise
        except NvrError:
            raise
        except Exception as exc:
            raise NvrDeviceError(
                "GetRecordingInformation failed: "
                f"{_scrub(_concise_error(exc), self.config.password)}"
            ) from exc
        data = _to_plain(raw) if not isinstance(raw, Mapping) else raw
        return _recording_from_info(data)

    async def _get_recording_summary(self, service: Any, timeout: float) -> dict[str, Any]:
        try:
            raw = await asyncio.wait_for(service.GetRecordingSummary(), timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("GetRecordingSummary failed: %s", exc)
            return {}
        data = _to_plain(raw)
        summary = _get(data, "Summary", "summary")
        if isinstance(summary, Mapping):
            data = dict(summary)
        return {
            "data_from": _to_unix(_get(data, "DataFrom", "data_from")),
            "data_until": _to_unix(_get(data, "DataUntil", "data_until")),
            "number_recordings": int(_get(data, "NumberRecordings", "number_recordings") or 0),
        }

    # -- replay --------------------------------------------------------------

    async def get_replay_uri(
        self,
        recording_token: str,
        start_ts: float | None = None,
        end_ts: float | None = None,
    ) -> str:
        """Resolve ``GetReplayUri`` + vendor timestamp params + credentials."""
        token = str(recording_token or "").strip()
        if not token:
            raise NvrValidationError("recording_token is required")
        service = await self._service("replay")
        params = {
            "StreamSetup": {
                "Stream": "RTP-Unicast",
                "Transport": {"Protocol": "RTSP"},
            },
            "RecordingToken": token,
        }
        try:
            raw = await asyncio.wait_for(service.GetReplayUri(params), self._timeout)
        except asyncio.CancelledError:
            raise
        except NvrError:
            raise
        except Exception as exc:
            raise NvrDeviceError(
                f"GetReplayUri failed: {_scrub(_concise_error(exc), self.config.password)}"
            ) from exc
        uri = _extract_uri(raw)
        if not uri:
            raise NvrDeviceError("device returned no replay URI")
        if self.config.username:
            uri = apply_credentials_to_uri(uri, self.config.username, self.config.password)
        vendor = self.config.effective_vendor(self._detected_vendor)
        cfg = {
            "vendor": vendor,
            "vendor_detected": self._detected_vendor,
            "channel": self.config.channel,
            "recording_token": token,
            "transport": self.config.transport,
        }
        try:
            adapter = nvr_adapters.resolve_adapter(vendor)
            return adapter.prepare_replay_uri(uri, start_ts, end_ts, cfg)
        except Exception as exc:
            log.debug("replay URI adapter failed; using generic URI: %s", exc)
            return uri

    # -- probe ---------------------------------------------------------------

    async def probe(self) -> NvrProbeResult:
        """Probe device info, services and Profile G recording availability."""
        await self._ensure_camera()
        device_info = await self._get_device_info()
        detected = nvr_adapters.detect_vendor(device_info)
        self._detected_vendor = detected
        search_service = await self._try_service("search")
        replay_service = await self._try_service("replay")
        capabilities = {
            "search": search_service is not None,
            "replay": replay_service is not None,
        }
        supported = bool(capabilities["search"] and capabilities["replay"])
        vendor = self.config.effective_vendor(detected)
        recording_token = self.config.recording_token
        recordings_info = empty_recordings_info()
        if search_service is not None:
            budget = max(1.0, min(self._timeout, 5.0))
            try:
                recordings = await self._run_recording_search(
                    search_service, max_results=20, timeout=budget
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                recordings_info["error"] = _scrub(
                    _concise_error(exc), self.config.password
                )
                recordings = []
            if recordings:
                starts = [r.start_ts for r in recordings if r.start_ts is not None]
                ends = [r.end_ts for r in recordings if r.end_ts is not None]
                first = recordings[0]
                recordings_info.update(
                    {
                        "available": True,
                        "count": len(recordings),
                        "recording_token": first.recording_token,
                        "source_id": first.source_id,
                        "name": first.name,
                        "earliest": _iso_from_ts(min(starts)) if starts else None,
                        "latest": _iso_from_ts(max(ends)) if ends else None,
                        "status": first.status,
                    }
                )
                if not recording_token:
                    recording_token = first.recording_token
            elif not recordings_info.get("error"):
                summary = await self._get_recording_summary(search_service, budget)
                count = int(summary.get("number_recordings") or 0)
                data_from = summary.get("data_from")
                data_until = summary.get("data_until")
                if count > 0 or data_from is not None or data_until is not None:
                    recordings_info.update(
                        {
                            "available": bool(count > 0 or data_from is not None),
                            "count": count,
                            "earliest": _iso_from_ts(data_from),
                            "latest": _iso_from_ts(data_until),
                        }
                    )
        return NvrProbeResult(
            ok=True,
            error="",
            endpoint_used=redact_uri(self.working_endpoint),
            device_info=device_info,
            vendor=vendor,
            vendor_detected=detected,
            capabilities=capabilities,
            supported=supported,
            recording_token=recording_token,
            recordings_info=recordings_info,
        )

    # -- lifecycle -----------------------------------------------------------

    async def aclose(self) -> None:
        """Close the underlying ONVIF transports/services."""
        camera = self._camera
        self._camera = None
        self._devicemgmt = None
        self._search = None
        self._replay = None
        if camera is not None:
            await _close_camera(camera)

    def close(self) -> None:
        """Best-effort sync close scheduling (never raises)."""
        camera = self._camera
        self._camera = None
        self._devicemgmt = None
        self._search = None
        self._replay = None
        if camera is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            task = loop.create_task(_close_camera(camera))
            _BACKGROUND_TASKS.add(task)
            task.add_done_callback(_BACKGROUND_TASKS.discard)
        else:
            try:
                asyncio.run(_close_camera(camera))
            except Exception as exc:
                log.debug("closing ONVIF NVR client failed: %s", exc)


# Keep detached helper tasks (best-effort EndSearch/sync close) alive.
_BACKGROUND_TASKS: set[asyncio.Task] = set()


async def probe_nvr(
    config: NvrClientConfig, timeout: float | None = None
) -> NvrProbeResult:
    """Probe an NVR endpoint; never raises (failures become ``ok=False``)."""
    budget = max(float(timeout if timeout is not None else config.timeout), 0.1)
    if not (config.endpoint or "").strip():
        return NvrProbeResult(
            ok=False,
            error="NVR ONVIF endpoint is not configured",
            endpoint_used="",
            vendor=config.effective_vendor(),
            vendor_detected=config.vendor_detected,
            capabilities={"search": False, "replay": False},
            supported=False,
            recording_token=config.recording_token,
            recordings_info=empty_recordings_info(),
        )
    if not onvif_available():
        return NvrProbeResult(
            ok=False,
            error="ONVIF support is not installed (onvif-zeep-async missing)",
            endpoint_used=redact_uri(config.endpoint),
            vendor=config.effective_vendor(),
            vendor_detected=config.vendor_detected,
            capabilities={"search": False, "replay": False},
            supported=False,
            recording_token=config.recording_token,
            recordings_info=empty_recordings_info(),
        )
    probe_config = replace(config, timeout=budget)
    client = NvrClient(probe_config)
    error = ""
    try:
        result = await asyncio.wait_for(client.probe(), budget)
        return result
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        error = f"probe timed out after {budget:.1f}s"
    except NvrError as exc:
        error = str(exc) or type(exc).__name__
    except Exception as exc:
        error = _concise_error(exc)
    finally:
        await client.aclose()
    error = _scrub(error, config.password)
    detected = client.detected_vendor
    return NvrProbeResult(
        ok=False,
        error=error or "probe failed",
        endpoint_used=redact_uri(client.working_endpoint),
        device_info={},
        vendor=config.effective_vendor(detected),
        vendor_detected=detected,
        capabilities={"search": False, "replay": False},
        supported=False,
        recording_token=config.recording_token,
        recordings_info=empty_recordings_info(),
    )
