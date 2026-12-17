"""Vendor adapters for ONVIF Profile G replay URIs.

ONVIF Profile G standardizes recording search and ``GetReplayUri`` but real
NVRs/cameras differ in how a replay URI selects a time window. Each vendor
preset is a small, best-effort transformation applied on top of the generic
Profile G flow (``GetReplayUri`` -> RTSP/HTTP URI -> PyAV seek):

- ``generic``: returns the device's URI unchanged (PyAV seeks the stream).
- ``hikvision``: appends ``starttime``/``endtime`` in Hikvision's compact UTC
  format (``YYYYMMDDTHHMMSSZ``), the format used by ``/Streaming/tracks/...``
  playback URIs. Existing query parameters are preserved.
- ``dahua``: appends ``starttime``/``endtime`` in Dahua's local-style
  ``YYYY-MM-DD HH:MM:SS`` format used by its playback CGI/RTSP endpoints.
- ``axis`` / ``uniview``: presets for detection and hints; their Profile G
  replay URIs are used unchanged (safe fallback to generic behavior).

All transformations are defensive: malformed/empty URIs, missing timestamps,
or already-present query parameters never raise and leave the URI usable.
Credentials are embedded by the client before adapters run, so adapters never
touch userinfo.
"""

from __future__ import annotations

import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "ADAPTERS",
    "DEFAULT_VENDOR",
    "VENDOR_CHOICES",
    "Vendors",
    "VendorAdapter",
    "adapter_names",
    "detect",
    "detect_vendor",
    "get_adapter",
    "prepare_replay_uri",
    "resolve_adapter",
    "vendors",
]

DEFAULT_VENDOR = "generic"
HIKVISION = "hikvision"
DAHUA = "dahua"
AXIS = "axis"
UNIVIEW = "uniview"

#: Concrete adapter names (excluding the ``auto`` selector).
vendors: tuple[str, ...] = (DEFAULT_VENDOR, HIKVISION, DAHUA, AXIS, UNIVIEW)
#: Values accepted by the ``vendor`` configuration field.
VENDOR_CHOICES: tuple[str, ...] = ("auto", *vendors)


class Vendors:
    """Namespace of vendor identifiers (convenience for callers/tests)."""

    AUTO = "auto"
    GENERIC = DEFAULT_VENDOR
    HIKVISION = HIKVISION
    DAHUA = DAHUA
    AXIS = AXIS
    UNIVIEW = UNIVIEW


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read a config value from a mapping or an object (attribute)."""
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _info_text(device_info: Any, keys: tuple[str, ...]) -> str:
    """Join the requested device-info fields as lowercase text."""
    parts: list[str] = []
    for key in keys:
        value = None
        if isinstance(device_info, Mapping):
            value = device_info.get(key)
            if value is None:
                # Case-insensitive fallback for fakes using Manufacturer/Model.
                lowered = key.lower()
                for candidate, candidate_value in device_info.items():
                    if str(candidate).lower() == lowered:
                        value = candidate_value
                        break
        elif device_info is not None:
            value = getattr(device_info, key, None)
        if value:
            parts.append(str(value))
    return " ".join(parts).lower()


def _to_epoch(value: Any) -> float | None:
    """Accept unix seconds or an aware/naive datetime; return unix seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return dt.timestamp()
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_ts(value: Any, fmt: str) -> str | None:
    epoch = _to_epoch(value)
    if epoch is None:
        return None
    try:
        return datetime.fromtimestamp(epoch, tz=UTC).strftime(fmt)
    except (OverflowError, OSError, ValueError):
        return None


def _append_query_params(uri: str, params: dict[str, str]) -> str:
    """Add query parameters to ``uri`` without overwriting existing ones.

    Preserves fragment and existing parameters verbatim. Returns ``uri``
    unchanged when it is empty/unparseable or there is nothing to add.
    """
    if not uri or not isinstance(uri, str) or not params:
        return uri
    try:
        parsed = urllib.parse.urlsplit(uri)
    except ValueError:
        return uri
    if not parsed.scheme or parsed.hostname is None:
        return uri
    existing = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    present = {key.lower() for key, _ in existing}
    added = False
    for key, value in params.items():
        if value is None or key.lower() in present:
            continue
        existing.append((key, value))
        present.add(key.lower())
        added = True
    if not added:
        return uri
    query = urllib.parse.urlencode(existing, quote_via=urllib.parse.quote)
    return urllib.parse.urlunsplit(parsed._replace(query=query))


@dataclass(frozen=True)
class VendorAdapter:
    """Base vendor adapter; override ``prepare_replay_uri`` for quirks."""

    name: str
    label: str = ""
    #: Lowercase substrings that identify this vendor in manufacturer/model.
    detect_tokens: tuple[str, ...] = ()
    #: Optional model-prefix hints (lowercase) matched against ``model``.
    model_prefixes: tuple[str, ...] = ()
    #: strftime format for replay start/end query params; None = unchanged URI.
    timestamp_format: str | None = None
    start_param: str = "starttime"
    end_param: str = "endtime"
    description: str = ""

    # -- detection -----------------------------------------------------------

    def detect(self, device_info: Any) -> str | None:
        """Return this adapter's name when ``device_info`` looks like it."""
        if self.name == DEFAULT_VENDOR or not (self.detect_tokens or self.model_prefixes):
            return None
        manufacturer = _info_text(device_info, ("manufacturer",))
        model = _info_text(device_info, ("model",))
        haystack = f"{manufacturer} {model}"
        for token in self.detect_tokens:
            if token and token in haystack:
                return self.name
        for prefix in self.model_prefixes:
            if prefix and (model.startswith(prefix) or f" {prefix}" in model):
                return self.name
        return None

    # -- URI building --------------------------------------------------------

    def _timestamp_params(self, start_ts: Any, end_ts: Any) -> dict[str, str]:
        if not self.timestamp_format:
            return {}
        params: dict[str, str] = {}
        start = _format_ts(start_ts, self.timestamp_format)
        end = _format_ts(end_ts, self.timestamp_format)
        if start:
            params[self.start_param] = start
        if end:
            params[self.end_param] = end
        return params

    def prepare_replay_uri(
        self,
        uri: str,
        start_ts: float | None,
        end_ts: float | None,
        cfg: Any = None,
    ) -> str:
        """Return the replay URI to open for this vendor (best effort)."""
        if not uri or not isinstance(uri, str):
            return uri
        params = self._timestamp_params(start_ts, end_ts)
        if not params:
            return uri
        return _append_query_params(uri, params)

    # -- hints ---------------------------------------------------------------

    def recording_token_hint(self, cfg: Any = None) -> str | None:
        """Configured recording token hint, or ``None``."""
        token = _cfg_get(cfg, "recording_token")
        if token is None:
            return None
        token = str(token).strip()
        return token or None

    def source_hint(self, cfg: Any = None) -> str:
        """Configured channel/source hint as a string ('' when unset)."""
        channel = _cfg_get(cfg, "channel")
        return "" if channel is None else str(channel).strip()


def _build_adapters() -> dict[str, VendorAdapter]:
    """Construct the static adapter registry."""
    generic = VendorAdapter(
        name=DEFAULT_VENDOR,
        label="Generic (ONVIF Profile G)",
        description="Generic Profile G: GetReplayUri URI unchanged; PyAV seeks the stream.",
    )
    hikvision = VendorAdapter(
        name=HIKVISION,
        label="Hikvision",
        detect_tokens=("hikvision",),
        model_prefixes=("ds-", "ids-"),
        timestamp_format="%Y%m%dT%H%M%SZ",
        description=(
            "Hikvision: appends compact UTC starttime/endtime query params to the "
            "GetReplayUri result (Streaming/tracks playback style)."
        ),
    )
    dahua = VendorAdapter(
        name=DAHUA,
        label="Dahua",
        detect_tokens=("dahua", "alhua"),
        model_prefixes=("dh-",),
        timestamp_format="%Y-%m-%d %H:%M:%S",
        description=(
            "Dahua: appends starttime/endtime query params in Dahua's "
            "YYYY-MM-DD HH:MM:SS style (best effort for playback CGI/RTSP endpoints)."
        ),
    )
    axis = VendorAdapter(
        name=AXIS,
        label="Axis",
        detect_tokens=("axis",),
        model_prefixes=("axis ",),
        description=(
            "Axis: Profile G replay URIs are used unchanged; seeking is left to PyAV "
            "(safe generic fallback)."
        ),
    )
    uniview = VendorAdapter(
        name=UNIVIEW,
        label="Uniview",
        detect_tokens=("uniview", "unv technologies", "unv"),
        model_prefixes=("ipc2", "nvr3"),
        description=(
            "Uniview: Profile G replay URIs are used unchanged; seeking is left to "
            "PyAV (safe generic fallback)."
        ),
    )
    return {
        generic.name: generic,
        hikvision.name: hikvision,
        dahua.name: dahua,
        axis.name: axis,
        uniview.name: uniview,
    }


#: Registry of vendor name -> :class:`VendorAdapter`.
ADAPTERS: dict[str, VendorAdapter] = _build_adapters()


def adapter_names() -> list[str]:
    """Names of the concrete registered adapters."""
    return list(ADAPTERS)


def get_adapter(vendor: Any) -> VendorAdapter:
    """Return the adapter for ``vendor``; unknown/auto/None -> generic."""
    name = str(vendor or "").strip().lower()
    if name in ADAPTERS:
        return ADAPTERS[name]
    return ADAPTERS[DEFAULT_VENDOR]


def detect_vendor(device_info: Any) -> str | None:
    """Detect the vendor name from ONVIF device info (manufacturer/model)."""
    for name, adapter in ADAPTERS.items():
        if name == DEFAULT_VENDOR:
            continue
        try:
            matched = adapter.detect(device_info)
        except Exception:
            matched = None
        if matched:
            return matched
    return None


def detect(device_info: Any) -> str | None:
    """Public alias of :func:`detect_vendor` (``detect(device_info) -> vendor``)."""
    return detect_vendor(device_info)


def resolve_adapter(vendor: Any = "auto", device_info: Any = None) -> VendorAdapter:
    """Pick the effective adapter for a configured vendor and device info.

    ``vendor`` of ``auto``/blank picks :func:`detect_vendor` and falls back to
    generic; an explicitly configured known vendor always wins; unknown values
    also fall back to generic.
    """
    name = str(vendor or "").strip().lower()
    if name and name != "auto":
        return get_adapter(name)
    detected = detect_vendor(device_info) if device_info else None
    return get_adapter(detected or DEFAULT_VENDOR)


def prepare_replay_uri(
    uri: str,
    start_ts: float | None,
    end_ts: float | None,
    cfg: Any = None,
) -> str:
    """Prepare a replay URI using the vendor selected by ``cfg``.

    ``cfg`` may be a mapping or object carrying ``vendor`` (default ``auto``),
    optional ``vendor_detected`` / ``device_info`` for auto resolution, plus
    ``channel``/``recording_token`` hints. Auto resolution never raises.
    """
    if not uri or not isinstance(uri, str):
        return uri
    vendor = _cfg_get(cfg, "vendor", "auto")
    name = str(vendor or "auto").strip().lower()
    if name in ("", "auto"):
        detected = _cfg_get(cfg, "vendor_detected")
        if not detected:
            detected = detect_vendor(_cfg_get(cfg, "device_info"))
        adapter = get_adapter(detected or DEFAULT_VENDOR)
    else:
        adapter = get_adapter(name)
    try:
        return adapter.prepare_replay_uri(uri, start_ts, end_ts, cfg)
    except Exception:
        # Adapters must never break playback; fall back to the original URI.
        return uri
