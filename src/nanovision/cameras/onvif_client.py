"""Async ONVIF client: probe cameras and drive stream/snapshot/PTZ.

Wraps ``onvif-zeep-async`` (``from onvif import ONVIFCamera``). All heavy
third-party imports (``onvif``/``zeep``/``aiohttp``) happen lazily inside
functions, so importing this module - and therefore the whole package - never
pulls the SOAP stack. This keeps server boot and unit tests fast on machines
without the ONVIF dependency installed.

Two entry points:

- :func:`probe_onvif` - one-shot capability probe used by "add camera" flows.
  Never raises; failures come back as ``OnvifProbeResult(ok=False, error=...)``.
- :class:`OnvifClient` - reusable client for an adopted camera (stream URIs,
  snapshot URI, continuous PTZ movement, presets).
"""

from __future__ import annotations

import asyncio
import logging
import time
import urllib.parse
from typing import Any

from pydantic import BaseModel, Field

from nanovision.models import OnvifConfig

log = logging.getLogger(__name__)

# ONVIF tt:VideoEncoding enum values observed in the wild.
_VIDEO_ENCODINGS: dict[int, str] = {0: "JPEG", 1: "MPEG4", 2: "H264", 6: "H265"}

_DEFAULT_DEVICE_SERVICE_PATH = "/onvif/device_service"


class OnvifProbeResult(BaseModel):
    """Outcome of :func:`probe_onvif` (API ``POST /onvif/probe`` payload)."""

    ok: bool = False
    error: str = ""
    device_info: dict[str, Any] = Field(default_factory=dict)  # manufacturer, model, ...
    profiles: list[dict[str, Any]] = Field(
        default_factory=list
    )  # {token,name,width,height,encoder}
    snapshot_uri: str | None = None
    stream_uri: str | None = None  # for profile_token (default: first profile)
    profile_token: str | None = None  # profile whose URIs are resolved above
    ptz: bool = False
    endpoint: str = ""


def parse_device_service_url(endpoint: str) -> tuple[str, int, str]:
    """Split an ONVIF device service URL into ``(host, port, path)``.

    ``http://1.2.3.4/onvif/device_service`` -> ``("1.2.3.4", 80,
    "/onvif/device_service")``. Handles ``https`` (default 443), explicit
    ports and missing/empty path (defaults to ``/onvif/device_service``).
    Raises :class:`ValueError` on garbage input.
    """
    if not isinstance(endpoint, str):
        raise ValueError(f"invalid ONVIF endpoint {endpoint!r}: expected a URL string")
    endpoint = endpoint.strip()
    if not endpoint:
        raise ValueError("invalid ONVIF endpoint: empty string")
    try:
        parsed = urllib.parse.urlsplit(endpoint)
    except ValueError as exc:
        raise ValueError(f"invalid ONVIF endpoint {endpoint!r}: {exc}") from exc
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"invalid ONVIF endpoint {endpoint!r}: scheme must be http or https")
    host = parsed.hostname
    if not host:
        raise ValueError(f"invalid ONVIF endpoint {endpoint!r}: missing host")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid ONVIF endpoint {endpoint!r}: {exc}") from exc
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    path = parsed.path if parsed.path and parsed.path != "/" else _DEFAULT_DEVICE_SERVICE_PATH
    return host, port, path


def normalize_credentials(username: Any, password: Any) -> tuple[str, str]:
    """Coerce ONVIF credentials to plain strings; ``None`` becomes ``""``.

    Single choke point for every ``ONVIFCamera`` construction: onvif-zeep-async's
    WS-Security token crashes with an lxml ``TypeError`` when handed ``None``,
    so anonymous access must always reach the library as empty strings.
    """
    return (
        "" if username is None else str(username),
        "" if password is None else str(password),
    )


def _bracket_ipv6(host: str) -> str:
    """Bracket an IPv6 literal for use inside a URL authority part."""
    return f"[{host}]" if ":" in host else host


def build_device_xaddr(endpoint: str) -> str | None:
    """Rebuild the device-service xaddr for ``endpoint``, honoring its path.

    ``http://cam:8899/custom/onvif`` -> ``http://cam:8899/custom/onvif``.
    Returns ``None`` when the endpoint uses the default device-service path, in
    which case the ONVIF library's own fixed ``/onvif/device_service`` xaddr is
    correct and no override is needed.
    """
    host, port, path = parse_device_service_url(endpoint)
    if path == _DEFAULT_DEVICE_SERVICE_PATH:
        return None
    try:
        scheme = urllib.parse.urlsplit(endpoint.strip()).scheme or "http"
    except ValueError:  # pragma: no cover - parse_device_service_url already validated
        scheme = "http"
    return f"{scheme}://{_bracket_ipv6(host)}:{port}{path}"


def _path_aware_camera_cls(base: type) -> type:
    """Subclass ``base`` (onvif's ``ONVIFCamera``) with an overridable device xaddr.

    python-onvif-zeep-async hardcodes ``<host>:<port>/onvif/device_service`` for
    the device service in ``get_definition``; cameras that serve their device
    service on a nonstandard path would be unreachable. Instances of the
    subclass may set ``device_xaddr`` to replace exactly that first lookup;
    media/PTZ service xaddrs still come from the device's own GetServices reply.
    Built per call (not cached) so test doubles patched into ``onvif`` are
    always the actual base class.
    """

    def get_definition(self, name, port_type=None):
        xaddr, wsdl_file, binding_name = base.get_definition(self, name, port_type)
        if name == "devicemgmt" and self.device_xaddr:
            return self.device_xaddr, wsdl_file, binding_name
        return xaddr, wsdl_file, binding_name

    return type(
        "_PathAwareONVIFCamera",
        (base,),
        {"device_xaddr": "", "get_definition": get_definition, "__module__": __name__},
    )


def build_camera(endpoint: str, username: Any, password: Any) -> Any:
    """Construct the onvif ``ONVIFCamera`` for ``endpoint``.

    Credentials are normalized via :func:`normalize_credentials` (never
    ``None``); a non-default device-service path is honored by pre-selecting
    the rebuilt xaddr for the device service lookup (see
    :func:`build_device_xaddr`).
    """
    from onvif import ONVIFCamera  # heavy import stays lazy

    host, port, _path = parse_device_service_url(endpoint)
    username, password = normalize_credentials(username, password)
    camera = _path_aware_camera_cls(ONVIFCamera)(host, port, username, password, no_cache=True)
    device_xaddr = build_device_xaddr(endpoint)
    if device_xaddr is not None:
        camera.device_xaddr = device_xaddr
    return camera


def apply_credentials_to_uri(uri: str, username: str, password: str) -> str:
    """Insert ``user:password@`` into a rtsp/http URI's authority part.

    Username and password are URL-quoted so special characters survive. The
    URI is returned unchanged when there is nothing to do: empty ``username``,
    empty ``uri``, no host part, or credentials already present.
    """
    if not uri or not username:
        return uri
    try:
        parsed = urllib.parse.urlsplit(uri)
    except ValueError:
        return uri
    if not parsed.scheme or parsed.hostname is None or not parsed.netloc:
        return uri
    if parsed.username is not None or parsed.password is not None:
        return uri  # credentials already embedded
    quoted_user = urllib.parse.quote(username, safe="")
    quoted_pwd = urllib.parse.quote(password, safe="")
    netloc = f"{quoted_user}:{quoted_pwd}@{parsed.netloc}"
    return urllib.parse.urlunsplit(
        (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
    )


def _concise_error(exc: BaseException) -> str:
    """Short one-line error string (``Type: message``), truncated for the UI."""
    text = f"{type(exc).__name__}: {exc}".strip()
    if len(text) > 240:
        text = text[:237] + "..."
    return text


def _as_list(value: Any) -> list[Any]:
    """Normalize a zeep multi-occurrence result (single item vs list) to a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _plain(obj: Any) -> dict[str, Any]:
    """Convert a zeep object to a plain dict via ``zeep.helpers.serialize_object``.

    Heavy import stays local. Non-object inputs or serialization failures yield
    an empty dict so callers can use ``.get()`` unconditionally.
    """
    from zeep.helpers import serialize_object

    if obj is None:
        return {}
    try:
        data = serialize_object(obj)
    except Exception as exc:  # zeep raises on oddly shaped payloads
        log.debug("zeep serialization failed: %s", exc)
        return {}
    return dict(data) if isinstance(data, dict) else {}


def _to_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _encoding_name(value: Any) -> str:
    if value is None:
        return ""
    try:
        return _VIDEO_ENCODINGS.get(int(value), str(value))
    except (TypeError, ValueError):
        return str(value)


def _profile_to_dict(profile: Any) -> dict[str, Any]:
    """Map a ``tt:Profile`` zeep object to ``{token, name, width, height, encoder}``.

    Note on casing: zeep's ``serialize_object`` keys XML *attributes* by their
    declared schema name (``token``) and XML *elements* by their element name
    (``Name``, ``VideoEncoderConfiguration``) — hence the mixed lookups.
    """
    data = _plain(profile)
    encoder_cfg = data.get("VideoEncoderConfiguration")
    if not isinstance(encoder_cfg, dict):
        encoder_cfg = {}
    resolution = encoder_cfg.get("Resolution")
    if not isinstance(resolution, dict):
        resolution = {}
    token = data.get("token") or data.get("Token") or ""
    return {
        "token": str(token),
        "name": str(data.get("Name") or ""),
        "width": _to_int(resolution.get("Width")),
        "height": _to_int(resolution.get("Height")),
        "encoder": _encoding_name(encoder_cfg.get("Encoding")),
    }


def _extract_uri(response: Any) -> str | None:
    """Pull the ``Uri`` field out of a MediaUri response (stream/snapshot)."""
    uri = _plain(response).get("Uri")
    return str(uri) if uri else None


async def _close_camera(camera: Any) -> None:
    """Close an ``ONVIFCamera``'s aiohttp sessions/zeep transports, never raising."""
    try:
        close = getattr(camera, "close", None)
        if close is not None:
            await close()
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.debug("Closing ONVIF camera client failed: %s", exc)


async def _has_ptz(camera: Any) -> bool:
    """True when the device exposes a PTZ service (creating its client succeeds)."""
    try:
        await camera.create_ptz_service()
    except Exception as exc:
        log.debug("Device %s has no PTZ service: %s", camera.host, exc)
        return False
    return True


async def _guarded_call(awaitable: Any, timeout: float, what: str) -> Any | None:
    """Await a service call with its own timeout; failures become ``None``.

    Every probe sub-step is independently guarded so one failing service
    (timeout, fault, unsupported op) never cancels the extraction of the
    others (order-independent probe, SPEC 10).
    """
    try:
        return await asyncio.wait_for(awaitable, max(float(timeout), 0.1))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.debug("ONVIF probe step %s failed: %s", what, exc)
        return None


def _select_profile_token(
    profiles: list[dict[str, Any]], requested: str | None
) -> str:
    """Pick the profile to resolve URIs for: requested token if present, else the first.

    Cameras list several media profiles (e.g. an H.265 main stream and an
    H.264 sub stream); the caller picks one and the resolved stream/snapshot
    URIs must belong to that profile. An unknown token falls back to the first
    profile (the result's ``profile_token`` reports what was actually used).
    """
    tokens = [str(p.get("token")) for p in profiles if p.get("token")]
    if not tokens:
        return ""
    if requested:
        if requested in tokens:
            return requested
        log.warning("ONVIF probe requested unknown profile %r; using %r", requested, tokens[0])
    return tokens[0]


async def _do_probe(
    endpoint: str,
    username: str,
    password: str,
    result: OnvifProbeResult,
    timeout: float,
    profile_token: str | None = None,
) -> OnvifProbeResult:
    """Probe body; mutates ``result`` in place and always closes the camera."""
    camera = build_camera(endpoint, username, password)
    try:
        await asyncio.wait_for(camera.update_xaddrs(), max(float(timeout), 0.1))

        # From here on each service is extracted independently: a camera that
        # answers the device service but chokes on media/PTZ still yields a
        # partial (ok=True) result with whatever worked.
        devicemgmt = await _guarded_call(
            camera.create_devicemgmt_service(), timeout, "devicemgmt-service"
        )
        info_call = devicemgmt.GetDeviceInformation() if devicemgmt is not None else None
        info = _plain(await _guarded_call(info_call, timeout, "GetDeviceInformation") or {})
        result.device_info = {
            "manufacturer": str(info.get("Manufacturer") or ""),
            "model": str(info.get("Model") or ""),
            "firmware_version": str(info.get("FirmwareVersion") or ""),
            "serial_number": str(info.get("SerialNumber") or ""),
            "hardware_id": str(info.get("HardwareId") or ""),
        }

        media = await _guarded_call(camera.create_media_service(), timeout, "media-service")
        profiles_raw = (
            await _guarded_call(media.GetProfiles(), timeout, "GetProfiles") if media else None
        )
        if profiles_raw is not None:
            result.profiles = [_profile_to_dict(p) for p in _as_list(profiles_raw)]

        token = _select_profile_token(result.profiles, profile_token)
        if token:
            result.profile_token = token
        if media is not None and token:
            stream_setup = {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}}
            stream_response = await _guarded_call(
                media.GetStreamUri({"ProfileToken": token, "StreamSetup": stream_setup}),
                timeout,
                "GetStreamUri",
            )
            if stream_response is not None:
                result.stream_uri = _extract_uri(stream_response)
            # Independent of GetStreamUri: a failing snapshot lookup must not
            # drop the stream URI (and vice versa).
            snapshot_response = await _guarded_call(
                media.GetSnapshotUri({"ProfileToken": token}), timeout, "GetSnapshotUri"
            )
            if snapshot_response is not None:
                result.snapshot_uri = _extract_uri(snapshot_response)

        result.ptz = await _has_ptz(camera)

        # Cameras frequently return stream/snapshot URIs without credentials or
        # with a host only they can resolve; embed the configured credentials.
        if username:
            if result.stream_uri:
                result.stream_uri = apply_credentials_to_uri(result.stream_uri, username, password)
            if result.snapshot_uri:
                result.snapshot_uri = apply_credentials_to_uri(
                    result.snapshot_uri, username, password
                )

        result.ok = True
        result.endpoint = endpoint  # the endpoint that actually worked
        return result
    finally:
        await _close_camera(camera)


async def probe_onvif(
    endpoint: str,
    username: str = "",
    password: str = "",
    timeout: float = 6.0,
    profile_token: str | None = None,
) -> OnvifProbeResult:
    """One-shot ONVIF probe: device info, profiles, stream/snapshot URIs, PTZ flag.

    ``profile_token`` selects the media profile whose ``GetStreamUri`` and
    ``GetSnapshotUri`` are resolved into ``stream_uri`` / ``snapshot_uri``
    (default: the first profile; an unknown token falls back to the first and
    ``result.profile_token`` reports the profile the URIs belong to).

    Never raises - any failure (bad endpoint, network error, auth failure,
    timeout) is reported as ``OnvifProbeResult(ok=False, error=<concise str>)``.
    The overall wall-clock budget is enforced with ``asyncio.wait_for`` and
    every service call inside gets its own per-call timeout.

    A nonstandard device-service path is honored: the probe talks to
    ``scheme://host:port<path>``. Should that fail, it retries once with the
    default ``/onvif/device_service`` path (within the remaining time budget)
    and ``result.endpoint`` reports the endpoint that actually worked.
    """
    requested_token = str(profile_token).strip() if profile_token else None
    result = OnvifProbeResult(endpoint=endpoint)
    budget = max(float(timeout), 0.1)
    started = time.monotonic()
    try:
        return await asyncio.wait_for(
            _do_probe(endpoint, username, password, result, budget, requested_token), budget
        )
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        result.error = f"probe timed out after {float(timeout):.1f}s"
        log.warning("ONVIF probe of %s timed out after %.1fs", endpoint, timeout)
    except ValueError as exc:
        result.error = str(exc)
        log.warning("ONVIF probe of %s rejected: %s", endpoint, exc)
        return result
    except Exception as exc:
        result.error = _concise_error(exc)
        log.warning("ONVIF probe of %s failed: %s", endpoint, result.error)

    # First attempt failed: retry once on the default device-service path when
    # the endpoint asked for a custom one (cameras occasionally serve both).
    host, port, path = parse_device_service_url(endpoint)
    if path == _DEFAULT_DEVICE_SERVICE_PATH:
        return result
    remaining = budget - (time.monotonic() - started)
    if remaining < 0.2:
        return result
    try:
        scheme = urllib.parse.urlsplit(endpoint.strip()).scheme or "http"
    except ValueError:  # pragma: no cover - already validated above
        return result
    fallback = f"{scheme}://{_bracket_ipv6(host)}:{port}{_DEFAULT_DEVICE_SERVICE_PATH}"
    retry_result = OnvifProbeResult(endpoint=fallback)
    try:
        return await asyncio.wait_for(
            _do_probe(
                fallback, username, password, retry_result, min(remaining, budget), requested_token
            ),
            remaining,
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # fallback failed too: keep the original error/report
        return result


class OnvifClient:
    """Reusable async client for an adopted ONVIF camera.

    The underlying ``ONVIFCamera`` and its services are created lazily on first
    use and cached; :meth:`close` releases the zeep/aiohttp transports.
    """

    def __init__(self, cfg: OnvifConfig, timeout: float = 6.0) -> None:
        self._cfg = cfg
        self._timeout = max(float(timeout), 0.1)
        self._camera: Any = None
        self._media: Any = None
        self._ptz: Any = None
        self._ptz_checked: bool = False

    # ---- internal helpers --------------------------------------------------

    async def _ensure_camera(self) -> Any:
        """Create (once) and return the ``ONVIFCamera`` with resolved xaddrs."""
        if self._camera is None:
            # build_camera normalizes credentials (never None - the library's
            # wsse token crashes on None) and honors nonstandard device-service
            # paths via the xaddr override.
            camera = build_camera(self._cfg.endpoint, self._cfg.username, self._cfg.password)
            try:
                await asyncio.wait_for(camera.update_xaddrs(), self._timeout)
            except asyncio.CancelledError:
                await _close_camera(camera)
                raise
            except Exception as exc:
                await _close_camera(camera)
                if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                    raise TimeoutError(
                        f"ONVIF device at {self._cfg.endpoint} did not answer "
                        f"within {self._timeout:.1f}s"
                    ) from exc
                raise
            self._camera = camera
        return self._camera

    async def _ensure_media(self) -> Any:
        if self._media is None:
            camera = await self._ensure_camera()
            self._media = await camera.create_media_service()
        return self._media

    async def _ensure_ptz(self) -> Any:
        """Return the PTZ service client, probing availability only once."""
        if not self._ptz_checked:
            camera = await self._ensure_camera()
            try:
                self._ptz = await camera.create_ptz_service()
            except Exception as exc:
                self._ptz = None
                log.debug("Camera %s has no PTZ service: %s", self._cfg.endpoint, exc)
            self._ptz_checked = True
        if self._ptz is None:
            raise RuntimeError(
                f"camera does not expose an ONVIF PTZ service ({self._cfg.endpoint})"
            )
        return self._ptz

    async def _resolve_profile_token(self, profile_token: str | None = None) -> str:
        """Explicit token, else the configured one, else the camera's first profile."""
        token = profile_token or self._cfg.profile_token
        if token:
            return token
        media = await self._ensure_media()
        profiles = _as_list(await asyncio.wait_for(media.GetProfiles(), self._timeout))
        for profile in profiles:
            data = _plain(profile)
            candidate = str(data.get("token") or data.get("Token") or "")
            if candidate:
                return candidate
        raise RuntimeError(f"camera exposes no media profiles ({self._cfg.endpoint})")

    # ---- media ---------------------------------------------------------------

    async def get_stream_uri(self, profile_token: str | None = None) -> str:
        """RTSP URI for a profile (default: configured or first profile).

        Credentials from the ONVIF config are embedded into the returned URI
        when a username is configured (cameras often omit them).
        """
        media = await self._ensure_media()
        token = await self._resolve_profile_token(profile_token)
        response = await asyncio.wait_for(
            media.GetStreamUri(
                {
                    "ProfileToken": token,
                    "StreamSetup": {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}},
                }
            ),
            self._timeout,
        )
        uri = _extract_uri(response)
        if not uri:
            raise RuntimeError(f"camera returned no stream URI for profile {token!r}")
        if self._cfg.username:
            uri = apply_credentials_to_uri(uri, self._cfg.username, self._cfg.password)
        return uri

    async def get_snapshot_uri(self) -> str:
        """JPEG snapshot URI for the default profile (credentials embedded)."""
        media = await self._ensure_media()
        token = await self._resolve_profile_token(None)
        response = await asyncio.wait_for(
            media.GetSnapshotUri({"ProfileToken": token}), self._timeout
        )
        uri = _extract_uri(response)
        if not uri:
            raise RuntimeError(f"camera returned no snapshot URI for profile {token!r}")
        if self._cfg.username:
            uri = apply_credentials_to_uri(uri, self._cfg.username, self._cfg.password)
        return uri

    # ---- PTZ -----------------------------------------------------------------

    async def ptz_continuous(self, pan_speed: float, tilt_speed: float, zoom_speed: float) -> None:
        """Start continuous movement; speeds clamped to [-1, 1]. Stop is explicit."""
        ptz = await self._ensure_ptz()
        token = await self._resolve_profile_token(None)

        def clamp(value: float) -> float:
            return max(-1.0, min(1.0, float(value)))

        await asyncio.wait_for(
            ptz.ContinuousMove(
                {
                    "ProfileToken": token,
                    "Velocity": {
                        "PanTilt": {"x": clamp(pan_speed), "y": clamp(tilt_speed)},
                        "Zoom": {"x": clamp(zoom_speed)},
                    },
                    # No Duration: keep moving until ptz_stop() is called.
                }
            ),
            self._timeout,
        )

    async def ptz_stop(self) -> None:
        """Stop all PTZ movement (pan/tilt/zoom)."""
        ptz = await self._ensure_ptz()
        token = await self._resolve_profile_token(None)
        await asyncio.wait_for(ptz.Stop({"ProfileToken": token}), self._timeout)

    async def ptz_goto_preset(self, preset_token: str) -> None:
        """Move to a stored preset identified by its token (e.g. ``"1"``)."""
        if not preset_token:
            raise ValueError("preset_token must not be empty")
        ptz = await self._ensure_ptz()
        token = await self._resolve_profile_token(None)
        await asyncio.wait_for(
            ptz.GotoPreset({"ProfileToken": token, "PresetToken": preset_token}), self._timeout
        )

    async def ptz_get_presets(self) -> list[dict[str, str]]:
        """Read the device's REAL preset list (``GetPresets``) for a profile.

        Returns ``[{"token", "name"}, ...]`` for the configured/default profile;
        a device that reports no presets yields ``[]``. Token-less entries
        (malformed payloads) are skipped; a missing ``Name`` maps to ``""``.
        Raises on transport/PTZ-service failure so callers can map it to their
        error contract.
        """
        ptz = await self._ensure_ptz()
        token = await self._resolve_profile_token(None)
        response = await asyncio.wait_for(ptz.GetPresets({"ProfileToken": token}), self._timeout)
        presets: list[dict[str, str]] = []
        for item in _as_list(response):
            data = _plain(item)
            preset_token = str(data.get("token") or data.get("Token") or "")
            if not preset_token:
                continue
            presets.append({"token": preset_token, "name": str(data.get("Name") or "")})
        return presets

    # ---- lifecycle -----------------------------------------------------------

    async def aclose(self) -> None:
        """Async close of the underlying zeep/aiohttp transports."""
        camera, self._camera, self._media, self._ptz = self._camera, None, None, None
        self._ptz_checked = False
        if camera is not None:
            await _close_camera(camera)

    def close(self) -> None:
        """Release the underlying transports without blocking the caller.

        When a loop is running the close is scheduled as a detached task;
        otherwise it runs on a fresh loop. Errors are logged, never raised.
        """
        camera, self._camera, self._media, self._ptz = self._camera, None, None, None
        self._ptz_checked = False
        if camera is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            task = loop.create_task(_close_camera(camera))
            task.add_done_callback(_log_close_failure)
        else:
            try:
                asyncio.run(_close_camera(camera))
            except Exception as exc:
                log.debug("Closing ONVIF client transports failed: %s", exc)


def _log_close_failure(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        log.debug("Background close of ONVIF client failed: %s", exc)
