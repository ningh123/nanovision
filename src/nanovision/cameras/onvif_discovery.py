"""WS-Discovery for ONVIF devices (pure stdlib, UDP multicast + unicast).

Implements the ONVIF flavour of WS-Discovery: a SOAP ``Probe`` datagram is sent
to the reserved multicast group ``239.255.255.250:3702`` (plus a direct-broadcast
fallback) and compliant devices reply with ``ProbeMatches`` carrying their
endpoint reference, scopes and the service XAddrs (device service URL).

Environments where multicast does not work (camfarm/CI on loopback, locked-down
Wi-Fi) can pass ``unicast_targets`` to probe specific ``host:port`` endpoints
directly instead of - or in addition to - the multicast leg (``mode``).

Design notes:

- Pure standard library only: ``socket`` + ``xml.etree.ElementTree``. No
  zeep/aiohttp dependency so ``python -m nanovision discover`` works on a bare
  install.
- Response parsing is namespace-agnostic. Real cameras use wildly varying
  prefixes (``d``, ``dn``, ``wsdn``, ``SOAP-ENV``, WS-Addressing 2004 vs WS-DD
  2009 URIs, ...) and sometimes omit optional fields, so matching is done on
  local element names rather than on fixed namespaces.
- ``discover_onvif`` never raises on network faults: any failure is logged and
  reported as an empty (or partial) result list. Only invalid ``mode`` /
  ``unicast_targets`` arguments raise ``ValueError`` before any socket work.
"""

from __future__ import annotations

import logging
import socket
import struct
import time
import uuid
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

log = logging.getLogger(__name__)

# WS-Discovery constants (ONVIF Core Spec, section "Discovery").
MULTICAST_ADDR = "239.255.255.250"
MULTICAST_PORT = 3702
BROADCAST_FALLBACK_ADDR = "255.255.255.255"

SOAP_ENVELOPE_NS = "http://www.w3.org/2003/05/soap-envelope"
WS_ADDRESSING_NS = "http://schemas.xmlsoap.org/ws/2004/08/addressing"
WS_DISCOVERY_NS = "http://schemas.xmlsoap.org/ws/2005/04/discovery"

# Poll cadence and probe retransmission interval.
_POLL_SLICE = 0.5  # seconds between socket timeouts
_RESEND_INTERVAL = 1.0  # seconds between probe retransmissions
_TIMEOUT_GRANULARITY = 0.02  # sleep after an immediate timeout (keeps tests/CPU quiet)
_RECV_BUFFER = 64 * 1024


def build_probe_xml(message_id: str) -> str:
    """Build the WS-Discovery Probe SOAP envelope.

    ``message_id`` is wrapped as ``urn:uuid:...`` (a ``urn:uuid:`` prefix the
    caller already supplied is kept as-is). An empty ``dn:Types`` element means
    "match all devices" per WS-Discovery/ONVIF.
    """
    mid = message_id if message_id.startswith("urn:uuid:") else f"urn:uuid:{message_id}"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<s:Envelope xmlns:s="{SOAP_ENVELOPE_NS}"'
        f' xmlns:wsa="{WS_ADDRESSING_NS}"'
        f' xmlns:dn="{WS_DISCOVERY_NS}">'
        "<s:Header>"
        f"<wsa:MessageID>{escape(mid)}</wsa:MessageID>"
        "<wsa:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</wsa:To>"
        "<wsa:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</wsa:Action>"
        "</s:Header>"
        "<s:Body>"
        "<dn:Probe>"
        "<dn:Types/>"
        "<dn:Scopes/>"
        "</dn:Probe>"
        "</s:Body>"
        "</s:Envelope>"
    )


def _local_name(tag: str) -> str:
    """Return the local part of an XML tag (``{uri}Name`` or ``prefix:Name``)."""
    if tag.startswith("{"):
        return tag.rpartition("}")[2]
    return tag.partition(":")[2] if ":" in tag else tag


def _extract_message_id(root: ET.Element) -> str:
    """Correlation id: ``wsa:RelatesTo`` (echoes our probe id) or ``MessageID``."""
    relates_to = ""
    message_id = ""
    for el in root.iter():
        name = _local_name(el.tag)
        if name == "RelatesTo" and not relates_to:
            relates_to = (el.text or "").strip()
        elif name == "MessageID" and not message_id:
            message_id = (el.text or "").strip()
    return relates_to or message_id


def parse_probe_response(xml: str) -> dict | None:
    """Parse a WS-Discovery ProbeMatches reply into a plain dict.

    Returns ``{"address", "xaddrs", "scopes", "message_id"}`` where:

    - ``address``: the ``wsa:EndpointReference/wsa:Address`` value (device UUID).
    - ``xaddrs``: whitespace-normalized string of the space-separated XAddrs
      token list ("" when absent).
    - ``scopes``: raw ``dn:Scopes`` text ("" when absent).
    - ``message_id``: ``RelatesTo`` of the reply when present (our probe's
      ``MessageID``), else the reply's own ``MessageID``, else "".

    Returns ``None`` when the payload is not parseable XML or contains no
    ``ProbeMatch`` element. Missing optional fields yield empty strings.
    """
    if not xml or not xml.strip():
        return None
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return None

    probe_match = None
    for el in root.iter():
        if _local_name(el.tag) == "ProbeMatch":
            probe_match = el
            break
    if probe_match is None:
        return None

    address = ""
    xaddrs = ""
    scopes = ""
    for el in probe_match.iter():
        name = _local_name(el.tag)
        text = (el.text or "").strip()
        if name == "Address" and not address:
            address = text
        elif name == "XAddrs" and not xaddrs:
            # XAddrs carries a space-separated list of service URLs.
            xaddrs = " ".join(text.split())
        elif name == "Scopes" and not scopes:
            scopes = text

    return {
        "address": address,
        "xaddrs": xaddrs,
        "scopes": scopes,
        "message_id": _extract_message_id(root),
    }


def _pick_endpoint(xaddrs: str) -> str:
    """Best-guess device service URL from an XAddrs token list.

    Preference order: an http(s) URL containing ``onvif`` or ending in
    ``device_service``, else the first http(s) URL, else the first token.
    """
    urls = [u for u in xaddrs.split() if u]
    if not urls:
        return ""
    http_urls = [u for u in urls if u.lower().startswith(("http://", "https://"))]
    candidates = http_urls or urls
    for url in candidates:
        lowered = url.lower()
        if "onvif" in lowered or lowered.rstrip("/").endswith("device_service"):
            return url
    return candidates[0]


#: Modes accepted by :func:`discover_onvif` (and ``POST /onvif/discover``).
DISCOVERY_MODES = ("multicast", "unicast", "both")

#: Upper bound on ``unicast_targets`` (keeps one UDP round small and the API
#: predictable when a caller passes a scanned subnet by mistake).
MAX_UNICAST_TARGETS = 16


def parse_unicast_target(target: str) -> tuple[str, int]:
    """Parse a ``host:port`` unicast discovery target into ``(host, port)``.

    Accepts ``host:port`` and bracketed IPv6 literals (``[::1]:3702``; a bare
    ``fe80::1:3702`` would be ambiguous, so brackets are required for IPv6).
    Raises :class:`ValueError` on anything that is not a valid host:port pair.
    """
    if not isinstance(target, str):
        raise ValueError(f"invalid unicast target {target!r}: expected a 'host:port' string")
    text = target.strip()
    if not text:
        raise ValueError("invalid unicast target: empty string")
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        port_text = rest[1:] if rest.startswith(":") else ""
    else:
        host, sep, port_text = text.rpartition(":")
        if not sep:
            host, port_text = "", text
    host = host.strip().strip("[]").strip()
    if not host:
        raise ValueError(f"invalid unicast target {target!r}: missing host")
    try:
        port = int(port_text)
    except ValueError:
        raise ValueError(f"invalid unicast target {target!r}: port must be an integer") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid unicast target {target!r}: port {port} out of range (1-65535)")
    return host, port


def _open_socket() -> socket.socket:
    """Create the discovery UDP socket bound to an ephemeral local port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Every option below is best effort: SO_REUSEPORT/SO_BROADCAST may be
    # unavailable or restricted on some platforms.
    for option in (
        (socket.SOL_SOCKET, socket.SO_REUSEADDR, 1),
        (socket.SOL_SOCKET, socket.SO_REUSEPORT, 1),
        (socket.SOL_SOCKET, socket.SO_BROADCAST, 1),
    ):
        try:
            sock.setsockopt(*option)
        except OSError:
            pass
    try:
        # Multicast TTL 2 keeps probes inside the local network segment.
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, struct.pack("B", 2))
    except OSError:
        pass
    sock.bind(("0.0.0.0", 0))
    return sock


def _send_probe(sock: socket.socket, payload: str, targets: list[tuple[str, int]]) -> None:
    """Send the probe datagram to every target address.

    Some interfaces/stacks refuse multicast sends (missing route, restricted
    network), so failures on a single target are tolerated.
    """
    data = payload.encode("utf-8")
    for target in targets:
        try:
            sock.sendto(data, target)
        except OSError as exc:
            log.debug("ONVIF probe send to %s:%d failed: %s", target[0], target[1], exc)


def discover_onvif(
    timeout: float = 3.0,
    mode: str = "multicast",
    unicast_targets: list[str] | None = None,
) -> list[dict]:
    """Probe the local network for ONVIF devices.

    Sends WS-Discovery Probe datagrams and collects unique ProbeMatch replies
    until ``timeout`` elapses. Devices reply to the socket's ephemeral source
    port, so no fixed port is needed.

    Args:
        timeout: how long to listen for replies (seconds).
        mode: ``"multicast"`` (default: the multicast group plus a
            direct-broadcast fallback), ``"unicast"`` (probe only the
            ``unicast_targets``) or ``"both"`` (multicast leg **and** unicast
            targets). Required for camfarm/CI environments where UDP multicast
            on loopback is unavailable.
        unicast_targets: up to :data:`MAX_UNICAST_TARGETS` targets probed
            directly — ``"host:port"`` strings (see :func:`parse_unicast_target`)
            or pre-parsed ``(host, port)`` tuples. Required (non-empty) for
            ``mode="unicast"``; rejected together with ``mode="multicast"`` —
            use ``"both"`` to combine the legs.

    Returns a list of ``{"address", "xaddrs", "scopes", "endpoint", "via"}``
    dicts, deduplicated by device address. ``endpoint`` is the best-guess
    device service URL (see ``_pick_endpoint``); ``via`` is ``"multicast"`` or
    ``"unicast"`` depending on which leg the reply answered (correlated by the
    probe ``MessageID`` echoed in ``RelatesTo``; replies without correlation
    are attributed to the run's primary leg). Network errors are logged and
    never raised: a failed discovery returns ``[]``. ``ValueError`` is raised
    for invalid ``mode``/``unicast_targets`` before any socket work.
    """
    if mode not in DISCOVERY_MODES:
        raise ValueError(
            f"invalid discovery mode: {mode!r} (expected one of {', '.join(DISCOVERY_MODES)})"
        )
    targets: list[tuple[str, int]] = []
    if unicast_targets is not None:
        if not isinstance(unicast_targets, (list, tuple)):
            raise ValueError(
                "unicast_targets must be a list of 'host:port' strings or (host, port) tuples"
            )
        if len(unicast_targets) > MAX_UNICAST_TARGETS:
            raise ValueError(
                f"too many unicast_targets: {len(unicast_targets)} (max {MAX_UNICAST_TARGETS})"
            )
        for target in unicast_targets:
            if isinstance(target, tuple):
                host, port = target
                if not isinstance(host, str) or not host.strip():
                    raise ValueError(f"invalid unicast target {target!r}: host must be a string")
                if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                    raise ValueError(
                        f"invalid unicast target {target!r}: port out of range (1-65535)"
                    )
                targets.append((host.strip(), int(port)))
            else:
                targets.append(parse_unicast_target(target))
    if targets and mode == "multicast":
        raise ValueError("unicast_targets require mode 'unicast' or 'both'")
    if mode == "unicast" and not targets:
        raise ValueError("mode 'unicast' requires at least one unicast target")

    multicast_targets = [
        (MULTICAST_ADDR, MULTICAST_PORT),
        (BROADCAST_FALLBACK_ADDR, MULTICAST_PORT),
    ]
    # One MessageID per leg lets replies be attributed via RelatesTo.
    multicast_id = f"urn:uuid:{uuid.uuid4()}"
    unicast_id = f"urn:uuid:{uuid.uuid4()}"
    multicast_probe = build_probe_xml(multicast_id)
    unicast_probe = build_probe_xml(unicast_id)
    via_by_message_id = {multicast_id: "multicast", unicast_id: "unicast"}

    try:
        sock = _open_socket()
    except OSError as exc:
        log.warning("ONVIF discovery unavailable (socket setup failed): %s", exc)
        return []

    responses: dict[str, dict] = {}
    default_via = "multicast" if mode in ("multicast", "both") else "unicast"
    deadline = time.monotonic() + max(float(timeout), 0.1)
    last_send = time.monotonic()

    def _send_all() -> None:
        if mode in ("multicast", "both"):
            _send_probe(sock, multicast_probe, multicast_targets)
        if mode in ("unicast", "both"):
            _send_probe(sock, unicast_probe, targets)

    try:
        _send_all()
        while True:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                break
            if now - last_send >= _RESEND_INTERVAL:
                _send_all()
                last_send = now
            sock.settimeout(min(remaining, _POLL_SLICE))
            try:
                data, _addr = sock.recvfrom(_RECV_BUFFER)
            except TimeoutError:
                # recvfrom raised immediately (non-blocking fd / replayed
                # sockets); keep the poll loop from spinning.
                time.sleep(_TIMEOUT_GRANULARITY)
                continue
            except OSError as exc:
                log.debug("ONVIF discovery receive stopped: %s", exc)
                break

            parsed = parse_probe_response(data.decode("utf-8", errors="replace"))
            if not parsed or not parsed["address"]:
                continue
            address = parsed["address"]
            if address in responses:
                continue
            responses[address] = {
                "address": address,
                "xaddrs": parsed["xaddrs"],
                "scopes": parsed["scopes"],
                "endpoint": _pick_endpoint(parsed["xaddrs"]),
                "via": via_by_message_id.get(parsed["message_id"], default_via),
            }
    except Exception as exc:  # pragma: no cover - defensive, never raise
        log.warning("ONVIF discovery failed: %s", exc)
    finally:
        try:
            sock.close()
        except OSError:
            pass

    return list(responses.values())
