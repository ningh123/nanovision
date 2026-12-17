"""Unit tests for WS-Discovery: probe XML, response parsing, discovery loop.

No network I/O happens: the UDP socket is replaced by a fake class whose
``recvfrom`` replays canned ProbeMatch datagrams.
"""

from __future__ import annotations

import socket
import xml.etree.ElementTree as ET

import pytest

from nanovision.cameras import onvif_discovery as od

MULTICAST_TARGET = ("239.255.255.250", 3702)
BROADCAST_TARGET = ("255.255.255.255", 3702)

# ---------------------------------------------------------------------------
# Canned ProbeMatch payloads (realistic camera variations)
# ---------------------------------------------------------------------------

# Variant A: canonical ONVIF reply, standard prefixes, two XAddrs (with extra
# whitespace/newlines inside XAddrs to exercise normalization), RelatesTo set.
PROBE_MATCH_A = """<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
    xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing"
    xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
  <s:Header>
    <a:MessageID>urn:uuid:resp-a</a:MessageID>
    <a:RelatesTo>urn:uuid:probe-msg-1</a:RelatesTo>
    <a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To>
    <a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</a:Action>
  </s:Header>
  <s:Body>
    <d:ProbeMatches>
      <d:ProbeMatch>
        <a:EndpointReference>
          <a:Address>urn:uuid:12345678-1234-1234-1234-123456789abc</a:Address>
        </a:EndpointReference>
        <d:Types>dn:NetworkVideoTransmitter dn:Device</d:Types>
        <d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/CamA onvif://www.onvif.org/hardware/DS-2CD</d:Scopes>
        <d:XAddrs>
          http://192.168.1.64:2020/onvif/device_service
          http://192.168.1.64:8899/onvif/http_service
        </d:XAddrs>
        <d:MetadataVersion>1</d:MetadataVersion>
      </d:ProbeMatch>
    </d:ProbeMatches>
  </s:Body>
</s:Envelope>
"""

# Variant B: WS-DD 2009 namespaces with odd prefixes, no RelatesTo, no Scopes,
# single XAddr (IPv6-literal host).
PROBE_MATCH_B = """<?xml version="1.0" encoding="UTF-8"?>
<SOAP-ENV:Envelope
    xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"
    xmlns:wsa5="http://www.w3.org/2005/08/addressing"
    xmlns:wsdn9="http://docs.oasis-open.org/ws-dd/ns/discovery/2009/01">
  <SOAP-ENV:Header>
    <wsa5:MessageID>urn:uuid:resp-9</wsa5:MessageID>
    <wsa5:Action>http://docs.oasis-open.org/ws-dd/ns/discovery/2009/01/ProbeMatches</wsa5:Action>
  </SOAP-ENV:Header>
  <SOAP-ENV:Body>
    <wsdn9:ProbeMatches>
      <wsdn9:ProbeMatch>
        <wsa5:EndpointReference>
          <wsa5:Address>urn:uuid:aaaaaaaa-bbbb-cccc-dddd-eeeeffff0000</wsa5:Address>
        </wsa5:EndpointReference>
        <wsdn9:Types>wsdn9:NetworkVideoTransmitter</wsdn9:Types>
        <wsdn9:XAddrs>http://[fe80::1]:5000/onvif/device_service</wsdn9:XAddrs>
        <wsdn9:MetadataVersion>1</wsdn9:MetadataVersion>
      </wsdn9:ProbeMatch>
    </wsdn9:ProbeMatches>
  </SOAP-ENV:Body>
</SOAP-ENV:Envelope>
"""

# Variant C: minimal reply, default (no-prefix) namespace, XAddrs/Scopes and
# message ids all missing -> empty-string fields, still a valid result.
PROBE_MATCH_C = """<Envelope xmlns="http://www.w3.org/2003/05/soap-envelope"
    xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
  <Body>
    <d:ProbeMatches><d:ProbeMatch/></d:ProbeMatches>
  </Body>
</Envelope>
"""

# Variant D: XAddrs without any onvif/device_service hint -> endpoint falls
# back to the first http URL.
PROBE_MATCH_D = """<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"
    xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing"
    xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
  <s:Body>
    <d:ProbeMatches>
      <d:ProbeMatch>
        <a:EndpointReference><a:Address>urn:uuid:device-d</a:Address></a:EndpointReference>
        <d:XAddrs>http://10.0.0.9:8080/media_service http://10.0.0.9:8080/ptz http://10.0.0.9:8080/events</d:XAddrs>
      </d:ProbeMatch>
    </d:ProbeMatches>
  </s:Body>
</s:Envelope>
"""


# ---------------------------------------------------------------------------
# build_probe_xml
# ---------------------------------------------------------------------------


def test_build_probe_xml_contains_probe_types_and_message_id():
    message_id = "3f2a1b9c-8d47-4b6f-9a11-2c5d7e9f0123"
    xml = od.build_probe_xml(message_id)

    # The probe action elements and an empty Types element must be present.
    assert "Probe" in xml
    assert "dn:Types" in xml
    assert "Scopes" in xml
    # WS-Addressing + discovery namespace declarations.
    assert f'xmlns:wsa="{od.WS_ADDRESSING_NS}"' in xml
    assert f'xmlns:dn="{od.WS_DISCOVERY_NS}"' in xml
    # The message id (wrapped as urn:uuid:) appears in the header.
    assert f"urn:uuid:{message_id}" in xml

    # The envelope must be well-formed XML.
    root = ET.fromstring(xml)
    assert root.tag == f"{{{od.SOAP_ENVELOPE_NS}}}Envelope"


def test_build_probe_xml_keeps_existing_uuid_prefix():
    xml = od.build_probe_xml("urn:uuid:abc-def")
    assert "<wsa:MessageID>urn:uuid:abc-def</wsa:MessageID>" in xml


# ---------------------------------------------------------------------------
# parse_probe_response
# ---------------------------------------------------------------------------


def test_parse_probe_response_variant_a():
    parsed = od.parse_probe_response(PROBE_MATCH_A)
    assert parsed is not None
    assert parsed["address"] == "urn:uuid:12345678-1234-1234-1234-123456789abc"
    assert parsed["xaddrs"] == (
        "http://192.168.1.64:2020/onvif/device_service http://192.168.1.64:8899/onvif/http_service"
    )
    assert parsed["scopes"].startswith("onvif://www.onvif.org/type/video_encoder")
    assert parsed["message_id"] == "urn:uuid:probe-msg-1"


def test_parse_probe_response_variant_b():
    parsed = od.parse_probe_response(PROBE_MATCH_B)
    assert parsed is not None
    assert parsed["address"] == "urn:uuid:aaaaaaaa-bbbb-cccc-dddd-eeeeffff0000"
    assert parsed["xaddrs"] == "http://[fe80::1]:5000/onvif/device_service"
    assert parsed["scopes"] == ""  # optional field missing
    # No RelatesTo: falls back to the reply's own MessageID.
    assert parsed["message_id"] == "urn:uuid:resp-9"


def test_parse_probe_response_variant_c_missing_optional_fields():
    parsed = od.parse_probe_response(PROBE_MATCH_C)
    assert parsed is not None
    assert parsed["address"] == ""
    assert parsed["xaddrs"] == ""
    assert parsed["scopes"] == ""
    assert parsed["message_id"] == ""


@pytest.mark.parametrize(
    "garbage",
    [
        "",
        "   ",
        "this is not xml at all",
        "<Envelope><Body><unclosed",
        # Valid XML but no ProbeMatch element.
        "<s:Envelope xmlns:s='http://www.w3.org/2003/05/soap-envelope'><s:Body/></s:Envelope>",
    ],
)
def test_parse_probe_response_garbage_returns_none(garbage):
    assert od.parse_probe_response(garbage) is None


# ---------------------------------------------------------------------------
# discover_onvif with a fake socket (no real network I/O)
# ---------------------------------------------------------------------------


class _FakeSocket:
    """Stand-in for ``socket.socket``; replays queued datagrams, records sends.

    With ``auto_reply`` set, every ``sendto`` immediately queues a ProbeMatch
    reply whose ``RelatesTo`` echoes the sent probe's ``MessageID`` (what a
    compliant device does), enabling via-correlation tests without networking.
    """

    queue: list[tuple[bytes, tuple[str, int]]] = []
    instances: list[_FakeSocket] = []
    fail_send: bool = False
    auto_reply: bool = False

    def __init__(self, *args, **kwargs):
        self.bound = None
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self.timeouts: list[float] = []
        self.setopts: list[tuple] = []
        self.closed = False
        _FakeSocket.instances.append(self)

    def setsockopt(self, *args):
        self.setopts.append(args)

    def bind(self, address):
        self.bound = address

    def settimeout(self, value):
        self.timeouts.append(value)

    def sendto(self, data, address):
        if _FakeSocket.fail_send:
            raise OSError("sendto failed (simulated)")
        self.sent.append((data, address))
        if _FakeSocket.auto_reply:
            message_id = data.decode().split("<wsa:MessageID>")[1].split("</wsa:MessageID>")[0]
            reply = PROBE_MATCH_A.replace("urn:uuid:probe-msg-1", message_id).encode()
            _FakeSocket.queue.append((reply, ("192.168.1.64", 3702)))

    def recvfrom(self, bufsize):
        if _FakeSocket.queue:
            return _FakeSocket.queue.pop(0)
        raise TimeoutError("timed out")

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fake_socket_state():
    _FakeSocket.queue = []
    _FakeSocket.instances = []
    _FakeSocket.fail_send = False
    _FakeSocket.auto_reply = False
    yield


def test_discover_dedupes_and_prefers_device_service_endpoint(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.queue = [
        # Same device answered twice -> must be deduplicated.
        (PROBE_MATCH_A.encode(), ("192.168.1.64", 3702)),
        (PROBE_MATCH_A.encode(), ("192.168.1.64", 3702)),
        (PROBE_MATCH_B.encode(), ("fe80::1", 3702)),
        (PROBE_MATCH_C.encode(), ("192.168.1.70", 3702)),  # no address -> skipped
        (PROBE_MATCH_D.encode(), ("10.0.0.9", 3702)),
    ]

    results = od.discover_onvif(timeout=0.4)

    addresses = [r["address"] for r in results]
    assert len(addresses) == len(set(addresses)), "duplicate devices must be dropped"
    assert set(addresses) == {
        "urn:uuid:12345678-1234-1234-1234-123456789abc",
        "urn:uuid:aaaaaaaa-bbbb-cccc-dddd-eeeeffff0000",
        "urn:uuid:device-d",
    }

    by_address = {r["address"]: r for r in results}
    device_a = by_address["urn:uuid:12345678-1234-1234-1234-123456789abc"]
    assert device_a["endpoint"] == "http://192.168.1.64:2020/onvif/device_service"
    assert device_a["xaddrs"].startswith("http://192.168.1.64:2020/onvif/device_service")
    assert device_a["scopes"] != ""

    # Device D: no onvif/device_service hint -> first http URL wins.
    assert by_address["urn:uuid:device-d"]["endpoint"] == "http://10.0.0.9:8080/media_service"


def test_discover_sends_probe_to_multicast_and_broadcast(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.queue = [(PROBE_MATCH_A.encode(), ("192.168.1.64", 3702))]

    results = od.discover_onvif(timeout=0.3)

    assert len(results) == 1
    sock = _FakeSocket.instances[0]
    targets = {addr for _data, addr in sock.sent}
    assert targets == {MULTICAST_TARGET, BROADCAST_TARGET}
    # The probe payload carries our message id and an empty Types element.
    probe_payload = sock.sent[0][0].decode()
    assert "dn:Types" in probe_payload
    assert sock.bound == ("0.0.0.0", 0)
    # Multicast TTL must be requested (best-effort setsockopt).
    assert (socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, b"\x02") in sock.setopts


def test_discover_returns_empty_when_socket_setup_fails(monkeypatch):
    def broken_socket(*args, **kwargs):
        raise OSError("no network stack (simulated)")

    monkeypatch.setattr(od.socket, "socket", broken_socket)
    assert od.discover_onvif(timeout=0.3) == []


def test_discover_tolerates_send_failures(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.fail_send = True  # multicast + broadcast sends both raise

    # Must not raise; no datagrams arrive, so nothing is discovered.
    assert od.discover_onvif(timeout=0.2) == []


def test_discover_dedupes_identical_datagrams_only(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.queue = [
        (PROBE_MATCH_A.encode(), ("192.168.1.64", 3702)),
        (PROBE_MATCH_A.encode(), ("192.168.1.64", 3702)),
        (PROBE_MATCH_A.encode(), ("192.168.1.64", 3702)),
    ]

    results = od.discover_onvif(timeout=0.2)

    assert len(results) == 1
    assert results[0]["endpoint"] == "http://192.168.1.64:2020/onvif/device_service"
    # Discovery entries expose exactly the five discovery keys (no message_id).
    assert set(results[0]) == {"address", "xaddrs", "scopes", "endpoint", "via"}
    assert results[0]["via"] == "multicast"


# ---------------------------------------------------------------------------
# mode / unicast_targets
# ---------------------------------------------------------------------------


def test_discover_default_mode_is_multicast_only(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.queue = [(PROBE_MATCH_A.encode(), ("192.168.1.64", 3702))]

    results = od.discover_onvif(timeout=0.3)

    assert results[0]["via"] == "multicast"
    sock = _FakeSocket.instances[0]
    assert {addr for _d, addr in sock.sent} == {MULTICAST_TARGET, BROADCAST_TARGET}


def test_discover_unicast_targets_sent_instead_of_multicast(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.auto_reply = True  # echo each probe back with its own MessageID

    results = od.discover_onvif(
        timeout=0.3, mode="unicast", unicast_targets=["127.0.0.1:8899", "[::1]:3702"]
    )

    sock = _FakeSocket.instances[0]
    targets = {addr for _d, addr in sock.sent}
    assert targets == {("127.0.0.1", 8899), ("::1", 3702)}, "unicast mode must not touch multicast"
    assert len(results) == 1, "both targets are the same device: deduplicated"
    # The reply correlates with the unicast probe's MessageID (RelatesTo).
    assert results[0]["via"] == "unicast"
    assert results[0]["endpoint"] == "http://192.168.1.64:2020/onvif/device_service"
    # Both targets received the identical probe payload.
    assert len({payload for payload, _a in sock.sent}) == 1


def test_discover_both_mode_combines_multicast_and_unicast(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    _FakeSocket.queue = []

    od.discover_onvif(timeout=0.3, mode="both", unicast_targets=["10.0.0.5:3702"])

    sock = _FakeSocket.instances[0]
    targets = {addr for _d, addr in sock.sent}
    assert MULTICAST_TARGET in targets
    assert BROADCAST_TARGET in targets
    assert ("10.0.0.5", 3702) in targets


def test_discover_uncorrelated_reply_uses_primary_leg_via(monkeypatch):
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)
    # PROBE_MATCH_A carries RelatesTo urn:uuid:probe-msg-1, which matches
    # neither leg's generated id: attribution falls back to the primary leg.
    _FakeSocket.queue = [(PROBE_MATCH_A.encode(), ("192.168.1.64", 3702))]

    results = od.discover_onvif(timeout=0.3, mode="both", unicast_targets=["10.0.0.5:3702"])

    assert results[0]["via"] == "multicast"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "sideways"}, "invalid discovery mode"),
        ({"mode": "unicast"}, "requires at least one unicast target"),
        (
            {"mode": "multicast", "unicast_targets": ["127.0.0.1:3702"]},
            "require mode 'unicast' or 'both'",
        ),
        ({"mode": "unicast", "unicast_targets": "127.0.0.1:3702"}, "must be a list"),
        ({"mode": "unicast", "unicast_targets": ["h:1"] * 17}, "too many unicast_targets"),
        ({"mode": "unicast", "unicast_targets": ["no-port"]}, "missing host"),
        ({"mode": "unicast", "unicast_targets": ["host:notaport"]}, "port must be an integer"),
        ({"mode": "unicast", "unicast_targets": ["host:0"]}, "out of range"),
        ({"mode": "unicast", "unicast_targets": ["host:70000"]}, "out of range"),
        ({"mode": "unicast", "unicast_targets": [""]}, "empty string"),
        ({"mode": "unicast", "unicast_targets": [":80"]}, "missing host"),
        ({"mode": "unicast", "unicast_targets": [123]}, "expected a 'host:port' string"),
    ],
)
def test_discover_rejects_invalid_mode_and_targets(kwargs, message):
    with pytest.raises(ValueError, match=message):
        od.discover_onvif(timeout=0.1, **kwargs)


def test_parse_unicast_target_accepts_valid_forms():
    assert od.parse_unicast_target("127.0.0.1:8899") == ("127.0.0.1", 8899)
    assert od.parse_unicast_target("[::1]:3702") == ("::1", 3702)
    assert od.parse_unicast_target(" cam.local:5000 ") == ("cam.local", 5000)
    assert od.parse_unicast_target("fe80::1:3702") == ("fe80::1", 3702)  # bare ipv6 best effort


def test_discover_accepts_pre_parsed_target_tuples(monkeypatch):
    """Programmatic callers (server route) may pass (host, port) tuples directly."""
    monkeypatch.setattr(od.socket, "socket", _FakeSocket)

    od.discover_onvif(
        timeout=0.3, mode="unicast", unicast_targets=[("127.0.0.1", 8899), ("::1", 3702)]
    )

    sock = _FakeSocket.instances[0]
    assert {addr for _d, addr in sock.sent} == {("127.0.0.1", 8899), ("::1", 3702)}


@pytest.mark.parametrize(
    "targets",
    [
        [("127.0.0.1", 0)],
        [("127.0.0.1", 70000)],
        [(123, 3702)],
        [("", 3702)],
        [("host", True)],
    ],
)
def test_discover_rejects_invalid_target_tuples(targets):
    with pytest.raises(ValueError):
        od.discover_onvif(timeout=0.1, mode="unicast", unicast_targets=targets)
