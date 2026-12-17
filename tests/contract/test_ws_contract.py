"""WebSocket contract tests for ``/api/v1/ws``.

Pins the served protocol to ``docs/API.md`` and ``docs/SPEC.md`` section 5:
the ``hello`` bootstrap envelope, ``ping``/``pong``, silent
``subscribe``/``unsubscribe`` handling, ``event.created`` delivery through the
bus, per-camera coalescing of ``camera.status`` and the token auth gate.
"""

from __future__ import annotations

import importlib
import os
import re
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _require_modules(*names: str) -> None:
    """Skip the whole module when a domain module is missing or broken."""
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules(
    "nanovision.cameras.registry",
    "nanovision.rules.store",
    "nanovision.events.store",
    "nanovision.events.bus",
)

from nanovision.clock import iso  # noqa: E402
from nanovision.models import Event  # noqa: E402

API = "/api/v1"

#: RFC 3339 UTC with millisecond precision, e.g. ``2026-12-14T02:39:20.123Z``.
RFC3339_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

CAMERA_KEYS = {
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
    "revision",
    "created_at",
    "updated_at",
}


# ---------------------------------------------------------------------------
# Fixtures (mirrors tests/api/conftest.py: hermetic per-test data dir)
# ---------------------------------------------------------------------------


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Hermetic Settings rooted in a per-test temp directory."""
    for var in list(os.environ):
        if var.startswith("NV_"):
            monkeypatch.delenv(var, raising=False)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    from nanovision.config import Settings

    return Settings(data_dir=data_dir)


@pytest.fixture()
def app(settings):
    from nanovision.server.app import create_app

    return create_app(settings)


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def state(client):
    """The AppState built by the lifespan (registry/stores/bus/engine)."""
    return client.app.state.nanovision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Recorder:
    """Collect incoming WebSocket messages on a background reader thread.

    The analysis engine may interleave ``camera.status``/``detections``
    messages with the ones a test waits for; the recorder buffers everything
    so assertions can filter by predicate instead of relying on ordering.
    """

    def __init__(self, ws) -> None:
        self._ws = ws
        self._stop = threading.Event()
        self.messages: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.messages.append(self._ws.receive_json())
            except Exception:
                return  # socket closed

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def all_of(self, predicate) -> list[dict]:
        """Messages received so far matching ``predicate``."""
        return [m for m in list(self.messages) if predicate(m)]

    def wait_for(self, predicate, timeout: float = 2.0):
        """Block until a matching message arrives (or None after ``timeout``)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            matches = self.all_of(predicate)
            if matches:
                return matches[0]
            time.sleep(0.02)
        return None


def _sync(ws) -> None:
    """Round-trip a ping so previously sent client commands are processed."""
    ws.send_json({"type": "ping"})
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        reply = ws.receive_json()
        if reply.get("type") == "pong":
            return
    pytest.fail("no pong within 2s")


def _camera_status(camera_id: str, seq: int) -> dict:
    """Build a bus-style camera.status message (same shape the engine emits)."""
    return {
        "v": 1,
        "type": "camera.status",
        "ts": iso(),
        "camera": {"id": camera_id, "status_seq": seq},
    }


# ---------------------------------------------------------------------------
# hello bootstrap
# ---------------------------------------------------------------------------


def test_hello_contract(client):
    with client.websocket_connect(f"{API}/ws") as ws:
        hello = ws.receive_json()
    assert hello["v"] == 1
    assert hello["type"] == "hello"
    assert RFC3339_RE.match(hello["ts"]), f"hello ts not RFC 3339: {hello['ts']!r}"
    assert isinstance(hello["version"], str) and hello["version"]
    assert isinstance(hello["device"], str) and hello["device"]
    assert isinstance(hello["cameras"], list)
    assert isinstance(hello["rules"], list)
    assert isinstance(hello["events_open"], int) and hello["events_open"] == 0


def test_hello_carries_serialized_cameras_and_rules(client):
    """hello items use the same serialized shapes as the REST endpoints."""
    created = client.post(
        f"{API}/cameras",
        json={"name": "WS Cam", "source_kind": "synthetic", "source_url": "lobby"},
    )
    assert created.status_code == 201
    camera = created.json()
    rule = client.post(
        f"{API}/rules",
        json={
            "name": "WS rule",
            "type": "intrusion",
            "camera_id": camera["id"],
            "zones": [
                {"name": "Z", "kind": "rectangle", "points": [{"x": 0.1, "y": 0.1}, {"x": 0.4, "y": 0.4}]}
            ],
        },
    ).json()

    with client.websocket_connect(f"{API}/ws") as ws:
        hello = ws.receive_json()
    assert [c["id"] for c in hello["cameras"]] == [camera["id"]]
    assert CAMERA_KEYS <= set(hello["cameras"][0]), "hello camera lacks the REST serialized shape"
    assert [r["id"] for r in hello["rules"]] == [rule["id"]]


# ---------------------------------------------------------------------------
# Client commands: ping, subscribe, unsubscribe, unknown types
# ---------------------------------------------------------------------------


def test_ping_pong_contract(client):
    with client.websocket_connect(f"{API}/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
    assert pong["v"] == 1
    assert pong["type"] == "pong"
    assert RFC3339_RE.match(pong["ts"])


def test_subscribe_unsubscribe_are_silent(client):
    """subscribe/unsubscribe send no reply of their own (effects only)."""
    with client.websocket_connect(f"{API}/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "subscribe", "topics": ["events", "cameras", "detections"]})
        ws.send_json({"type": "unsubscribe"})
        # the very next server message must be the pong for the ping that
        # follows: nothing was emitted for subscribe/unsubscribe themselves.
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_subscribe_with_unknown_topics_still_silent(client):
    """Unknown topic names are ignored (no reply, no error)."""
    with client.websocket_connect(f"{API}/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "subscribe", "topics": ["events", "holograms"]})
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_unknown_client_type_gets_error_reply(client):
    with client.websocket_connect(f"{API}/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "dance"})
        reply = ws.receive_json()
    assert reply["v"] == 1
    assert reply["type"] == "error"
    assert isinstance(reply.get("message"), str)


# ---------------------------------------------------------------------------
# Bus delivery: event.created and coalescing
# ---------------------------------------------------------------------------


def test_event_created_reaches_subscribed_client(client, state):
    """A persisted event, published as ``event.created`` by the engine path,
    reaches connected clients verbatim (the alarm-banner trigger)."""

    with client.websocket_connect(f"{API}/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        recorder = _Recorder(ws)
        recorder.start()
        # Create the event row while the connection is up. The event store is
        # deliberately silent; the analysis engine publishes event.created
        # right after persisting - reproduce exactly that path.
        event = state.event_store.create(
            Event(
                kind="rule",
                type="intrusion",
                severity="critical",
                state="open",
                title="WS contract alarm",
                camera_id="ws-cam",
                camera_name="WS Cam",
                rule_id="rule_ws",
                rule_name="WS rule",
            )
        )
        state.bus.publish_threadsafe(
            {"v": 1, "type": "event.created", "ts": iso(), "event": event.to_api()}
        )
        message = recorder.wait_for(
            lambda m: m.get("type") == "event.created", timeout=3.0
        )
        recorder.stop()

    assert message is not None, "event.created never reached the client"
    assert message["v"] == 1
    assert RFC3339_RE.match(message["ts"])
    assert message["event"]["id"] == event.id
    assert message["event"]["title"] == "WS contract alarm"
    assert message["event"]["severity"] == "critical"


def test_camera_status_coalescing(client, state):
    """Five camera.status bursts for one camera deliver exactly one message
    (the newest) within 2s: coalescable messages collapse per camera."""
    camera_id = "contract-coalesce-cam"

    with client.websocket_connect(f"{API}/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        # subscribe to the cameras topic only, then round-trip a ping so the
        # subscription is guaranteed applied before publishing.
        ws.send_json({"type": "subscribe", "topics": ["cameras"]})
        _sync(ws)

        recorder = _Recorder(ws)
        recorder.start()
        for seq in range(5):
            state.bus.publish_threadsafe(_camera_status(camera_id, seq))

        first = recorder.wait_for(
            lambda m: m.get("type") == "camera.status"
            and isinstance(m.get("camera"), dict)
            and m["camera"].get("id") == camera_id,
            timeout=2.0,
        )
        assert first is not None, "camera.status never reached the client"
        # let any stragglers arrive before counting
        time.sleep(0.5)
        received = recorder.all_of(
            lambda m: m.get("type") == "camera.status"
            and isinstance(m.get("camera"), dict)
            and m["camera"].get("id") == camera_id
        )
        recorder.stop()

    assert len(received) == 1, f"expected 1 coalesced message, got {len(received)}"
    assert received[0]["camera"]["status_seq"] == 4, "client did not receive the newest message"


# ---------------------------------------------------------------------------
# Auth gate
# ---------------------------------------------------------------------------


def test_ws_unauthorized_connection_closed_1008(tmp_path, monkeypatch):
    """Without a token (when one is configured) the socket closes with 1008."""
    for var in list(os.environ):
        if var.startswith("NV_"):
            monkeypatch.delenv(var, raising=False)
    data_dir = tmp_path / "ws-auth-data"
    monkeypatch.setenv("NV_DATA_DIR", str(data_dir))
    from fastapi.testclient import TestClient
    from fastapi.websockets import WebSocketDisconnect

    from nanovision.config import Settings
    from nanovision.server.app import create_app

    app = create_app(Settings(data_dir=data_dir, api_token="contract-token"))
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as excinfo:
            with client.websocket_connect(f"{API}/ws") as ws:
                ws.receive_json()
        assert excinfo.value.code == 1008

        # the ?token= query form keeps <img>/browser clients workable
        with client.websocket_connect(f"{API}/ws?token=contract-token") as ws:
            assert ws.receive_json()["type"] == "hello"

        # header form works too
        with client.websocket_connect(
            f"{API}/ws", headers={"Authorization": "Bearer contract-token"}
        ) as ws:
            assert ws.receive_json()["type"] == "hello"
