"""WebSocket protocol: hello bootstrap, ping/pong (SPEC section 5)."""

from __future__ import annotations

import pytest


def test_hello_bootstrap(client):
    with client.websocket_connect("/api/v1/ws") as ws:
        hello = ws.receive_json()
        assert hello["v"] == 1
        assert hello["type"] == "hello"
        assert "ts" in hello
        assert isinstance(hello["device"], str) and hello["device"]
        assert hello["version"]
        assert isinstance(hello["cameras"], list)
        assert isinstance(hello["rules"], list)
        assert isinstance(hello["events_open"], int)


def test_ping_pong(client):
    with client.websocket_connect("/api/v1/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"


def test_hello_with_camera_and_rule(client):
    """When domain stores exist, hello carries serialized cameras and rules."""
    registry_ready = True
    try:
        import nanovision.cameras.registry  # noqa: F401
        import nanovision.rules.store  # noqa: F401
    except ImportError:
        registry_ready = False
    if not registry_ready:
        pytest.skip("registry/rule store not available yet")

    created = client.post(
        "/api/v1/cameras",
        json={"name": "WS Cam", "source_kind": "synthetic", "source_url": "street"},
    )
    assert created.status_code == 201
    camera_id = created.json()["id"]

    with client.websocket_connect("/api/v1/ws") as ws:
        hello = ws.receive_json()
        assert any(cam["id"] == camera_id for cam in hello["cameras"])
        assert hello["cameras"][0]["name"] == "WS Cam"


def test_subscribe_then_ping(client):
    with client.websocket_connect("/api/v1/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "subscribe", "topics": ["events"]})
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"


def test_subscription_swap_keeps_pump_alive(client):
    """Regression: after a subscribe command the pump must follow the new
    bus subscription (it used to poll a dead subscriber id, which starved
    the client and eventually wedged the event loop)."""
    import threading

    bus = client.app.state.nanovision.bus
    if bus is None:
        pytest.skip("event bus not available")

    with client.websocket_connect("/api/v1/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "subscribe", "topics": ["detections"]})

        received: list[dict] = []

        def reader():
            received.append(ws.receive_json())

        bus.publish_threadsafe({"type": "detections", "camera_id": "cam-1", "tracks": []})
        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        thread.join(timeout=5.0)
        assert thread.is_alive() is False, "pump stopped forwarding after subscribe"
        assert received and received[0]["type"] == "detections"
        assert received[0]["camera_id"] == "cam-1"

        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"


def test_unknown_command_gets_error(client):
    with client.websocket_connect("/api/v1/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type": "dance"})
        reply = ws.receive_json()
        assert reply["type"] == "error"
