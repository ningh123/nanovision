"""Per-tile WebSocket JPEG stream (``/api/v1/cameras/{id}/stream.ws``)."""

from __future__ import annotations

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
JPEG_RAW = b"\xff\xd8\xff\xe1" + b"\x00" * 16 + b"\xff\xd9"


def _create_camera(client) -> str:
    res = client.post(
        "/api/v1/cameras",
        json={"name": "WS Stream Cam", "source_kind": "synthetic", "source_url": "street"},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def test_stream_ws_sends_annotated_frames(client, state):
    cam_id = _create_camera(client)
    state.stream_hub.update_jpeg(cam_id, JPEG, 123.0)
    with client.websocket_connect(f"/api/v1/cameras/{cam_id}/stream.ws?overlay=1") as ws:
        data = ws.receive_bytes()
        assert data == JPEG


def test_stream_ws_overlay_zero_serves_raw_frames(client, state):
    cam_id = _create_camera(client)
    state.stream_hub.update_raw(cam_id, JPEG_RAW, 124.0)
    with client.websocket_connect(f"/api/v1/cameras/{cam_id}/stream.ws?overlay=0") as ws:
        data = ws.receive_bytes()
        assert data == JPEG_RAW


def test_stream_ws_unknown_camera_closes_with_1008(client):
    from starlette.websockets import WebSocketDisconnect

    with client.websocket_connect("/api/v1/cameras/missing/stream.ws") as ws:
        try:
            ws.receive_bytes()
        except WebSocketDisconnect as exc:
            assert exc.code == 1008
        else:  # pragma: no cover - defensive
            raise AssertionError("expected close 1008 for unknown camera")


def test_stream_ws_requires_token_when_configured(settings):
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from nanovision.config import Settings
    from nanovision.server.app import create_app

    secured = Settings(data_dir=settings.data_dir, api_token="secret-token")
    with TestClient(create_app(secured)) as client:
        res = client.post(
            "/api/v1/cameras",
            json={"name": "Auth Cam", "source_kind": "synthetic", "source_url": "street"},
            headers={"Authorization": "Bearer secret-token"},
        )
        assert res.status_code == 201, res.text
        cam_id = res.json()["id"]

        with client.websocket_connect(f"/api/v1/cameras/{cam_id}/stream.ws") as ws:
            try:
                ws.receive_bytes()
            except WebSocketDisconnect as exc:
                assert exc.code == 1008
            else:  # pragma: no cover - defensive
                raise AssertionError("expected close 1008 without token")

        with client.websocket_connect(
            f"/api/v1/cameras/{cam_id}/stream.ws?token=secret-token"
        ) as ws:
            # Authorized: the connection stays open until cancelled; sending a
            # frame proves the stream is alive.
            client.app.state.nanovision.stream_hub.update_jpeg(cam_id, JPEG, 125.0)
            assert ws.receive_bytes() == JPEG
