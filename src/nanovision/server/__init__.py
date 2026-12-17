"""NanoVision HTTP/WebSocket server layer (FastAPI app, routers, MJPEG, WS, static frontend)."""

from .app import create_app

__all__ = ["create_app"]
