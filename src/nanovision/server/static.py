"""Static frontend serving: ``/``, ``/static/*`` mount, SPA fallback catch-all.

Registered LAST in :func:`nanovision.server.app.create_app` so it can never
shadow ``/api`` routes (FastAPI matches routes in registration order).
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from starlette.staticfiles import StaticFiles

from .deps import api_error

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

__all__ = ["WEB_DIR", "mount_static"]


class _NoCacheStaticFiles(StaticFiles):
    """Static files with revalidation so updated JS/CSS is picked up on reload.

    Without Cache-Control, browsers apply heuristic freshness and can keep
    serving old frontend assets after a deployment/restart until a hard
    refresh. ``no-cache`` keeps ETag/Last-Modified revalidation cheap (304).
    """

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


_NO_CACHE = {"Cache-Control": "no-cache"}


def mount_static(app: FastAPI) -> None:
    """Serve the web frontend: index, /static assets, SPA history fallback."""
    web_dir = WEB_DIR
    index_path = web_dir / "index.html"

    @app.get("/", include_in_schema=False)
    async def serve_index():
        if index_path.is_file():
            return FileResponse(index_path, headers=_NO_CACHE)
        return api_error(404, "not_found", "frontend is not installed (web/index.html missing)")

    if web_dir.is_dir():
        app.mount("/static", _NoCacheStaticFiles(directory=str(web_dir), html=False), name="static")
    else:
        log.warning("web assets directory not found: %s", web_dir)

    @app.get("/{path:path}", include_in_schema=False)
    async def spa_fallback(path: str):
        # Unknown API paths must stay JSON errors, never fall through to HTML.
        if path.startswith("api/") or path == "api":
            return api_error(404, "not_found", f"no such API endpoint: /{path}")
        # Path traversal guard.
        candidate = (web_dir / path).resolve()
        try:
            candidate.relative_to(web_dir.resolve())
        except ValueError:
            return api_error(404, "not_found", "invalid path")
        if candidate.is_file():
            return FileResponse(candidate, headers=_NO_CACHE)
        # SPA client routes have no file extension: serve the app shell.
        last_segment = path.rsplit("/", 1)[-1]
        if "." not in last_segment and index_path.is_file():
            return FileResponse(index_path, headers=_NO_CACHE)
        return api_error(404, "not_found", f"not found: /{path}")
