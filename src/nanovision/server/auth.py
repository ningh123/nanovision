"""Optional bearer-token authentication.

When ``settings.api_token`` is set, every ``/api/*`` request except
``GET /api/v1/system/ping`` must present the token either as
``Authorization: Bearer <token>`` or as a ``?token=`` query parameter (the
latter keeps MJPEG ``<img>`` tags workable). Websockets accept both forms too.

Comparison is constant-time (``hmac.compare_digest``) so token checks do not
leak timing information.
"""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request

__all__ = ["require_auth", "ws_authorized", "token_matches"]

_PING_PATH = "/api/v1/system/ping"


def _presented_token(authorization: str | None, query_token: str | None) -> str | None:
    """Extract the token from an Authorization header or query parameter."""
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    if query_token:
        return query_token
    return None


def token_matches(presented: str | None, token: str) -> bool:
    """Constant-time token comparison (None never matches)."""
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), token.encode("utf-8"))


def require_auth(settings):
    """Dependency factory enforcing the API token when one is configured.

    Returned dependency is applied router-wide; the ping endpoint is exempt so
    load balancers can health-check without credentials.
    """
    token = settings.api_token

    def dependency(request: Request) -> None:
        if not token:
            return
        if request.url.path.rstrip("/") == _PING_PATH:
            return
        presented = _presented_token(
            request.headers.get("authorization"), request.query_params.get("token")
        )
        if not token_matches(presented, token):
            raise HTTPException(status_code=401, detail="missing or invalid API token")

    return dependency


def ws_authorized(websocket, settings) -> bool:
    """Check a websocket connection's token (header or ``?token=`` query)."""
    token = settings.api_token
    if not token:
        return True
    authorization = None
    for key, value in websocket.headers.items():
        if key.lower() == "authorization":
            authorization = value
            break
    presented = _presented_token(authorization, websocket.query_params.get("token"))
    return token_matches(presented, token)
