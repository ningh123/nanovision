"""Rule action dispatch: banner, snapshot evidence, webhook, log.

``ActionRunner.execute`` is fully synchronous (worker threads, engine ticks);
``execute_async`` is the awaited variant for asyncio callers. Both return a
delivery report per action::

    {"action_type": str, "index": int,
     "state": "succeeded" | "failed" | "skipped", "detail": str}

Webhook SSRF guard: before any connection attempt, target hosts are resolved
(via the injectable ``resolver``, default ``socket.getaddrinfo``) and refused
when any returned address is loopback / private / link-local / unspecified
(IPv4-mapped IPv6 literals are unwrapped first) unless ``config.allow_private``
is set. Unresolvable hosts fail closed. Requests are sent with
``follow_redirects=False`` so a public-looking target cannot bounce the client
onto an internal address. HMAC signatures are computed over the exact bytes
placed on the wire (``content=canonical_json(...)`` on both the injected and
the real httpx path).

Residual risk (documented, accepted for v1): the guard resolves DNS once, and
the actual TCP connect re-resolves independently, so a DNS-rebinding attacker
controlling the authoritative nameserver can still return a public address
during the guard and a private address milliseconds later (TOCTOU). Mixed
A-record responses (public + private in one answer) ARE caught — every
returned address is checked and any private hit refuses. Full mitigation
requires pinning the connection to the guarded IP (custom transport or
SO_BINDTODEVICE-style plumbing) or running webhooks through an egress proxy;
use ``allow_private`` only for already-trusted networks and prefer an egress
allow-list in hostile environments.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import socket
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from ..config import Settings
from ..models import Camera, Event, Rule, RuleAction

log = logging.getLogger(__name__)

#: Evidence path relative to the data dir (mirrors Settings.evidence_dir).
EVIDENCE_REL_DIR = Path("snapshots") / "evidence"

_WEBHOOK_TIMEOUT_DEFAULT = 10.0
#: Hard clamp for the per-action ``timeout_seconds`` knob. Actions and clip
#: assembly share one small executor; an unbounded (or negative/NaN) timeout
#: would let two unreachable webhooks silently starve clip recording.
_WEBHOOK_TIMEOUT_MIN = 0.5
_WEBHOOK_TIMEOUT_MAX = 30.0


def _clamp_webhook_timeout(raw: Any) -> float:
    """Coerce ``timeout_seconds`` into ``[0.5, 30]`` seconds (NaN/non-numeric -> default)."""
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return _WEBHOOK_TIMEOUT_DEFAULT
    if not math.isfinite(timeout) or timeout <= 0:
        return _WEBHOOK_TIMEOUT_DEFAULT
    return min(max(timeout, _WEBHOOK_TIMEOUT_MIN), _WEBHOOK_TIMEOUT_MAX)


class WebhookBlocked(Exception):
    """Raised when a webhook target fails the SSRF guard."""


def default_resolver(host: str) -> list[str]:
    """Resolve ``host`` to a list of IP-address strings (empty when unresolvable).

    This is the SSRF guard's default DNS lookup; tests inject their own
    ``resolver`` callable into :class:`ActionRunner` to simulate resolution
    outcomes (rebinding, failures) without touching the network.
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return []
    addresses: list[str] = []
    for info in infos:
        try:
            addresses.append(str(ipaddress.ip_address(info[4][0])))
        except ValueError:
            continue
    return addresses


def canonical_json(payload: Any) -> bytes:
    """Serialize webhook bodies exactly like httpx's ``json=`` encoding."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _report(action_type: str, index: int, state: str, detail: str) -> dict[str, Any]:
    """Build one delivery-report entry."""
    return {"action_type": action_type, "index": index, "state": state, "detail": detail}


class ActionRunner:
    """Executes the actions attached to a rule when one of its events fires."""

    def __init__(
        self,
        settings: Settings,
        http_post: Callable[..., Any] | None = None,
        resolver: Callable[[str], list[str]] | None = None,
    ) -> None:
        """``http_post`` is an injectable async callable used instead of a real
        ``httpx.AsyncClient``; it is called as
        ``http_post(url, *, content=..., headers=..., timeout=...)`` and must
        return an object with a ``status_code`` attribute (tests).

        ``resolver`` is an injectable sync ``host -> [ip, ...]`` callable used
        by the SSRF guard instead of ``socket.getaddrinfo`` (tests: simulated
        DNS rebinding / unresolvable hosts without network access).
        """
        self.settings = settings
        self._http_post = http_post
        self._resolver = resolver or default_resolver
        # Server-level master switch: a rule action may opt into private
        # addresses only when the deployment allows it at all (otherwise any
        # rule author could bypass the SSRF guard per-action).
        self._allow_private = bool(getattr(settings, "allow_private_webhooks", False))

    # -- public entry points ---------------------------------------------------

    def execute(
        self,
        event: Event,
        camera: Camera,
        rule: Rule,
        frame_provider: Callable[[str], bytes | None] | None,
    ) -> list[dict[str, Any]]:
        """Run every action synchronously; safe from worker threads."""
        reports: list[dict[str, Any]] = []
        for index, action in enumerate(rule.actions):
            try:
                if action.type == "webhook":
                    reports.append(self._webhook_sync(action, index, event, camera, rule))
                else:
                    reports.append(
                        self._dispatch(action, index, event, camera, rule, frame_provider)
                    )
            except WebhookBlocked as exc:
                reports.append(_report("webhook", index, "failed", str(exc)))
            except Exception as exc:  # one broken action never kills the rest
                log.warning(
                    "action %s #%d for event %s failed: %s",
                    action.type,
                    index,
                    event.id,
                    exc,
                )
                reports.append(
                    _report(action.type, index, "failed", f"{type(exc).__name__}: {exc}")
                )
        return reports

    async def execute_async(
        self,
        event: Event,
        camera: Camera,
        rule: Rule,
        frame_provider: Callable[[str], bytes | None] | None,
    ) -> list[dict[str, Any]]:
        """Awaited variant for asyncio callers (webhooks via the injected client)."""
        reports: list[dict[str, Any]] = []
        for index, action in enumerate(rule.actions):
            try:
                if action.type == "webhook":
                    reports.append(await self._webhook_async(action, index, event, camera, rule))
                else:
                    reports.append(
                        self._dispatch(action, index, event, camera, rule, frame_provider)
                    )
            except WebhookBlocked as exc:
                reports.append(_report("webhook", index, "failed", str(exc)))
            except Exception as exc:
                log.warning(
                    "action %s #%d for event %s failed: %s",
                    action.type,
                    index,
                    event.id,
                    exc,
                )
                reports.append(
                    _report(action.type, index, "failed", f"{type(exc).__name__}: {exc}")
                )
        return reports

    # -- individual actions ------------------------------------------------------

    def _dispatch(
        self,
        action: RuleAction,
        index: int,
        event: Event,
        camera: Camera,
        rule: Rule,
        frame_provider: Callable[[str], bytes | None] | None,
    ) -> dict[str, Any]:
        """Handle the non-webhook actions (banner, snapshot, log)."""
        if action.type == "banner":
            # Banners are rendered by the web client from the WS push.
            return _report("banner", index, "skipped", "client-side")
        if action.type == "snapshot":
            return self._snapshot(action, index, event, camera, frame_provider)
        if action.type == "log":
            log.info(
                "event %s [%s/%s] rule=%r camera=%r: %s",
                event.id,
                event.severity,
                event.state,
                rule.name,
                event.camera_name or event.camera_id,
                event.title,
            )
            return _report("log", index, "succeeded", "logged")
        return _report(action.type, index, "failed", f"unknown action type: {action.type!r}")

    def _snapshot(
        self,
        action: RuleAction,
        index: int,
        event: Event,
        camera: Camera,
        frame_provider: Callable[[str], bytes | None] | None,
    ) -> dict[str, Any]:
        """Write the latest raw JPEG as evidence, atomically."""
        jpeg = frame_provider(camera.id) if frame_provider is not None else None
        if not jpeg:
            return _report("snapshot", index, "skipped", "no frame available")
        evidence_dir = self.settings.evidence_dir
        evidence_dir.mkdir(parents=True, exist_ok=True)
        relative_path = str(EVIDENCE_REL_DIR / f"{event.id}-{index}.jpg")
        final_path = self.settings.data_dir / relative_path
        handle, tmp_name = tempfile.mkstemp(
            dir=str(evidence_dir), prefix=f".{final_path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(handle, "wb") as fh:
                fh.write(jpeg)
            os.replace(tmp_name, final_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        # Visible to the caller so the engine/store can persist the path.
        event.snapshot_path = relative_path
        return _report("snapshot", index, "succeeded", f"saved {relative_path} ({len(jpeg)} bytes)")

    # -- webhook -----------------------------------------------------------------

    def _webhook_request(
        self, action: RuleAction, event: Event, camera: Camera, rule: Rule
    ) -> tuple[str, bytes, dict[str, str], float]:
        """Build the webhook request. Raises ``WebhookBlocked`` on SSRF refusal."""
        config = action.config or {}
        url = str(config.get("url") or "")
        if not url:
            raise ValueError("webhook url missing")
        allow_private = bool(config.get("allow_private", False)) and self._allow_private
        reason = self._guard_url(url, allow_private)
        if reason:
            raise WebhookBlocked(reason)

        payload = {
            "schema_version": 1,
            "event": event.to_api(),
            "camera": {"id": camera.id, "name": camera.name},
            "rule": {"id": rule.id, "name": rule.name, "type": rule.type},
        }
        body = canonical_json(payload)

        headers = {str(k): str(v) for k, v in (config.get("headers") or {}).items()}
        headers.setdefault("Content-Type", "application/json")
        secret = config.get("secret")
        if secret:
            digest = hmac.new(str(secret).encode("utf-8"), body, hashlib.sha256).hexdigest()
            headers["X-NV-Signature"] = f"sha256={digest}"

        timeout = _clamp_webhook_timeout(config.get("timeout_seconds"))
        return url, body, headers, timeout

    def _webhook_sync(
        self, action: RuleAction, index: int, event: Event, camera: Camera, rule: Rule
    ) -> dict[str, Any]:
        """Webhook via a real ``httpx.Client`` (sync path)."""
        url, body, headers, timeout = self._webhook_request(action, event, camera, rule)
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            response = client.post(url, content=body, headers=headers)
        return self._webhook_report(index, response.status_code)

    async def _webhook_async(
        self, action: RuleAction, index: int, event: Event, camera: Camera, rule: Rule
    ) -> dict[str, Any]:
        """Webhook via the injected client or a real ``httpx.AsyncClient``.

        URL guarding (DNS resolution) runs in a worker thread to keep the loop
        responsive. Both paths place the exact canonical bytes on the wire
        (``content=body``), so the HMAC signature always covers the payload.
        """
        url, body, headers, timeout = await asyncio.to_thread(
            self._webhook_request, action, event, camera, rule
        )
        if self._http_post is not None:
            response = await self._http_post(url, content=body, headers=headers, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
                response = await client.post(url, content=body, headers=headers)
        return self._webhook_report(index, response.status_code)

    @staticmethod
    def _webhook_report(index: int, status_code: int) -> dict[str, Any]:
        """Turn an HTTP status into a delivery report."""
        if 200 <= status_code < 300:
            return _report("webhook", index, "succeeded", f"HTTP {status_code}")
        return _report("webhook", index, "failed", f"HTTP {status_code}")

    def _guard_url(self, url: str, allow_private: bool) -> str | None:
        """SSRF guard: return None when acceptable, else a reason string.

        Literal IP hosts are checked directly; hostnames are resolved via the
        injectable ``resolver`` (default ``socket.getaddrinfo``) and EVERY
        returned address is checked, so a mixed public+private answer is
        refused. Unresolvable hosts are refused (fail closed). Note the guard
        runs once per request; the TCP connect re-resolves independently
        (see the TOCTOU note in the module docstring).
        """
        try:
            parsed = urlparse(url)
        except ValueError:
            return "blocked: unparseable webhook url"
        if parsed.scheme not in ("http", "https"):
            return "blocked: only http/https webhook urls are allowed"
        host = parsed.hostname
        if not host:
            return "blocked: webhook url has no host"
        if allow_private:
            return None

        try:
            candidates = [ipaddress.ip_address(host)]
        except ValueError:
            candidates = []
            for address in self._resolver(host):
                try:
                    candidates.append(ipaddress.ip_address(address))
                except ValueError:
                    continue
        if not candidates:
            return f"blocked: host {host!r} did not resolve"
        for ip in candidates:
            # Unwrap IPv4-mapped IPv6 (::ffff:10.0.0.5): the bare IPv6 flags
            # would let private v4 ranges slip through un-flagged.
            mapped = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) else None
            effective = mapped if mapped is not None else ip
            if (
                effective.is_loopback
                or effective.is_private
                or effective.is_link_local
                or effective.is_unspecified
            ):
                return f"blocked: {host} resolves to non-public address {effective}"
        return None
