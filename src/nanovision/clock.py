"""Time helpers. All timestamps crossing module boundaries are UTC."""

from __future__ import annotations

import time
from datetime import UTC, datetime


def utcnow() -> datetime:
    """Current UTC time as an aware datetime."""
    return datetime.now(UTC)


def now_unix() -> float:
    """Current time as a unix timestamp (seconds, fractional)."""
    return time.time()


def iso(dt: datetime | None = None) -> str:
    """Format as RFC 3339 UTC with millisecond precision, e.g. ``2026-12-14T02:39:20.123Z``."""
    if dt is None:
        dt = utcnow()
    dt = dt.astimezone(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def parse_iso(value: str) -> datetime:
    """Parse an RFC 3339 timestamp into an aware UTC datetime."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)
