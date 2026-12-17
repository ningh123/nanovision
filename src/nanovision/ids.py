"""Identifier helpers.

IDs are lowercase UUIDv7 strings: 48-bit big-endian unix millisecond timestamp
followed by 74 random bits (RFC 9562 layout). They sort by creation time, which
makes database scans and cursor pagination naturally chronological.
"""

from __future__ import annotations

import os
import time
import uuid


def new_id() -> str:
    """Return a new UUIDv7 string."""
    ts_ms = time.time_ns() // 1_000_000
    value = (int(ts_ms) & ((1 << 48) - 1)) << 80
    value |= int.from_bytes(os.urandom(10), "big")
    # Set version (7) and variant (10x) bits per RFC 9562.
    value = (value & ~((0xF << 76) | (0x3 << 62))) | (0x7 << 76) | (0x2 << 62)
    return str(uuid.UUID(int=value))


def short_id(prefix: str) -> str:
    """Return a short readable id like ``cam_1f2e...`` used for logs/tests."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"
