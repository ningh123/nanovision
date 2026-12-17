"""Per-camera bounded ring buffer of encoded frames.

:class:`FrameRing` keeps the most recent ``fps * seconds`` ``(ts, jpeg_bytes)``
samples in a fixed-capacity deque. It is the pre-event memory for
:class:`~nanovision.media.clips.ClipRecorder`: when a rule event fires, the
recorder dumps the ring tail instead of having kept a full history. Every
operation takes one lock, so the analysis thread can append while a worker
thread dumps for clip assembly.
"""

from __future__ import annotations

import threading
from collections import deque

#: Hard cap on ring size regardless of the fps*seconds product (guard against
#: absurd configurations, e.g. 60 fps * 3600 s).
DEFAULT_MAX_FRAMES = 4096


class FrameRing:
    """Bounded, thread-safe ring of ``(ts_unix, jpeg_bytes)`` frames."""

    def __init__(self, fps: float, seconds: float = 12.0, max_frames: int = DEFAULT_MAX_FRAMES) -> None:
        """Size the ring to hold roughly ``fps * seconds`` frames (min 2)."""
        if fps <= 0 or seconds <= 0:
            raise ValueError("fps and seconds must be positive")
        self._capacity = self.capacity_for(fps, seconds, max_frames)
        self._lock = threading.Lock()
        self._frames: deque[tuple[float, bytes]] = deque(maxlen=self._capacity)

    @staticmethod
    def capacity_for(fps: float, seconds: float, max_frames: int = DEFAULT_MAX_FRAMES) -> int:
        """Shared capacity formula so owners can compare/resize rings cheaply."""
        capacity = int(round(float(fps) * float(seconds)))
        return max(2, min(capacity, int(max_frames)))

    @property
    def capacity(self) -> int:
        """Maximum number of frames retained."""
        return self._capacity

    def append(self, ts: float, jpeg: bytes) -> None:
        """Append one frame; the oldest is dropped once at capacity."""
        with self._lock:
            self._frames.append((float(ts), jpeg))

    def dump(self, since_ts: float | None = None) -> list[tuple[float, bytes]]:
        """Snapshot copy oldest-first; with ``since_ts`` only frames with ``ts >= since_ts``.

        Frames are sorted by timestamp so a capture clock hiccup cannot
        produce a jittery clip; in normal operation appends are already
        monotonic and this is a no-op ordering-wise.
        """
        with self._lock:
            frames = list(self._frames)
        if since_ts is not None:
            cutoff = float(since_ts)
            frames = [(ts, jpeg) for ts, jpeg in frames if ts >= cutoff]
        frames.sort(key=lambda item: item[0])
        return frames

    def span(self) -> float:
        """Seconds covered (newest minus oldest ts); 0.0 while holding < 2 frames."""
        with self._lock:
            if len(self._frames) < 2:
                return 0.0
            return self._frames[-1][0] - self._frames[0][0]

    def clear(self) -> None:
        """Drop every buffered frame."""
        with self._lock:
            self._frames.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)
