"""Source probe codec detection for H.264 and H.265 files.

Runs ``_probe_capture`` in a subprocess: OpenCV's FFmpeg backend serializes
capture opens process-wide, and other tests in the same pytest process may
leave RTSP capture workers dialing unreachable hosts. A fresh interpreter
mirrors a real ``nanovision serve`` process and keeps this test deterministic.
"""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("cv2")
av = pytest.importorskip("av")


def _make_video(path, codec: str) -> str:
    """Write a tiny 10-frame clip with the given PyAV encoder (libx264 / libx265)."""
    container = av.open(str(path), mode="w", format="mp4")
    try:
        stream = container.add_stream(codec, rate=Fraction(10, 1))
        cc = stream.codec_context
        cc.width, cc.height, cc.pix_fmt = 160, 120, "yuv420p"
        if codec == "libx265":
            cc.options = {"x265-params": "log-level=error"}
        for i in range(10):
            img = np.full((120, 160, 3), (i * 10, 50, 100), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = i
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    finally:
        container.close()
    return str(path)


def _probe_in_subprocess(path: str) -> dict:
    script = (
        "import json, sys; "
        "from nanovision.server.api_cameras import _probe_capture; "
        "print(json.dumps(_probe_capture(sys.argv[1])))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


@pytest.mark.parametrize(("codec", "expected"), [("libx264", "H.264"), ("libx265", "H.265")])
def test_probe_capture_detects_codec(tmp_path, codec, expected):
    path = _make_video(tmp_path / f"{codec}.mp4", codec)

    detail = _probe_in_subprocess(path)

    assert detail["opened"] is True
    assert detail["width"] == 160
    assert detail["height"] == 120
    assert detail["fps"] == pytest.approx(10.0, abs=0.1)
    assert detail["codec"] == expected
