"""Unit tests for the looped video-file frame source."""

import time

import cv2
import numpy as np
import pytest

from helpers.sources import FileSource
from nanovision.cameras.source import SourceError

WIDTH, HEIGHT, FPS, N_FRAMES = 160, 120, 30.0, 20


@pytest.fixture
def video_path(tmp_path):
    """A tiny MJPG .avi with 20 distinct frames."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for i in range(N_FRAMES):
        img = np.full((HEIGHT, WIDTH, 3), (i * 10 % 255, 60, 30), dtype=np.uint8)
        # Moving square so consecutive frames differ.
        x = int(i * 5) % (WIDTH - 20)
        cv2.rectangle(img, (x, 40), (x + 15, 60), (255, 255, 255), -1)
        writer.write(img)
    writer.release()
    return path


def test_missing_file_raises_at_open(tmp_path) -> None:
    src = FileSource(str(tmp_path / "nope.avi"))
    with pytest.raises(SourceError, match="not found"):
        src.open()


def test_read_requires_open(video_path) -> None:
    src = FileSource(str(video_path))
    with pytest.raises(SourceError, match="not open"):
        src.read()
    src.open()
    assert src.is_open()
    src.close()
    assert not src.is_open()
    with pytest.raises(SourceError, match="not open"):
        src.read()


def test_file_source_loops_and_seq_monotonic(video_path) -> None:
    src = FileSource(str(video_path), target_fps=FPS)
    src.open()
    try:
        frames = []
        for _ in range(25):  # more than the 20-frame file: must wrap
            frames.append(src.read())
        assert all(f is not None for f in frames)
        seqs = [f.seq for f in frames]
        assert seqs == list(range(len(seqs))), "Frame.seq must increase monotonically"
        assert all(f.width == WIDTH and f.height == HEIGHT for f in frames)
        assert all(f.data.shape == (HEIGHT, WIDTH, 3) for f in frames)
        # Loop metadata appears once we pass the end of the file.
        loops = [f.meta["loops"] for f in frames]
        assert loops[0] == 0
        assert max(loops) >= 1
        # File index restarts after the wrap, while seq keeps climbing.
        assert frames[N_FRAMES].meta["file_index"] == 0
        assert frames[N_FRAMES].seq == N_FRAMES
        # Wrapped content matches the first frame of the file.
        assert np.array_equal(frames[0].data, frames[N_FRAMES].data)
    finally:
        src.close()


def test_file_source_pacing(video_path) -> None:
    """Paced at the file's 30 fps: 25 reads take ~0.8s, definitely not stuck."""
    src = FileSource(str(video_path), target_fps=FPS)
    src.open()
    try:
        start = time.monotonic()
        for _ in range(25):
            frame = src.read()
            assert frame is not None
        elapsed = time.monotonic() - start
    finally:
        src.close()
    assert elapsed >= 0.4, f"pacing missing: 25 frames read in {elapsed:.3f}s"
    assert elapsed < 5.0, f"pacing stalled: 25 frames took {elapsed:.3f}s"
