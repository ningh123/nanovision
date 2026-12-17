"""Unit tests for the LatestFrame single-slot buffer."""

import threading
import time

import numpy as np

from nanovision.cameras.source import Frame, LatestFrame


def _frame(seq: int, ts: float | None = None) -> Frame:
    return Frame(
        data=np.zeros((4, 4, 3), dtype=np.uint8),
        ts=ts if ts is not None else time.time(),
        seq=seq,
        width=4,
        height=4,
    )


def test_empty_slot_returns_none() -> None:
    slot = LatestFrame()
    assert slot.get() is None
    assert slot.age_seconds(time.time()) is None


def test_set_get_peek_semantics() -> None:
    slot = LatestFrame()
    f1 = _frame(1)
    slot.set(f1)
    # get() does not consume: repeated calls return the same frame.
    assert slot.get() is f1
    assert slot.get() is f1
    f2 = _frame(2)
    slot.set(f2)
    assert slot.get() is f2
    assert slot.get().seq == 2


def test_clear() -> None:
    slot = LatestFrame()
    slot.set(_frame(1))
    slot.clear()
    assert slot.get() is None
    assert slot.age_seconds(time.time()) is None
    # clear() on an empty slot is a no-op.
    slot.clear()
    assert slot.get() is None


def test_age_seconds() -> None:
    slot = LatestFrame()
    now = time.time()
    slot.set(_frame(1, ts=now - 5.0))
    age = slot.age_seconds(now + 0.1)
    assert age is not None
    assert 4.9 <= age <= 5.3
    # Future timestamps are clamped to zero age.
    assert slot.age_seconds(now - 100.0) == 0.0


def test_thread_safety_smoke() -> None:
    """Producer/consumer hammer the slot; last written frame must be visible."""
    slot = LatestFrame()
    errors: list[str] = []
    total = 400

    def producer() -> None:
        try:
            for i in range(total):
                slot.set(_frame(i))
        except Exception as exc:  # pragma: no cover
            errors.append(f"producer: {exc}")

    def consumer() -> None:
        try:
            for _ in range(total):
                frame = slot.get()
                if frame is not None and not isinstance(frame.seq, int):
                    errors.append("bad frame")
                if frame is not None:
                    age = slot.age_seconds(time.time())
                    assert age is not None and age >= 0.0
        except Exception as exc:  # pragma: no cover
            errors.append(f"consumer: {exc}")

    threads = [threading.Thread(target=producer), threading.Thread(target=consumer), threading.Thread(target=consumer)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)
    assert not errors
    final = slot.get()
    assert final is not None
    assert final.seq == total - 1
