"""Unit tests: StreamHub raw-client accounting + the pipeline raw-encode policy.

Covers two pieces of the raw MJPEG path:

1. ``StreamHub.raw_clients`` counts attached no-overlay clients so the engine
   knows when the raw feed is actually consumed.
2. ``pipeline.raw_encode_due`` decides per tick whether the raw JPEG is
   (re-)encoded: always with raw clients, throttled to ``RAW_ENCODE_MIN_INTERVAL``
   otherwise, so snapshots stay fresh without an encoder pass on every tick.
"""

from nanovision.inference.pipeline import RAW_ENCODE_MIN_INTERVAL, raw_encode_due
from nanovision.server.streaming import StreamHub

FRAME_RAW = b"\xff\xd8\xff\xe0" + b"\x00" * 8 + b"\xff\xd9"
FRAME_ANN = b"\xff\xd8\xff\xe1" + b"\x00" * 8 + b"\xff\xd9"


# ---------------------------------------------------------------------------
# StreamHub.raw_clients
# ---------------------------------------------------------------------------


async def test_raw_clients_counts_only_raw_attachments():
    hub = StreamHub()
    assert hub.raw_clients("cam-1") == 0

    raw_1 = hub.attach("cam-1", annotated=False)
    raw_2 = hub.attach("cam-1", annotated=False)
    hub.attach("cam-1", annotated=True)  # annotated client: not counted
    assert hub.raw_clients("cam-1") == 2
    assert hub.clients("cam-1") == 3  # total is unchanged in shape

    hub.detach("cam-1", raw_1)
    assert hub.raw_clients("cam-1") == 1
    hub.detach("cam-1", raw_2)
    assert hub.raw_clients("cam-1") == 0


async def test_raw_clients_per_camera_isolation():
    hub = StreamHub()
    hub.attach("cam-1", annotated=False)
    hub.attach("cam-2", annotated=True)
    assert hub.raw_clients("cam-1") == 1
    assert hub.raw_clients("cam-2") == 0
    assert hub.raw_clients("cam-unknown") == 0


async def test_raw_update_reaches_raw_client_only():
    hub = StreamHub()
    raw_handle = hub.attach("cam-1", annotated=False)
    ann_handle = hub.attach("cam-1", annotated=True)
    hub.update_raw("cam-1", FRAME_RAW, 1.0)
    hub.update_jpeg("cam-1", FRAME_ANN, 2.0)

    raw_gen = hub.stream_jpegs("cam-1", raw_handle)
    ann_gen = hub.stream_jpegs("cam-1", ann_handle)
    try:
        assert await raw_gen.__anext__() == FRAME_RAW
        assert await ann_gen.__anext__() == FRAME_ANN
    finally:
        await raw_gen.aclose()
        await ann_gen.aclose()
        hub.detach("cam-1", raw_handle)
        hub.detach("cam-1", ann_handle)
    assert hub.raw_clients("cam-1") == 0


# ---------------------------------------------------------------------------
# raw_encode_due policy (pure function, no threads involved)
# ---------------------------------------------------------------------------


def test_raw_encode_always_when_clients_attached():
    now = 1000.0
    assert raw_encode_due(1, now - 0.01, now) is True  # even with a fresh cache
    assert raw_encode_due(3, now, now) is True


def test_raw_encode_throttled_without_clients():
    now = 1000.0
    # Freshly cached raw frame: skip the encode.
    assert raw_encode_due(0, now - RAW_ENCODE_MIN_INTERVAL / 2, now) is False
    # Cache older than the interval: encode (keeps snapshots fresh).
    assert raw_encode_due(0, now - RAW_ENCODE_MIN_INTERVAL, now) is True
    assert raw_encode_due(0, now - RAW_ENCODE_MIN_INTERVAL - 0.01, now) is True


def test_raw_encode_first_tick_is_due():
    # last_raw_ts == 0.0 means "never encoded" and must not be throttled.
    assert raw_encode_due(0, 0.0, 1234.5) is True


def test_raw_encode_custom_interval():
    now = 100.0
    assert raw_encode_due(0, now - 0.4, now, min_interval=1.0) is False
    assert raw_encode_due(0, now - 1.0, now, min_interval=1.0) is True
