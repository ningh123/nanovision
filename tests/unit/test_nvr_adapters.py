"""Unit tests for NVR vendor adapters (offline, no network)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from nanovision.cameras import nvr_adapters
from nanovision.cameras.nvr_adapters import (
    ADAPTERS,
    VENDOR_CHOICES,
    VendorAdapter,
    detect,
    detect_vendor,
    get_adapter,
    prepare_replay_uri,
    resolve_adapter,
)

START = datetime(2026, 12, 15, 1, 2, 3, tzinfo=UTC).timestamp()
END = datetime(2026, 12, 15, 2, 3, 4, tzinfo=UTC).timestamp()


def test_registry_contains_all_presets():
    assert set(ADAPTERS) == {"generic", "hikvision", "dahua", "axis", "uniview"}
    assert nvr_adapters.DEFAULT_VENDOR == "generic"
    assert VENDOR_CHOICES[0] == "auto"
    assert set(VENDOR_CHOICES) == {"auto", "generic", "hikvision", "dahua", "axis", "uniview"}
    assert nvr_adapters.adapter_names() == ["generic", "hikvision", "dahua", "axis", "uniview"]


@pytest.mark.parametrize(
    ("device_info", "expected"),
    [
        ({"manufacturer": "Hikvision Digital Technology"}, "hikvision"),
        ({"manufacturer": "HIKVISION"}, "hikvision"),
        ({"manufacturer": "Acme", "model": "DS-2CD2143G0"}, "hikvision"),
        ({"manufacturer": "Dahua Technology"}, "dahua"),
        ({"manufacturer": "ALHUA"}, "dahua"),
        ({"manufacturer": "Acme", "model": "DH-IPC-HFW"}, "dahua"),
        ({"manufacturer": "AXIS COMMUNICATIONS", "model": "AXIS P3375"}, "axis"),
        ({"manufacturer": "Uniview Technologies"}, "uniview"),
        ({"manufacturer": "UNV"}, "uniview"),
        ({"Manufacturer": "Hikvision"}, "hikvision"),  # ONVIF field casing
        ({"manufacturer": "NanoVision", "model": "SimCam-1"}, None),
        ({"manufacturer": "", "model": ""}, None),
        (None, None),
        ({}, None),
    ],
)
def test_detect_vendor_matrix(device_info, expected):
    assert detect(device_info) == expected
    assert detect_vendor(device_info) == expected


def test_detect_handles_object_device_info():
    class Info:
        manufacturer = "Dahua"
        model = "X"

    assert detect(Info()) == "dahua"


@pytest.mark.parametrize(
    ("vendor", "detected", "expected"),
    [
        ("auto", "hikvision", "hikvision"),
        ("auto", None, "generic"),
        ("", "dahua", "dahua"),
        (None, "axis", "axis"),
        ("uniview", "hikvision", "uniview"),  # explicit wins
        ("generic", "dahua", "generic"),
        ("bogus", "dahua", "generic"),
    ],
)
def test_resolve_adapter_selection(vendor, detected, expected):
    info = {"manufacturer": detected or "Nope"} if detected else {"manufacturer": "Nope"}
    assert resolve_adapter(vendor, info).name == expected


def test_get_adapter_unknown_falls_back_to_generic():
    assert get_adapter("nope").name == "generic"
    assert get_adapter(None).name == "generic"
    assert get_adapter("auto").name == "generic"
    assert get_adapter("HIKVISION").name == "hikvision"


def test_generic_adapter_returns_uri_unchanged():
    uri = "rtsp://admin:pw@192.168.1.10:554/Streaming/Channels/101?profile=Main"
    assert prepare_replay_uri(uri, START, END, {"vendor": "generic"}) == uri
    assert get_adapter("generic").prepare_replay_uri(uri, START, END, {}) == uri
    # No timestamps configured / empty uri safety.
    assert prepare_replay_uri("", START, END, {"vendor": "hikvision"}) == ""
    assert prepare_replay_uri(None, START, END, {"vendor": "hikvision"}) is None


def test_hikvision_appends_compact_utc_params():
    uri = "rtsp://192.168.1.10:554/Streaming/tracks/101"
    result = prepare_replay_uri(uri, START, END, {"vendor": "hikvision"})
    assert result == (
        "rtsp://192.168.1.10:554/Streaming/tracks/101"
        "?starttime=20261215T010203Z&endtime=20261215T020304Z"
    )


def test_hikvision_preserves_existing_query_and_skips_existing_keys():
    uri = "rtsp://cam/Streaming/tracks/101?format=rtsp&starttime=keepme"
    result = prepare_replay_uri(uri, START, END, {"vendor": "hikvision"})
    assert "format=rtsp" in result
    assert "starttime=keepme" in result
    assert "starttime=20261215T010203Z" not in result
    assert "endtime=20261215T020304Z" in result


def test_dahua_formats_space_separated_utc_params():
    uri = "rtsp://cam:554/cam/playback?channel=1&subtype=0"
    result = prepare_replay_uri(uri, START, END, {"vendor": "dahua"})
    assert result.startswith("rtsp://cam:554/cam/playback?channel=1&subtype=0")
    assert "starttime=2026-12-15%2001%3A02%3A03" in result
    assert "endtime=2026-12-15%2002%3A03%3A04" in result


def test_axis_and_uniview_are_safe_generic_presets():
    uri = "rtsp://cam/axis-media/media.amp?recording=1"
    for vendor in ("axis", "uniview"):
        adapter = get_adapter(vendor)
        assert adapter.detect({"manufacturer": vendor}) == vendor
        assert adapter.prepare_replay_uri(uri, START, END, {"vendor": vendor}) == uri


def test_auto_uses_detected_vendor_or_generic():
    uri = "rtsp://cam/Streaming/tracks/101"
    info = {"manufacturer": "Hikvision"}
    result = prepare_replay_uri(uri, START, END, {"vendor": "auto", "device_info": info})
    assert "starttime=20261215T010203Z" in result
    # vendor_detected hint also works without device_info
    result2 = prepare_replay_uri(
        uri, START, END, {"vendor": "auto", "vendor_detected": "hikvision"}
    )
    assert result2 == result
    # Unknown manufacturer -> generic unchanged
    plain = prepare_replay_uri(
        uri, START, END, {"vendor": "auto", "device_info": {"manufacturer": "Unknown"}}
    )
    assert plain == uri


def test_prepare_handles_missing_timestamps_and_bad_uris():
    assert prepare_replay_uri("rtsp://cam/path", None, None, {"vendor": "hikvision"}) == (
        "rtsp://cam/path"
    )
    assert prepare_replay_uri("not a url", START, END, {"vendor": "hikvision"}) == "not a url"
    # only start -> only starttime
    only_start = prepare_replay_uri("rtsp://cam/path", START, None, {"vendor": "hikvision"})
    assert only_start.endswith("?starttime=20261215T010203Z")
    # datetime values accepted as well as floats
    start_dt = datetime(2026, 12, 15, 1, 2, 3, tzinfo=UTC)
    end_dt = datetime(2026, 12, 15, 2, 3, 4, tzinfo=UTC)
    assert prepare_replay_uri("rtsp://cam/p", start_dt, end_dt, {"vendor": "hikvision"}).endswith(
        "?starttime=20261215T010203Z&endtime=20261215T020304Z"
    )


def test_adapter_hints_from_mapping_and_object_config():
    cfg = {"recording_token": " rec-1 ", "channel": " 2 "}
    generic = get_adapter("generic")
    assert generic.recording_token_hint(cfg) == "rec-1"
    assert generic.source_hint(cfg) == "2"
    assert generic.recording_token_hint({}) is None
    assert generic.source_hint({}) == ""

    class Cfg:
        recording_token = ""
        channel = 3

    assert generic.recording_token_hint(Cfg()) is None
    assert generic.source_hint(Cfg()) == "3"


def test_custom_adapter_can_be_created_from_frozen_dataclass():
    adapter = VendorAdapter(
        name="custom",
        detect_tokens=("acme",),
        timestamp_format="%Y%m%dT%H%M%SZ",
    )
    assert adapter.detect({"manufacturer": "ACME Corp"}) == "custom"
    assert adapter.detect({"manufacturer": "Other"}) is None
