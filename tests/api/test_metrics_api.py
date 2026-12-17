"""API tests for /metrics endpoints: latest/keys/series happy paths,
validation matrix, empty results, and 503 degradation before wiring."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from nanovision.metrics.store import MetricsStore

BASE = 1_800_000_000.0
RFC3339_PREFIX = BASE  # just a marker; format checked via regex below


@pytest.fixture()
def wired_store(client):
    """Attach a MetricsStore to the app state (the pipeline's wiring point)."""
    state = client.app.state.nanovision
    store = MetricsStore(state.db, max_rate=10_000)
    state.metric_store = store
    return store


# --------------------------------------------------------------------------
# Degradation (subsystem unavailable — store explicitly detached from state)
# --------------------------------------------------------------------------


def test_latest_503_when_store_unavailable(client):
    # The app wires MetricsStore at build time; the 503 envelope is the
    # degradation contract for builds/instances where the subsystem is
    # unavailable (missing optional module or explicitly detached store).
    client.app.state.nanovision.metric_store = None
    response = client.get("/api/v1/metrics/latest")
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "dependency_unavailable"


def test_series_503_when_store_unavailable(client):
    client.app.state.nanovision.metric_store = None
    response = client.get("/api/v1/metrics/series", params={"camera_id": "cam", "key": "k"})
    assert response.status_code == 503


def test_latest_wired_by_default(client):
    """App-build wiring: /metrics/latest answers 200 (possibly empty) out of the box."""
    assert client.app.state.nanovision.metric_store is not None
    response = client.get("/api/v1/metrics/latest")
    assert response.status_code == 200
    body = response.json()
    assert body == {"items": [], "ts": body["ts"]}


# --------------------------------------------------------------------------
# latest
# --------------------------------------------------------------------------


def test_latest_empty_is_404_free(client, wired_store):
    response = client.get("/api/v1/metrics/latest")
    assert response.status_code == 200
    body = response.json()
    assert body == {"items": [], "ts": body["ts"]}
    assert body["ts"].endswith("Z")


def test_latest_returns_tail_entries(client, wired_store):
    wired_store.record("cam-1", "rule-1", "zone.count", 3.0, BASE)
    wired_store.record("cam-1", "rule-2", "counting.count_in", 7.0, BASE + 1, True)
    response = client.get("/api/v1/metrics/latest")
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    entry = items[0]
    assert entry["camera_id"] == "cam-1"
    assert entry["series"]["zone.count"] == {
        "v": 3.0,
        "ts": entry["series"]["zone.count"]["ts"],
        "rule_id": "rule-1",
    }
    # accumulate keys show the running total, ts is RFC 3339
    assert entry["series"]["counting.count_in"]["v"] == 7.0
    ts = entry["series"]["zone.count"]["ts"]
    assert "T" in ts and ts.endswith("Z")


# --------------------------------------------------------------------------
# keys
# --------------------------------------------------------------------------


def test_keys_empty_and_scoped(client, wired_store):
    assert client.get("/api/v1/metrics/keys").json() == {"items": []}
    wired_store.record("cam-1", "r", "b", 1.0, BASE)
    wired_store.record("cam-1", "r", "a", 2.0, BASE)
    wired_store.record("cam-2", "r", "z", 3.0, BASE)
    assert client.get("/api/v1/metrics/keys").json()["items"] == ["a", "b", "z"]
    assert client.get("/api/v1/metrics/keys", params={"camera_id": "cam-1"}).json()["items"] == [
        "a",
        "b",
    ]
    assert client.get("/api/v1/metrics/keys", params={"camera_id": "ghost"}).json()["items"] == []


# --------------------------------------------------------------------------
# series happy paths
# --------------------------------------------------------------------------


def test_series_raw_happy(client, wired_store):
    for i in range(10):
        wired_store.record("cam-1", "r", "k", float(i), BASE + i)
    wired_store.flush()
    response = client.get(
        "/api/v1/metrics/series",
        params={"camera_id": "cam-1", "key": "k", "max_points": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["camera_id"] == "cam-1"
    assert body["key"] == "k"
    assert body["agg"] == "raw"
    assert [p["v"] for p in body["points"]] == [3.0, 7.0, 9.0]
    for point in body["points"]:
        assert set(point) == {"ts", "v"}
        assert "T" in point["ts"] and point["ts"].endswith("Z")


def test_series_1m_with_fields(client, wired_store):
    for v in (3.0, 5.0, 7.0):
        wired_store.record("cam-1", "r", "zone.count", v, BASE)
    wired_store.flush()
    response = client.get(
        "/api/v1/metrics/series",
        params={
            "camera_id": "cam-1",
            "key": "zone.count",
            "agg": "1m",
            "fields": "vmin,vmax,vlast",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["agg"] == "1m"
    assert len(body["points"]) == 1
    point = body["points"][0]
    assert point["v"] == 5.0
    assert point["vmin"] == 3.0
    assert point["vmax"] == 7.0
    assert point["vlast"] == 7.0


def test_series_since_until_rfc3339(client, wired_store):
    for i in range(10):
        wired_store.record("cam-1", "r", "k", float(i), BASE + i)
    wired_store.flush()
    since = "2027-01-15T08:00:03Z"  # BASE = 1800000000 = 2027-01-15T08:00:00Z
    response = client.get(
        "/api/v1/metrics/series",
        params={"camera_id": "cam-1", "key": "k", "since": since},
    )
    assert response.status_code == 200
    values = [p["v"] for p in response.json()["points"]]
    assert values == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]


def test_series_unknown_camera_is_empty_not_404(client, wired_store):
    response = client.get("/api/v1/metrics/series", params={"camera_id": "ghost", "key": "k"})
    assert response.status_code == 200
    assert response.json()["points"] == []


# --------------------------------------------------------------------------
# series validation matrix
# --------------------------------------------------------------------------


def _get_series(client, **params):
    return client.get("/api/v1/metrics/series", params=params)


def test_series_requires_camera_id(client, wired_store):
    response = client.get("/api/v1/metrics/series", params={"key": "k"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_failed"


def test_series_rejects_empty_camera_id(client, wired_store):
    response = _get_series(client, camera_id="  ", key="k")
    assert response.status_code == 400


def test_series_requires_key(client, wired_store):
    response = client.get("/api/v1/metrics/series", params={"camera_id": "cam"})
    assert response.status_code == 400


def test_series_rejects_empty_key(client, wired_store):
    response = _get_series(client, camera_id="cam", key="")
    assert response.status_code == 400


def test_series_rejects_bad_agg(client, wired_store):
    response = _get_series(client, camera_id="cam", key="k", agg="hourly")
    assert response.status_code == 400
    assert "agg" in response.json()["error"]["message"]


def test_series_rejects_bad_since(client, wired_store):
    response = _get_series(client, camera_id="cam", key="k", since="not-a-date")
    assert response.status_code == 400


def test_series_rejects_bad_until(client, wired_store):
    response = _get_series(client, camera_id="cam", key="k", until="junk")
    assert response.status_code == 400


def test_series_rejects_max_points_out_of_range(client, wired_store):
    assert _get_series(client, camera_id="cam", key="k", max_points=0).status_code == 400
    assert _get_series(client, camera_id="cam", key="k", max_points=2001).status_code == 400
    assert _get_series(client, camera_id="cam", key="k", max_points=2000).status_code == 200


def test_series_rejects_unknown_field(client, wired_store):
    response = _get_series(client, camera_id="cam", key="k", agg="1m", fields="vmin,bogus")
    assert response.status_code == 400
    assert "unknown field" in response.json()["error"]["message"]


def test_series_rejects_fields_on_raw(client, wired_store):
    response = _get_series(client, camera_id="cam", key="k", agg="raw", fields="vmin")
    assert response.status_code == 400
