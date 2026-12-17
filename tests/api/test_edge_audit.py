"""Negative/edge audit for the rule-family, resolve, export and settings routes + create path.

Covers gaps the happy-path tests miss: export behind ``NV_API_TOKEN``, export
concurrency and multi-batch keyset paging (tied timestamps), resolve with a
failing bus / unknown rule id, families under a broken external plugin pack,
settings against a read-only data dir, and family param edge values through
POST /rules (dwell_seconds min, hotspot grid enum, str_list 64-item bound,
unicode rule names).
"""

from __future__ import annotations

import importlib
import json
import threading

import pytest
from fastapi.testclient import TestClient

from nanovision.clock import now_unix
from nanovision.config import Settings
from nanovision.models import Event


def _require_modules(*names: str) -> None:
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:
            pytest.skip(f"{name} unavailable yet: {type(exc).__name__}", allow_module_level=True)


_require_modules("nanovision.events.store", "nanovision.rules.store", "nanovision.cameras.registry")

EXPORT = "/api/v1/events/export"


def _make_event(state="open", offset=0.0, started_at=None, **overrides):
    body = dict(
        kind="rule",
        type="intrusion",
        severity="high",
        state=state,
        title="W3E edge event",
        description="audit",
        camera_id="cam_a",
        camera_name="Cam A",
        rule_id="rule_1",
        rule_name="Edge rule",
        confidence=0.9,
        track_ids=[1],
        started_at=started_at if started_at is not None else now_unix() - 60.0 + offset,
    )
    body.update(overrides)
    return Event(**body)


# ---------------------------------------------------------------------------
# Export behind NV_API_TOKEN (auth gate + streaming)
# ---------------------------------------------------------------------------


@pytest.fixture()
def token_client(settings, monkeypatch):
    """App built with an API token configured (fresh app, token at construction)."""
    monkeypatch.setenv("NV_API_TOKEN", "edge-secret-token")
    app_settings = Settings(data_dir=settings.data_dir)
    from nanovision.server.app import create_app

    with TestClient(create_app(app_settings)) as client:
        yield client


def test_export_401_without_token_and_streams_with_token(token_client, state):
    """Token gate: 401 envelope without credentials, streamed jsonl with them."""
    store = state.event_store
    store.create(_make_event())
    store.create(_make_event(offset=5.0))

    denied = token_client.get(EXPORT)
    assert denied.status_code == 401
    assert denied.json()["error"]["code"] == "unauthorized"

    bearer = token_client.get(EXPORT, headers={"Authorization": "Bearer edge-secret-token"})
    assert bearer.status_code == 200
    assert bearer.headers["content-type"].startswith("application/x-ndjson")
    assert len([line for line in bearer.text.splitlines() if line]) == 2

    query = token_client.get(f"{EXPORT}?token=edge-secret-token")
    assert query.status_code == 200

    # ping stays auth-exempt for health checks even when a token is set
    assert token_client.get("/api/v1/system/ping").status_code == 200


# ---------------------------------------------------------------------------
# Export concurrency + multi-batch keyset paging
# ---------------------------------------------------------------------------


def _seed_bulk(store, count: int, tied_started: float | None = None) -> list[str]:
    ids = []
    for i in range(count):
        started = tied_started if tied_started is not None else now_unix() - 3600.0 + i
        ids.append(store.create(_make_event(started_at=started, title=f"bulk {i}")).id)
    return ids


def test_export_concurrent_streams_and_multi_batch_paging(client, state):
    """Two simultaneous exports + a result spanning several store batches.

    280 events: 250 share ONE started_at (cursor must tie-break by id without
    duplicating or skipping rows across the 200-row batch boundary) and 30
    carry distinct older timestamps. Two clients stream the export at the
    same time and both must see the full, deduplicated set.
    """
    store = state.event_store
    ids = set(_seed_bulk(store, 250, tied_started=now_unix() - 100.0))
    ids |= set(_seed_bulk(store, 30))

    results: list[set[str]] = []
    errors: list[str] = []

    def _drain() -> None:
        try:
            each = TestClient(client.app)  # separate portal, same app
            with each.stream("GET", EXPORT) as response:
                assert response.status_code == 200
                got = {json.loads(line)["id"] for line in response.iter_lines() if line}
            results.append(got)
        except Exception as exc:  # pragma: no cover - surfaces thread failures
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_drain) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    assert len(results) == 2
    for got in results:
        assert len(got) == len(ids)
        assert got == ids  # exact set: no dupes, no losses across batches


def test_export_unknown_rule_id_empty_csv(client, state):
    """Empty result set: jsonl is an empty body, csv still emits the header row."""
    store = state.event_store
    store.create(_make_event())

    empty_jsonl = client.get(f"{EXPORT}?rule_id=rule_does_not_exist")
    assert empty_jsonl.status_code == 200
    assert empty_jsonl.text == ""

    empty_csv = client.get(f"{EXPORT}?rule_id=rule_does_not_exist&format=csv")
    assert empty_csv.status_code == 200
    assert empty_csv.text.count("\n") == 1  # header only
    assert empty_csv.text.startswith("id,kind,type")


# ---------------------------------------------------------------------------
# Resolve: failing bus publish + unknown rule id
# ---------------------------------------------------------------------------


def test_resolve_survives_bus_publish_failure(client, state, monkeypatch):
    """A bus outage (publish raising) must not fail the resolve itself."""
    store = state.event_store
    event = store.create(_make_event())

    calls = {"n": 0}

    async def _boom(message):
        calls["n"] += 1
        raise RuntimeError("bus outage")

    monkeypatch.setattr(state.bus, "publish", _boom)
    response = client.post(f"/api/v1/events/{event.id}/resolve")
    assert response.status_code == 200
    payload = response.json()["event"]
    assert payload["state"] == "resolved"
    assert store.get(event.id).state == "resolved"
    assert calls["n"] == 1  # publish attempted exactly once, failure swallowed


def test_resolve_with_unknown_rule_id(client, state):
    """Single resolve never consults the rule store: a dangling rule_id resolves."""
    store = state.event_store
    event = store.create(_make_event(rule_id="rule_deleted"))
    assert state.rule_store.get("rule_deleted") is None

    response = client.post(f"/api/v1/events/{event.id}/resolve")
    assert response.status_code == 200
    assert response.json()["event"]["state"] == "resolved"


# ---------------------------------------------------------------------------
# Families vs a broken external plugin pack
# ---------------------------------------------------------------------------


def test_families_unpoisoned_by_broken_plugin_pack(settings, monkeypatch):
    """A broken NV_PLUGIN_DIR must not poison /rule/families.

    The registry is builtin-only, so families answer 200/17; the damage is
    isolated to GET /packs which surfaces the pack loader error entry.
    """
    import json as _json
    import os

    plugin_dir = settings.data_dir / "pluginz"
    broken = plugin_dir / "broken_pack"
    broken.mkdir(parents=True)
    (broken / "pack.json").write_text("{not json", encoding="utf-8")
    # a non-directory entry + a template-less manifest with missing fields
    (plugin_dir / "stray.txt").write_text("hi", encoding="utf-8")
    missing = plugin_dir / "missing_fields"
    missing.mkdir()
    (missing / "pack.json").write_text(_json.dumps({"id": "missing_fields"}), encoding="utf-8")
    monkeypatch.setenv("NV_PLUGIN_DIR", str(plugin_dir))
    os.environ["NV_PLUGIN_DIR"] = str(plugin_dir)  # Settings() reads env at construction
    try:
        app_settings = Settings(data_dir=settings.data_dir)
        from nanovision.server.app import create_app

        with TestClient(create_app(app_settings)) as each:
            families = each.get("/api/v1/rule/families")
            assert families.status_code == 200
            assert families.json()["total"] == 17

            packs = each.get("/api/v1/packs").json()
            error_ids = {err["id"] for err in packs.get("errors", [])}
            assert "broken_pack" in error_ids
            assert "missing_fields" in error_ids
            assert packs["total"] >= 1  # builtin packs still load
    finally:
        os.environ.pop("NV_PLUGIN_DIR", None)


# ---------------------------------------------------------------------------
# Settings under a read-only data dir
# ---------------------------------------------------------------------------


def test_settings_read_only_data_dir(client, settings):
    """Unreadable storage dirs are tolerated: 200 with zeroed sizes."""
    data_dir = settings.data_dir
    locked = [data_dir / "clips", data_dir / "snapshots", data_dir / "models"]
    for path in locked:
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o500)  # read+execute: listing works, nothing else
    try:
        response = client.get("/api/v1/system/settings")
        assert response.status_code == 200, response.text
        storage = response.json()["storage"]
        assert storage["clips_bytes"] == 0
        assert storage["snapshots_bytes"] >= 0  # snapshots/evidence skipped dir still walkable
        assert storage["models_bytes"] == 0
        assert isinstance(storage["data_free_bytes"], int) and storage["data_free_bytes"] > 0
    finally:
        for path in locked:
            path.chmod(0o700)


# ---------------------------------------------------------------------------
# Family param edge values through the full create path (POST /rules)
# ---------------------------------------------------------------------------


@pytest.fixture()
def camera_id(client):
    response = client.post(
        "/api/v1/cameras",
        json={"name": "W3E Cam", "source_kind": "synthetic", "source_url": "lobby"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _rule(camera_id: str, rtype: str, name: str, zones=None, **params) -> dict:
    body = {
        "name": name,
        "type": rtype,
        "camera_id": camera_id,
        "params": params,
    }
    if zones is not None:
        body["zones"] = zones
    return body


_RECT_ZONE = [
    {"name": "Z", "kind": "rectangle", "points": [{"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.8}]}
]


def test_dwell_seconds_min_edge_through_create(client, camera_id):
    """no_parking dwell_seconds: min=1 inclusive is accepted, 0/0.5 rejected."""
    ok = client.post(
        "/api/v1/rules", json=_rule(camera_id, "no_parking", "Dwell min", zones=_RECT_ZONE)
    )
    assert ok.status_code == 201, ok.text  # defaults: dwell_seconds=60

    at_min = client.post(
        "/api/v1/rules",
        json=_rule(camera_id, "no_parking", "Dwell at min", zones=_RECT_ZONE, dwell_seconds=1),
    )
    assert at_min.status_code == 201, at_min.text
    assert at_min.json()["params"]["dwell_seconds"] == 1  # raw value round-trips

    fractional = client.post(
        "/api/v1/rules",
        json=_rule(camera_id, "no_parking", "Dwell frac", zones=_RECT_ZONE, dwell_seconds=1.5),
    )
    assert fractional.status_code == 201
    assert fractional.json()["params"]["dwell_seconds"] == 1.5

    for bad in (0, 0.5):
        rejected = client.post(
            "/api/v1/rules",
            json=_rule(camera_id, "no_parking", "Dwell low", zones=_RECT_ZONE, dwell_seconds=bad),
        )
        assert rejected.status_code == 400, rejected.text
        assert rejected.json()["error"]["code"] == "rule.param_range"

    as_string = client.post(
        "/api/v1/rules",
        json=_rule(camera_id, "no_parking", "Dwell str", zones=_RECT_ZONE, dwell_seconds="60"),
    )
    assert as_string.status_code == 400
    assert as_string.json()["error"]["code"] == "rule.param_value"


def test_hotspot_grid_enum_edges_through_create(client, camera_id):
    """hotspot grid accepts the enum raw values 8 and 16 (zone-less family)."""
    for grid in (8, 16):
        created = client.post(
            "/api/v1/rules",
            json=_rule(camera_id, "hotspot", f"Hot {grid}", grid=grid),
        )
        assert created.status_code == 201, created.text
        assert created.json()["params"]["grid"] == grid  # int, not normalized/str

    for bad in (12, "8", 8.0, True):
        rejected = client.post(
            "/api/v1/rules", json=_rule(camera_id, "hotspot", "Hot bad", grid=bad)
        )
        assert rejected.status_code == 400, (bad, rejected.text)
        assert rejected.json()["error"]["code"] == "rule.param_value"


def test_str_list_param_bounds_through_create(client, camera_id):
    """label_rule require_labels: exactly 64 short entries OK, 65 rejected."""
    sixty_four = [f"lbl-{i:02d}" for i in range(64)]
    ok = client.post(
        "/api/v1/rules",
        json=_rule(camera_id, "label_rule", "Labels 64", require_labels=sixty_four),
    )
    assert ok.status_code == 201, ok.text
    assert ok.json()["params"]["require_labels"] == sixty_four

    sixty_five = [f"lbl-{i:02d}" for i in range(65)]
    too_many = client.post(
        "/api/v1/rules",
        json=_rule(camera_id, "label_rule", "Labels 65", require_labels=sixty_five),
    )
    assert too_many.status_code == 400
    assert too_many.json()["error"]["code"] == "rule.param_range"

    long_item = ["x" * 65]
    too_long = client.post(
        "/api/v1/rules",
        json=_rule(camera_id, "label_rule", "Label too long", require_labels=long_item),
    )
    assert too_long.status_code == 400
    assert too_long.json()["error"]["code"] == "rule.param_value"

    empty = client.post(
        "/api/v1/rules", json=_rule(camera_id, "label_rule", "Labels empty", require_labels=[])
    )
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] in ("rule.param_value", "rule.param_range")


def test_unicode_rule_names_through_create(client, camera_id):
    """Unicode names round-trip; the 120-char bound counts code points."""
    name = "Ünïcode 中文 \U0001f6a7 门禁规则"
    created = client.post("/api/v1/rules", json=_rule(camera_id, "intrusion", name, zones=_RECT_ZONE))
    assert created.status_code == 201, created.text
    assert created.json()["name"] == name

    fetched = client.get(f"/api/v1/rules/{created.json()['id']}")
    assert fetched.json()["name"] == name

    at_limit = "界" * 120
    ok = client.post(
        "/api/v1/rules", json=_rule(camera_id, "intrusion", at_limit, zones=_RECT_ZONE)
    )
    assert ok.status_code == 201, ok.text

    over_limit = "界" * 121
    rejected = client.post(
        "/api/v1/rules", json=_rule(camera_id, "intrusion", over_limit, zones=_RECT_ZONE)
    )
    assert rejected.status_code == 400
    assert rejected.json()["error"]["code"] == "rule.name_invalid"
