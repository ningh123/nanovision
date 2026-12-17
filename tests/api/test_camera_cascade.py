"""DELETE /cameras/{id}?purge_data=... cascade tests."""

from __future__ import annotations

from pathlib import Path

from nanovision.clock import now_unix
from nanovision.models import Event


def _create_camera(client, name: str) -> str:
    response = client.post(
        "/api/v1/cameras",
        json={"name": name, "source_kind": "synthetic", "source_url": "street"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _seed_camera_data(client, state, settings, camera_id: str, prefix: str) -> dict:
    """Seed rules/events/files/reid/metrics/nvr-config for one camera."""
    rules = []
    for idx in range(2):
        rule = state.rule_store.create(
            {
                "name": f"{prefix} rule {idx}",
                "type": "camera_offline",
                "camera_id": camera_id,
            }
        )
        rules.append(rule.id)

    events = []
    for idx in range(2):
        ev = state.event_store.create(
            Event(
                id=f"{prefix}_ev{idx}",
                type="intrusion",
                title=f"{prefix} event {idx}",
                camera_id=camera_id,
                started_at=now_unix() - idx,
            )
        )
        events.append(ev.id)
        (Path(settings.evidence_dir) / f"{ev.id}.jpg").write_bytes(b"e" * 7)
        (Path(settings.clips_dir) / f"{ev.id}.mp4").write_bytes(b"c" * 9)

    tracks = []
    crops = []
    for idx in range(2):
        track_id = f"{prefix}_rt{idx}"
        crop_rel = f"reid/crops/{track_id}.jpg"
        crop = Path(settings.data_dir) / crop_rel
        crop.write_bytes(b"r" * 5)
        crops.append(crop)
        tracks.append(track_id)
        state.db.execute(
            "INSERT INTO reid_tracks (id, camera_id, track_key, ts, last_ts, bbox_json, "
            "crop_path, embedding, embedding_kind, quality) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (track_id, camera_id, idx, 10.0, 10.0, "[0,0,1,1]", crop_rel, b"\x00\x00\x80?", "colorhist_v1", 0.5),
        )

    state.db.execute(
        "INSERT INTO metrics (camera_id, rule_id, key, value, ts) VALUES (?,?,?,?,?)",
        (camera_id, "r", "k", 1.0, 10.0),
    )
    state.db.execute(
        "INSERT INTO metrics_1m (camera_id, key, bucket, vmin, vmax, vavg, vlast, n) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (camera_id, "k", 0, 1.0, 1.0, 1.0, 1.0, 1),
    )
    state.db.execute(
        "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
        (f"nvr:{camera_id}", state.db.dumps({"enabled": True}), "2026-01-01T00:00:00.000Z"),
    )
    return {"rules": rules, "events": events, "tracks": tracks, "crops": crops}


def _assert_camera_data_present(state, settings, camera_id: str, seeded: dict) -> None:
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM rules WHERE camera_id = ?", (camera_id,)
    )["n"] == len(seeded["rules"])
    for event_id in seeded["events"]:
        assert state.event_store.get(event_id) is not None
        assert (Path(settings.evidence_dir) / f"{event_id}.jpg").exists()
        assert (Path(settings.clips_dir) / f"{event_id}.mp4").exists()
    for track_id in seeded["tracks"]:
        assert state.db.query_one("SELECT id FROM reid_tracks WHERE id = ?", (track_id,))
    for crop in seeded["crops"]:
        assert crop.exists()
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM metrics WHERE camera_id = ?", (camera_id,)
    )["n"] == 1
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM metrics_1m WHERE camera_id = ?", (camera_id,)
    )["n"] == 1
    assert state.db.query_one("SELECT key FROM settings WHERE key = ?", (f"nvr:{camera_id}",))


def test_default_delete_preserves_data(client, state, settings):
    cam = _create_camera(client, "Keep Data Cam")
    seeded = _seed_camera_data(client, state, settings, cam, "keep")
    response = client.delete(f"/api/v1/cameras/{cam}")
    assert response.status_code == 204
    assert response.text == ""
    assert client.get(f"/api/v1/cameras/{cam}").status_code == 404
    # Without purge_data, existing behavior is unchanged: data stays.
    _assert_camera_data_present(state, settings, cam, seeded)


def test_delete_with_purge_data_false_preserves_data(client, state, settings):
    for idx, value in enumerate(("0", "false")):
        cam = _create_camera(client, f"False Flag Cam {idx}")
        seeded = _seed_camera_data(client, state, settings, cam, f"false{idx}")
        response = client.delete(f"/api/v1/cameras/{cam}", params={"purge_data": value})
        assert response.status_code == 204
        assert state.registry.get(cam) is None
        _assert_camera_data_present(state, settings, cam, seeded)


def test_purge_data_true_cascades_all_camera_artifacts(client, state, settings, monkeypatch):
    cam = _create_camera(client, "Purge Cam")
    other = _create_camera(client, "Other Cam")
    seeded = _seed_camera_data(client, state, settings, cam, "purge")
    other_seeded = _seed_camera_data(client, state, settings, other, "other")

    # Global ReID saved searches are not camera-scoped and must survive.
    state.db.execute(
        "INSERT INTO reid_searches (id, ts, crop_path, embedding, embedding_kind, note, result_count) "
        "VALUES (?,?,?,?,?,?,?)",
        ("rs_keep", 10.0, None, b"\x00\x00\x80?", "colorhist_v1", None, 1),
    )
    # Unrelated settings key must survive too.
    state.db.execute(
        "INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)",
        ("unrelated_key", state.db.dumps({"x": 1}), "2026-01-01T00:00:00.000Z"),
    )

    calls: list[tuple[str, str]] = []
    engine = state.engine
    if engine is not None:
        original_removed = getattr(engine, "camera_removed", None)
        original_changed = getattr(engine, "rule_changed", None)

        def spy_removed(camera_id):
            calls.append(("camera_removed", camera_id))
            if callable(original_removed):
                original_removed(camera_id)

        def spy_changed(camera_id):
            calls.append(("rule_changed", camera_id))
            if callable(original_changed):
                original_changed(camera_id)

        monkeypatch.setattr(engine, "camera_removed", spy_removed)
        monkeypatch.setattr(engine, "rule_changed", spy_changed)

    response = client.delete(f"/api/v1/cameras/{cam}", params={"purge_data": "true"})
    assert response.status_code == 204
    assert response.text == ""
    assert state.registry.get(cam) is None
    assert state.registry.get(other) is not None

    # Purged camera: rules, events, files, reid tracks/crops, metrics, nvr config.
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM rules WHERE camera_id = ?", (cam,)
    )["n"] == 0
    assert state.db.query_one("SELECT COUNT(*) AS n FROM events WHERE camera_id = ?", (cam,))["n"] == 0
    for event_id in seeded["events"]:
        assert state.event_store.get(event_id) is None
        assert not (Path(settings.evidence_dir) / f"{event_id}.jpg").exists()
        assert not (Path(settings.clips_dir) / f"{event_id}.mp4").exists()
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM reid_tracks WHERE camera_id = ?", (cam,)
    )["n"] == 0
    for crop in seeded["crops"]:
        assert not crop.exists()
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM metrics WHERE camera_id = ?", (cam,)
    )["n"] == 0
    assert state.db.query_one(
        "SELECT COUNT(*) AS n FROM metrics_1m WHERE camera_id = ?", (cam,)
    )["n"] == 0
    assert state.db.query_one("SELECT key FROM settings WHERE key = ?", (f"nvr:{cam}",)) is None
    # Shared/global records survive.
    assert state.db.query_one("SELECT id FROM reid_searches WHERE id = 'rs_keep'") is not None
    assert state.db.query_one("SELECT key FROM settings WHERE key = 'unrelated_key'") is not None

    # Other camera's data is untouched.
    _assert_camera_data_present(state, settings, other, other_seeded)
    assert state.db.query_one("SELECT key FROM settings WHERE key = ?", (f"nvr:{other}",))

    if engine is not None:
        assert ("camera_removed", cam) in calls
        assert ("rule_changed", cam) in calls


def test_purge_data_one_alias_works(client, state, settings):
    cam = _create_camera(client, "Purge One Cam")
    seeded = _seed_camera_data(client, state, settings, cam, "one")
    response = client.delete(f"/api/v1/cameras/{cam}", params={"purge_data": "1"})
    assert response.status_code == 204
    assert state.db.query_one("SELECT COUNT(*) AS n FROM events WHERE camera_id = ?", (cam,))["n"] == 0
    assert state.db.query_one("SELECT COUNT(*) AS n FROM rules WHERE camera_id = ?", (cam,))["n"] == 0
    for crop in seeded["crops"]:
        assert not crop.exists()


def test_invalid_purge_data_400_keeps_camera(client, state, settings):
    cam = _create_camera(client, "Bad Flag Cam")
    response = client.delete(f"/api/v1/cameras/{cam}", params={"purge_data": "maybe"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_failed"
    assert state.registry.get(cam) is not None


def test_purge_unknown_camera_404(client):
    response = client.delete("/api/v1/cameras/ghost", params={"purge_data": "1"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
