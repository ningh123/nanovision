"""API tests for the /reid endpoints.

Uses the shared conftest fixtures (hermetic settings + full app). The ReID
store is built for real on the app's SQLite database; heavy dependencies
(detector) are faked via monkeypatching ``api_reid._get_detector``.
"""

from __future__ import annotations

import base64
import dataclasses

import cv2
import numpy as np
import pytest

from nanovision.reid.embedder import ColorHistEmbedder
from nanovision.reid.store import ReidStore
from nanovision.server import api_reid

KIND = "colorhist_v1"


@pytest.fixture()
def reid_store(settings, state):
    store = ReidStore(state.db, settings, flush_seconds=3600.0)
    state.reid_store = store  # _get_store returns this instance
    yield store
    store.close()


@pytest.fixture()
def embedder(state):
    embedder = ColorHistEmbedder()
    state.reid_embedder = embedder  # cache the embedder on app state
    return embedder


def _b64_image(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _crop_b64(seed: int = 0, size: tuple[int, int] = (80, 40)) -> str:
    """A non-trivial query crop (zero images embed to the zero vector)."""
    rng = np.random.default_rng(seed)
    return _b64_image(rng.integers(0, 255, (*size, 3), dtype=np.uint8))


def _seed_track(store: ReidStore, seed: int, camera_id: str, ts: float, key: int | None = None):
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=176).astype(np.float32)
    vector = (vector / np.linalg.norm(vector)).astype(np.float32)
    track_key = key if key is not None else seed
    return store.add(
        camera_id, track_key, ts, [0.1, 0.2, 0.5, 0.9], None, vector, 0.8, kind=KIND
    ), vector


class TestStatus:
    def test_status_shape_enabled(self, client, reid_store, embedder):
        response = client.get("/api/v1/reid/status")
        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is True  # auto + colorhist resolved
        assert body["embedder"] == "colorhist"
        assert body["kind"] == KIND
        assert body["dim"] == 176
        assert body["tracks"] == 0
        assert body["osnet_available"] is False
        assert "osnet" in (body["osnet_reason"] or "")

    def test_status_counts_tracks(self, client, reid_store, embedder):
        _seed_track(reid_store, 1, "cam-a", 100.0)
        body = client.get("/api/v1/reid/status").json()
        assert body["tracks"] == 1

    def test_status_disabled(self, settings, reid_store, embedder):
        from fastapi.testclient import TestClient

        from nanovision.server.app import create_app

        app = create_app(dataclasses.replace(settings, reid_enabled="0"))
        with TestClient(app) as client:
            body = client.get("/api/v1/reid/status").json()
            assert body["enabled"] is False
            assert "NV_REID_ENABLED" in body["reason"]


class TestSearch:
    def test_routes_registered(self, app):
        paths = set(app.openapi()["paths"])
        for path in (
            "/api/v1/reid/search",
            "/api/v1/reid/tracks",
            "/api/v1/reid/tracks/{track_id}/crop.jpg",
            "/api/v1/reid/status",
            "/api/v1/reid/tracks",
            "/api/v1/reid/searches",
        ):
            assert path in paths, path

    def test_search_by_crop_self_match(self, client, reid_store, embedder):
        crop = np.random.default_rng(5).integers(0, 255, (100, 40, 3), dtype=np.uint8)
        vector = embedder.embed(crop)
        row_id = reid_store.add(
            "cam-a", 3, 100.0, [0.1, 0.2, 0.5, 0.9], None, vector, 0.8, kind=KIND
        )
        reid_store.flush()
        response = client.post("/api/v1/reid/search", json={"crop_b64": _b64_image(crop)})
        assert response.status_code == 200
        body = response.json()
        assert body["queries"] == 1
        assert body["items"], "expected the seeded track to match itself"
        top = body["items"][0]
        assert top["track_id"] == row_id
        assert top["camera_id"] == "cam-a"
        assert top["score"] > 0.9
        assert top["crop_url"].endswith(f"/{row_id}/crop.jpg")
        assert top["query_index"] == 0
        assert body["search_id"] and body["search_id"].startswith("rs.")
        # The search was persisted and can be re-run.
        assert reid_store.get_search(body["search_id"]) is not None

    def test_search_image_with_fake_detector(self, client, reid_store, embedder, monkeypatch):
        from nanovision.models import Detection

        class FakeDetector:
            names = {0: "person"}

            def detect(self, frame, confidence, classes):
                assert "person" in classes
                return [
                    Detection(label="person", confidence=0.9, bbox=(0.2, 0.2, 0.6, 0.9)),
                    Detection(label="person", confidence=0.8, bbox=(0.6, 0.3, 0.95, 0.95)),
                ]

            def close(self):
                pass

        monkeypatch.setattr(api_reid, "_get_detector", lambda state: (FakeDetector(), None))
        image = np.random.default_rng(2).integers(0, 255, (200, 320, 3), dtype=np.uint8)
        response = client.post(
            "/api/v1/reid/search",
            json={"image_b64": _b64_image(image), "detect": True},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["queries"] == 2  # one query per detected person
        # Results are ordered by (query_index, -score).
        indices = [item["query_index"] for item in body["items"]]
        assert indices == sorted(indices)
        for item in body["items"]:
            assert set(item) == {
                "query_index",
                "track_id",
                "camera_id",
                "track_key",
                "ts",
                "last_ts",
                "score",
                "crop_url",
                "bbox",
            }

    def test_search_image_detect_false_skips_detector(
        self, client, reid_store, embedder, monkeypatch
    ):
        def explode(state):
            raise AssertionError("detector must not run when detect=false")

        monkeypatch.setattr(api_reid, "_get_detector", explode)
        image = np.random.default_rng(3).integers(0, 255, (120, 60, 3), dtype=np.uint8)
        response = client.post(
            "/api/v1/reid/search", json={"image_b64": _b64_image(image), "detect": False}
        )
        assert response.status_code == 200
        body = response.json()
        # detect=false embeds the whole image as one query (persisted too).
        assert body["queries"] == 1
        assert body["search_id"].startswith("rs.")

    def test_search_no_persons_detected(self, client, reid_store, embedder, monkeypatch):
        class EmptyDetector:
            names = {0: "person"}

            def detect(self, frame, confidence, classes):
                return []

            def close(self):
                pass

        monkeypatch.setattr(api_reid, "_get_detector", lambda state: (EmptyDetector(), None))
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        response = client.post("/api/v1/reid/search", json={"image_b64": _b64_image(image)})
        assert response.status_code == 200
        body = response.json()
        assert body == {"items": [], "queries": 0, "search_id": None}

    def test_search_unbuildable_detector_reports_no_detector(
        self, settings, reid_store, embedder, monkeypatch
    ):
        """A server default model that cannot be built answers 503 reid_no_detector."""
        from fastapi.testclient import TestClient

        from nanovision.inference import detector as detector_mod
        from nanovision.server.app import create_app

        def _broken(model, device, image_size, models_dir=None):
            raise detector_mod.DetectorLoadError("weights missing")

        monkeypatch.setattr(detector_mod, "UltralyticsDetector", _broken)
        # drop the module-level detector cache so the real _get_detector runs
        monkeypatch.setattr(api_reid, "_DETECTOR", None)
        monkeypatch.setattr(api_reid, "_DETECTOR_MODEL", None)
        monkeypatch.setattr(api_reid, "_DETECTOR_ERROR", None)

        app = create_app(settings)
        with TestClient(app) as client:
            image = np.zeros((100, 100, 3), dtype=np.uint8)
            response = client.post(
                "/api/v1/reid/search",
                json={"image_b64": _b64_image(image), "detect": True},
            )
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "reid_no_detector"

    def test_search_disabled_503(self, settings, reid_store, embedder):
        from fastapi.testclient import TestClient

        from nanovision.server.app import create_app

        app = create_app(dataclasses.replace(settings, reid_enabled="0"))
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/reid/search",
                json={"crop_b64": _b64_image(np.zeros((32, 16, 3), np.uint8))},
            )
            assert response.status_code == 503
            assert response.json()["error"]["code"] == "reid_disabled"

    def test_search_requires_exactly_one_source(self, client, reid_store, embedder):
        image_b64 = _b64_image(np.zeros((40, 20, 3), np.uint8))
        response = client.post("/api/v1/reid/search", json={})
        assert response.status_code == 400
        response = client.post(
            "/api/v1/reid/search", json={"image_b64": image_b64, "crop_b64": image_b64}
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "validation_failed"

    def test_search_invalid_base64(self, client, reid_store, embedder):
        response = client.post("/api/v1/reid/search", json={"crop_b64": "!!!not-base64@@@"})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_image"
        response = client.post("/api/v1/reid/search", json={"crop_b64": ""})
        assert response.status_code == 400

    def test_search_undecodable_image(self, client, reid_store, embedder):
        payload = base64.b64encode(b"not an image at all").decode("ascii")
        response = client.post("/api/v1/reid/search", json={"crop_b64": payload})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_image"

    def test_search_payload_size_cap(self, client, reid_store, embedder):
        # Longer than the pre-decode cap: rejected without decoding 9 MB.
        huge = "A" * (api_reid.MAX_IMAGE_BYTES * 4 // 3 + 64)
        response = client.post("/api/v1/reid/search", json={"crop_b64": huge})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "payload_too_large"
        # Decoded payload over 8 MB: same envelope.
        raw = np.random.default_rng(0).bytes(api_reid.MAX_IMAGE_BYTES + 1)
        response = client.post(
            "/api/v1/reid/search", json={"crop_b64": base64.b64encode(raw).decode()}
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "payload_too_large"

    def test_search_top_k_and_min_score_clamped(self, client, monkeypatch):
        captured: dict = {}

        class FakeStore:
            def search(self, vector, kind, **kwargs):
                captured.update(kwargs)
                captured["top_k"] = kwargs.get("top_k")
                return []

            def get_search(self, search_id):
                return None

            def add_search(self, *args, **kwargs):
                return "rs.fake"

        monkeypatch.setattr(api_reid, "_get_store", lambda state: FakeStore())
        response = client.post(
            "/api/v1/reid/search",
            json={
                "crop_b64": _b64_image(np.zeros((32, 16, 3), np.uint8)),
                "top_k": 5000,
                "min_score": 7.5,
            },
        )
        assert response.status_code == 200
        assert captured["top_k"] == 200
        assert captured["min_score"] == 1.0

    def test_search_camera_ids_validation(self, client, reid_store, embedder):
        payload = {"crop_b64": _b64_image(np.zeros((32, 16, 3), np.uint8))}
        response = client.post("/api/v1/reid/search", json={**payload, "camera_ids": "cam-a"})
        assert response.status_code == 400
        response = client.post(
            "/api/v1/reid/search", json={**payload, "camera_ids": [f"c{i}" for i in range(17)]}
        )
        assert response.status_code == 400
        response = client.post("/api/v1/reid/search", json={**payload, "camera_ids": ["cam-a", ""]})
        assert response.status_code == 400

    def test_search_camera_filter_respected(self, client, reid_store, embedder):
        _seed_track(reid_store, 1, "cam-a", 100.0)
        _seed_track(reid_store, 2, "cam-b", 100.0)
        reid_store.flush()
        payload = {"crop_b64": _crop_b64(21), "min_score": 0.0}
        all_rows = client.post("/api/v1/reid/search", json={**payload, "top_k": 200}).json()
        assert {item["camera_id"] for item in all_rows["items"]} == {"cam-a", "cam-b"}
        only_a = client.post(
            "/api/v1/reid/search", json={**payload, "camera_ids": ["cam-a"]}
        ).json()
        assert {item["camera_id"] for item in only_a["items"]} == {"cam-a"}

    def test_search_rerun_by_search_id(self, client, reid_store, embedder):
        _seed_track(reid_store, 4, "cam-a", 100.0)
        reid_store.flush()
        first = client.post(
            "/api/v1/reid/search", json={"crop_b64": _crop_b64(31), "min_score": 0.0}
        ).json()
        search_id = first["search_id"]
        rerun = client.post(
            "/api/v1/reid/search",
            json={"search_id": search_id, "top_k": 5, "min_score": 0.0},
        )
        assert rerun.status_code == 200
        assert rerun.json()["queries"] == 1
        assert rerun.json()["search_id"] == search_id
        assert (
            client.post("/api/v1/reid/search", json={"search_id": "rs.unknown"}).status_code == 404
        )

    def test_search_invalid_timestamp(self, client, reid_store, embedder):
        response = client.post(
            "/api/v1/reid/search",
            json={"crop_b64": _crop_b64(41), "since": "not-a-time"},
        )
        assert response.status_code == 400

    def test_search_auth_required(self, settings, reid_store, embedder):
        from fastapi.testclient import TestClient

        from nanovision.server.app import create_app

        app = create_app(dataclasses.replace(settings, api_token="secret"))
        with TestClient(app) as client:
            assert client.post("/api/v1/reid/search", json={}).status_code == 401
            ok = client.post(
                "/api/v1/reid/search",
                json={},
                headers={"Authorization": "Bearer secret"},
            )
            assert ok.status_code in (200, 400, 503)  # auth passed, validation decides


class TestTracks:
    def test_pagination_keyset(self, client, reid_store, embedder):
        for i in range(25):
            _seed_track(reid_store, i, "cam-a", 100.0 + i)
        reid_store.flush()
        seen: set[str] = set()
        cursor = None
        pages = 0
        while True:
            params = {"limit": 10}
            if cursor:
                params["cursor"] = cursor
            response = client.get("/api/v1/reid/tracks", params=params)
            assert response.status_code == 200
            body = response.json()
            ids = {item["id"] for item in body["items"]}
            assert ids.isdisjoint(seen)
            seen |= ids
            pages += 1
            cursor = body["next_cursor"]
            if cursor is None:
                break
        assert pages == 3
        assert len(seen) == 25

    def test_track_item_shape_and_crop_url(self, client, reid_store, embedder):
        row_id, _ = _seed_track(reid_store, 1, "cam-a", 100.0)
        reid_store.flush()
        body = client.get("/api/v1/reid/tracks").json()
        item = body["items"][0]
        assert item["id"] == row_id
        assert item["camera_id"] == "cam-a"
        assert item["track_key"] == 1
        assert item["ts"].endswith("Z") or "+" in item["ts"]  # RFC 3339
        assert item["crop_url"] == f"/api/v1/reid/tracks/{row_id}/crop.jpg"
        assert item["embedding_kind"] == KIND

    def test_filters(self, client, reid_store, embedder):
        _seed_track(reid_store, 1, "cam-a", 100.0)
        _seed_track(reid_store, 2, "cam-b", 300.0)
        reid_store.flush()
        body = client.get("/api/v1/reid/tracks", params={"camera_id": "cam-b"}).json()
        assert {item["camera_id"] for item in body["items"]} == {"cam-b"}
        body = client.get("/api/v1/reid/tracks", params={"until": "200"}).json()
        assert len(body["items"]) == 1
        assert body["items"][0]["ts"].startswith("1970") or "T" in body["items"][0]["ts"]
        response = client.get("/api/v1/reid/tracks", params={"since": "garbage"})
        assert response.status_code == 400
        response = client.get("/api/v1/reid/tracks", params={"cursor": "@@@bad@@@"})
        assert response.status_code == 400
        response = client.get("/api/v1/reid/tracks", params={"limit": 0})
        assert response.status_code == 400  # FastAPI ge=1 validation
        response = client.get("/api/v1/reid/tracks", params={"limit": 500})
        assert response.status_code == 400  # le=200 validation

    def test_crop_404_unknown(self, client, reid_store, embedder):
        response = client.get("/api/v1/reid/tracks/rt.unknown/crop.jpg")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "crop_missing"

    def test_crop_served(self, client, reid_store, embedder, settings):
        crop = np.random.default_rng(9).integers(0, 255, (60, 30, 3), dtype=np.uint8)
        row_id = reid_store.add(
            "cam-a",
            1,
            100.0,
            [0, 0, 1, 1],
            crop,
            np.random.default_rng(1).normal(size=176),
            0.5,
            kind=KIND,
        )
        reid_store.flush()
        response = client.get(f"/api/v1/reid/tracks/{row_id}/crop.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/jpeg")
        assert len(response.content) > 0


class TestDelete:
    def test_delete_by_camera(self, client, reid_store, embedder):
        _seed_track(reid_store, 1, "cam-a", 100.0)
        _seed_track(reid_store, 2, "cam-b", 100.0)
        reid_store.flush()
        response = client.request("DELETE", "/api/v1/reid/tracks", json={"camera_id": "cam-a"})
        assert response.status_code == 200
        assert response.json() == {"deleted": 1}
        assert reid_store.counts() == {"total": 1, KIND: 1}

    def test_delete_by_until(self, client, reid_store, embedder):
        _seed_track(reid_store, 1, "cam-a", 100.0)
        _seed_track(reid_store, 2, "cam-a", 300.0)
        reid_store.flush()
        response = client.request("DELETE", "/api/v1/reid/tracks", json={"until": 200})
        assert response.json() == {"deleted": 1}

    def test_delete_validation(self, client, reid_store, embedder):
        response = client.request("DELETE", "/api/v1/reid/tracks", json={"camera_id": ""})
        assert response.status_code == 400
        response = client.request("DELETE", "/api/v1/reid/tracks", json={"until": "nonsense"})
        assert response.status_code == 400

    def test_store_unavailable_503(self, client, state, monkeypatch):
        monkeypatch.setattr(api_reid, "_get_store", lambda s: None)
        for method, path, kwargs in (
            ("POST", "/api/v1/reid/search", {"json": {"crop_b64": "x"}}),
            ("GET", "/api/v1/reid/tracks", {}),
            ("GET", "/api/v1/reid/status", {}),  # status always 200, checked below
        ):
            response = client.request(method, path, **kwargs)
            if path.endswith("status"):
                assert response.status_code == 200
                assert response.json()["tracks"] == 0
            else:
                assert response.status_code == 503
                assert response.json()["error"]["code"] == "reid_disabled"

class TestDeleteSearches:
    def _make_search(self, reid_store, embedder, state, seed: int, ts: float):
        crop = np.random.default_rng(seed).integers(0, 255, (60, 30, 3), dtype=np.uint8)
        vector = embedder.embed(crop)
        search_id = reid_store.add_search(vector, KIND, 0, crop_bgr=crop, note=f"s{seed}")
        state.db.execute("UPDATE reid_searches SET ts = ? WHERE id = ?", (ts, search_id))
        rel = reid_store.crop_path_for_search(search_id)
        crop_file = state.settings.data_dir / rel if rel else None
        assert crop_file is not None and crop_file.exists()
        return search_id, crop_file

    def test_delete_searches_all_removes_rows_and_crop_files(
        self, client, state, reid_store, embedder
    ):
        sid1, crop1 = self._make_search(reid_store, embedder, state, 1, 100.0)
        sid2, crop2 = self._make_search(reid_store, embedder, state, 2, 300.0)
        response = client.request("DELETE", "/api/v1/reid/searches", json={})
        assert response.status_code == 200
        assert response.json() == {"deleted": 2}
        assert reid_store.get_search(sid1) is None
        assert reid_store.get_search(sid2) is None
        assert not crop1.exists()
        assert not crop2.exists()

    def test_delete_searches_no_body_deletes_all(self, client, state, reid_store, embedder):
        sid, crop = self._make_search(reid_store, embedder, state, 3, 100.0)
        response = client.request("DELETE", "/api/v1/reid/searches")
        assert response.status_code == 200
        assert response.json() == {"deleted": 1}
        assert reid_store.get_search(sid) is None
        assert not crop.exists()

    def test_delete_searches_until(self, client, state, reid_store, embedder):
        old_id, old_crop = self._make_search(reid_store, embedder, state, 4, 100.0)
        new_id, new_crop = self._make_search(reid_store, embedder, state, 5, 200.0)
        response = client.request(
            "DELETE", "/api/v1/reid/searches", json={"until": 150}
        )
        assert response.status_code == 200
        assert response.json() == {"deleted": 1}
        assert reid_store.get_search(old_id) is None
        assert not old_crop.exists()
        assert reid_store.get_search(new_id) is not None
        assert new_crop.exists()

    def test_delete_searches_until_rfc3339(self, client, state, reid_store, embedder):
        old_id, old_crop = self._make_search(reid_store, embedder, state, 6, 100.0)
        response = client.request(
            "DELETE",
            "/api/v1/reid/searches",
            json={"until": "1970-01-01T00:05:00.000Z"},  # 300 s
        )
        assert response.status_code == 200
        assert response.json() == {"deleted": 1}
        assert reid_store.get_search(old_id) is None
        assert not old_crop.exists()

    def test_delete_searches_invalid_until_400(self, client, reid_store, embedder):
        response = client.request(
            "DELETE", "/api/v1/reid/searches", json={"until": "not-a-time"}
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "validation_failed"

    def test_delete_searches_store_unavailable_503(self, client, monkeypatch):
        monkeypatch.setattr(api_reid, "_get_store", lambda state: None)
        response = client.request("DELETE", "/api/v1/reid/searches", json={})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "reid_disabled"
