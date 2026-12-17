"""Unit tests for ReID embedders."""

from __future__ import annotations

import numpy as np
import pytest

from nanovision.config import Settings
from nanovision.reid.embedder import (
    COLORHIST_DIM,
    OSNET_DIM,
    ColorHistEmbedder,
    OsNetEmbedder,
    build_embedder,
    embed_batch,
    load_osnet_weights,
    osnet_status,
)


@pytest.fixture()
def settings(tmp_path):
    return Settings(data_dir=tmp_path / "data")


def _crop(seed: int = 0, size: tuple[int, int] = (80, 40)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (*size, 3), dtype=np.uint8)


class TestColorHistEmbedder:
    def test_shape_kind_and_normalization(self, settings):
        embedder = ColorHistEmbedder()
        assert embedder.kind == "colorhist_v1"
        assert embedder.dim == COLORHIST_DIM == 176
        vector = embedder.embed(_crop())
        assert vector.shape == (176,)
        assert vector.dtype == np.float32
        assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5

    def test_deterministic_same_crop(self):
        embedder = ColorHistEmbedder()
        crop = _crop(3)
        assert np.array_equal(embedder.embed(crop), embedder.embed(crop))

    def test_similar_crop_closer_than_distinct(self):
        embedder = ColorHistEmbedder()
        crop = _crop(5)
        similar = np.roll(crop, 2, axis=1)  # same palette, shifted pixels
        distinct = np.full_like(crop, 30)  # flat dark frame
        v = embedder.embed(crop)
        cos_similar = float(v @ embedder.embed(similar))
        cos_distinct = float(v @ embedder.embed(distinct))
        assert cos_similar > cos_distinct
        assert cos_distinct < 1.0

    def test_tiny_crop_padded_not_crashing(self):
        embedder = ColorHistEmbedder()
        for size in ((1, 1), (3, 2), (15, 7)):
            vector = embedder.embed(_crop(9, size=size))
            assert vector.shape == (176,)
            assert np.isfinite(vector).all()
            assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5

    def test_flat_crop_gives_zero_vector_not_nan(self):
        # A perfectly flat gray crop yields zero-valued histograms; the
        # embedder must still return a valid (zero) unit-safe vector.
        embedder = ColorHistEmbedder()
        flat = np.full((40, 20, 3), 128, dtype=np.uint8)
        vector = embedder.embed(flat)
        assert np.isfinite(vector).all()

    def test_none_and_malformed_crops(self):
        embedder = ColorHistEmbedder()
        assert np.array_equal(embedder.embed(None), np.zeros(176, np.float32))
        assert np.array_equal(embedder.embed(np.zeros((0, 0, 3))), np.zeros(176, np.float32))

    def test_batch_shape(self):
        embedder = ColorHistEmbedder()
        out = embed_batch(embedder, [_crop(1), _crop(2), _crop(3)])
        assert out.shape == (3, 176)
        assert out.dtype == np.float32
        assert abs(float(np.linalg.norm(out[0])) - 1.0) < 1e-5

    def test_embed_batch_empty(self):
        out = embed_batch(ColorHistEmbedder(), [])
        assert out.shape == (0, 176)


class TestBuildEmbedder:
    def test_auto_without_weights_uses_colorhist(self, settings):
        embedder, reason = build_embedder(settings)
        assert isinstance(embedder, ColorHistEmbedder)
        assert "colorhist" in reason
        assert osnet_status(settings)[0] is False

    def test_explicit_colorhist(self, settings):
        settings = Settings(data_dir=settings.data_dir, reid_embedder="colorhist")
        embedder, reason = build_embedder(settings)
        assert isinstance(embedder, ColorHistEmbedder)
        assert "colorhist" in reason

    def test_explicit_osnet_without_weights_is_none(self, settings):
        settings = Settings(data_dir=settings.data_dir, reid_embedder="osnet")
        embedder, reason = build_embedder(settings)
        assert embedder is None
        assert "osnet" in reason

    def test_explicit_osnet_with_weights(self, settings, tmp_path):
        pytest.importorskip("torch")
        weights = settings.data_dir / "models" / "osnet_x0_25.pth"
        weights.parent.mkdir(parents=True)
        _save_random_state_dict(weights)
        settings = Settings(data_dir=settings.data_dir, reid_embedder="osnet")
        embedder, reason = build_embedder(settings)
        assert isinstance(embedder, OsNetEmbedder)
        assert "osnet" in reason
        assert osnet_status(settings)[0] is True


class TestOsNetEmbedder:
    @pytest.fixture(autouse=True)
    def _require_torch(self):
        pytest.importorskip("torch")

    def test_random_init_forward_shape_512(self, settings):
        embedder = OsNetEmbedder(None, settings)  # random weights, architecture only
        assert embedder.kind == "osnet_x0_25"
        assert embedder.dim == OSNET_DIM == 512
        assert embedder.available
        vector = embedder.embed(_crop(11))
        assert vector.shape == (512,)
        assert vector.dtype == np.float32
        assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-4
        assert embedder.available_reason.startswith("osnet model loaded")

    def test_batch_forward_shape(self, settings):
        embedder = OsNetEmbedder(None, settings)
        out = embedder.batch([_crop(1), _crop(2), _crop(3)])
        assert out.shape == (3, 512)

    def test_tolerant_state_dict_loader(self, settings, tmp_path):
        import torch

        from nanovision.reid.embedder import _build_osnet_module

        model = _build_osnet_module(torch)(num_classes=1000)
        state = model.state_dict()
        # Torchreid-style nesting + module. prefix + a classifier trained for
        # a different class count + an unknown key: loader must match the
        # backbone and skip the rest with a warning (never raise).
        checkpoint = {
            "state_dict": {
                **{f"module.{k}": v for k, v in state.items() if not k.startswith("classifier.")},
                "classifier.weight": torch.zeros(751, 512),
                "classifier.bias": torch.zeros(751),
                "fc.9.weight": torch.zeros(3, 3),
            }
        }
        matched, skipped = load_osnet_weights(model, checkpoint)
        assert matched > 0
        assert any(k.startswith("classifier.") for k in skipped)
        assert "fc.9.weight" in skipped

        weights_file = tmp_path / "osnet_x0_25.pth"
        torch.save(checkpoint, weights_file)
        embedder = OsNetEmbedder(weights_file, settings)
        assert embedder.available
        vector = embedder.embed(_crop(4))
        assert vector.shape == (512,)

    def test_unavailable_when_weights_missing(self, settings, tmp_path):
        embedder = OsNetEmbedder(tmp_path / "nope" / "osnet_x0_25.pth", settings)
        assert embedder.available is False
        assert "missing" in embedder.available_reason
        with pytest.raises(RuntimeError, match="weights missing"):
            embedder.embed(_crop(2))


def _save_random_state_dict(path) -> None:
    """Persist a random-init osnet_x0_25 state dict (weight-shaped sanity)."""
    import torch

    from nanovision.reid.embedder import _build_osnet_module

    model = _build_osnet_module(torch)(num_classes=1000)
    torch.save(model.state_dict(), path)
