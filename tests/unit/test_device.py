"""Tests for nanovision.inference.device."""

import pytest

from nanovision.config import Settings
from nanovision.inference import device as device_mod
from nanovision.inference.device import (
    device_display_name,
    reset_torch_device_cache,
    resolve_torch_device,
)


def _settings(device: str) -> Settings:
    return Settings(device=device)


@pytest.fixture(autouse=True)
def _clean_cache():
    reset_torch_device_cache()
    yield
    reset_torch_device_cache()


def test_cpu_fast_path_needs_no_torch(monkeypatch):
    # Even with torch import broken, "cpu" must resolve without probing.
    def _fail():
        raise ImportError("torch not installed")

    monkeypatch.setattr(device_mod, "_import_torch", _fail)
    assert resolve_torch_device(_settings("cpu")) == ("cpu", "cpu")


def test_auto_returns_valid_pair():
    requested, resolved = resolve_torch_device(_settings("auto"))
    assert requested == "auto"
    assert resolved in {"cpu", "mps", "cuda", "cuda:0", "rocm"}


def test_explicit_mps_passthrough():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this machine")
    assert resolve_torch_device(_settings("mps")) == ("mps", "mps")


def test_explicit_cuda_falls_back_to_cpu_without_torch(monkeypatch):
    def _fail():
        raise ImportError("no torch in this environment")

    monkeypatch.setattr(device_mod, "_import_torch", _fail)
    assert resolve_torch_device(_settings("cuda")) == ("cuda", "cpu")
    assert resolve_torch_device(_settings("cuda:0")) == ("cuda:0", "cpu")
    assert resolve_torch_device(_settings("rocm")) == ("rocm", "cpu")


def test_cache_hit_and_reset(monkeypatch):
    calls = {"count": 0}
    real_import = device_mod._import_torch

    def counting_import():
        calls["count"] += 1
        return real_import()

    monkeypatch.setattr(device_mod, "_import_torch", counting_import)
    resolve_torch_device(_settings("auto"))
    resolve_torch_device(_settings("auto"))
    resolve_torch_device(_settings("auto"))
    assert calls["count"] == 1  # memoized
    reset_torch_device_cache()
    resolve_torch_device(_settings("auto"))
    assert calls["count"] == 2  # cache cleared -> probed again


def test_display_names():
    assert device_display_name("mps") == "Apple MPS"
    assert device_display_name("cuda") == "CUDA GPU"
    assert device_display_name("cuda:1") == "CUDA GPU"
    assert device_display_name("rocm") == "AMD ROCm"
    assert device_display_name("cpu") == "CPU"
    assert device_display_name("") == "CPU"
    assert device_display_name(None) == "CPU"
