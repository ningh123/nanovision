"""Inference device resolution.

Resolves the torch compute device from :class:`~nanovision.config.Settings`.
The resolved value is one of ``"cpu"``, ``"mps"``, ``"cuda"``, ``"cuda:N"`` or
``"rocm"``. Torch is imported lazily *inside* the probe so that the server can
boot (and serve the REST API) on machines without a vision stack installed.

Results are memoized per requested value in a module-level cache; tests can
clear it with :func:`reset_torch_device_cache`.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

# Keys are the *requested* device strings ("auto", "cpu", "cuda", ...); values
# are (requested, resolved) tuples as returned by resolve_torch_device().
_cache: dict[str, tuple[str, str]] = {}
_cache_lock = threading.Lock()


def reset_torch_device_cache() -> None:
    """Clear memoized device resolutions. Intended for tests."""
    with _cache_lock:
        _cache.clear()


def _import_torch():
    """Import and return the torch module (lazy; may raise)."""
    import torch

    return torch


def _cuda_available(torch) -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # broken CUDA driver etc.
        return False


def _hip_available(torch) -> bool:
    try:
        return bool(getattr(torch.version, "hip", None))
    except Exception:
        return False


def _mps_available(torch) -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def _probe_auto(torch) -> str:
    """Pick the best available device: ROCm -> CUDA -> MPS -> CPU."""
    if _cuda_available(torch):
        if _hip_available(torch):
            return "rocm"
        return "cuda:0"
    if _mps_available(torch):
        return "mps"
    return "cpu"


def _explicit_available(torch, requested: str) -> bool:
    """Check that torch agrees an explicitly requested device is usable."""
    if requested == "cpu":
        return True
    if requested == "mps":
        return _mps_available(torch)
    if requested == "rocm":
        return _cuda_available(torch) and _hip_available(torch)
    if requested == "cuda" or requested.startswith("cuda:"):
        if not _cuda_available(torch):
            return False
        if ":" in requested:
            try:
                index = int(requested.split(":", 1)[1])
            except ValueError:
                return False
            try:
                return index < int(torch.cuda.device_count())
            except Exception:
                return False
        return True
    return False


def _resolve_uncached(requested: str) -> tuple[str, str]:
    # CPU never needs a torch probe: fast path that works without torch.
    if requested == "cpu":
        return requested, "cpu"
    try:
        torch = _import_torch()
    except Exception as exc:
        logger.warning("torch is unavailable (%s); inference falls back to CPU", exc)
        return requested, "cpu"

    if requested == "auto":
        return requested, _probe_auto(torch)

    if requested in ("cuda", "mps", "rocm") or requested.startswith("cuda:"):
        if _explicit_available(torch, requested):
            return requested, requested
        logger.warning("requested device %r is not available in this torch build; falling back to CPU", requested)
        return requested, "cpu"

    logger.warning("unknown device setting %r; probing automatically", requested)
    return requested, _probe_auto(torch)


def resolve_torch_device(settings) -> tuple[str, str]:
    """Resolve the inference device for ``settings``.

    Returns a ``(requested, resolved)`` tuple. ``requested`` is
    ``settings.device`` verbatim (lowercased); ``resolved`` is the device torch
    should actually use: ``"auto"`` probes CUDA -> ROCm -> MPS -> CPU, explicit
    settings pass through when torch agrees they are available, otherwise the
    result falls back to ``"cpu"`` with a logged warning.

    Results are cached per requested value; call :func:`reset_torch_device_cache`
    to invalidate.
    """
    requested = str(getattr(settings, "device", "auto") or "auto").strip().lower()
    with _cache_lock:
        cached = _cache.get(requested)
    if cached is not None:
        return cached
    result = _resolve_uncached(requested)
    with _cache_lock:
        _cache[requested] = result
    return result


def device_display_name(resolved: str) -> str:
    """Human-readable device name for the UI (e.g. ``"Apple MPS"``)."""
    value = (resolved or "cpu").strip().lower()
    if value == "mps":
        return "Apple MPS"
    if value.startswith("cuda"):
        return "CUDA GPU"
    if value == "rocm":
        return "AMD ROCm"
    return "CPU"


# ---------------------------------------------------------------------------
# Shared model-forward lock (worker-pool support)
# ---------------------------------------------------------------------------

_FORWARD_LOCKS: dict[str, threading.Lock] = {}
_FORWARD_LOCKS_GUARD = threading.Lock()


def device_forward_lock(resolved: str) -> threading.Lock | None:
    """Shared lock serializing model forward passes on non-CPU devices.

    MPS/CUDA forward passes are not thread-safe across model instances, so
    when analysis workers > 1 the pipeline wraps every ``model.forward``
    (primary + stage detectors) with this lock while JPEG encode, annotation
    and rule evaluation stay parallel. Returns ``None`` for CPU (no lock, no
    cost). One lock per resolved device string, shared by the whole process.
    """
    device = str(resolved or "cpu").strip().lower()
    if not device or device == "cpu":
        return None
    with _FORWARD_LOCKS_GUARD:
        lock = _FORWARD_LOCKS.get(device)
        if lock is None:
            lock = threading.Lock()
            _FORWARD_LOCKS[device] = lock
        return lock


def reset_forward_locks() -> None:
    """Drop memoized forward locks. Intended for tests."""
    with _FORWARD_LOCKS_GUARD:
        _FORWARD_LOCKS.clear()
