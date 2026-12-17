"""Person appearance embedders for the ReID subsystem.

An embedder turns a BGR person crop into a fixed-size, L2-normalized float32
vector suitable for cosine-similarity search. Two implementations ship:

- :class:`ColorHistEmbedder` (``kind="colorhist_v1"``, dim 176) — a
  deterministic, dependency-free (cv2 + numpy) appearance descriptor built
  from band-wise HSV color statistics, band-wise gradient orientation and a
  handful of global statistics. Always available; used as the fallback when
  OSNet weights are missing.
- :class:`OsNetEmbedder` (``kind="osnet_x0_25"``, dim 512) — the OSNet x0.25
  architecture with torchreid-published weights loaded lazily from
  ``data/models/osnet_x0_25.pth``. Unavailable (with a clear reason) when the
  weights file is missing or torch is not importable.

Attribution: the OSNet implementation below is **adapted from**
``docs/references/osnet_torchreid_reference.py`` — KaiyangZhou/deep-person-reid,
file ``torchreid/models/osnet.py`` (MIT license, see
``docs/references/LICENSE.torchreid``). Class/layer/parameter names are kept
torchreid-compatible so published ``osnet_x0_25`` checkpoints load directly.
The AGPL-licensed boxmot variant in the same reference directory was **not**
used.

Vector layout of ``colorhist_v1`` (exactly 176 dims, deterministic):

- 3 horizontal bands (head / torso / legs) x 48 = 144 dims: a 2D HSV
  histogram with 16 hue x 3 saturation bins per band, L1-normalized per band.
  (The nominal 16x4x4x3 lattice of the spec would yield 768 dims; it is
  reduced to hit the ≈176-dim contract — hue carries most of the identity
  signal, saturation is kept at 3 bins, and value is folded into the global
  statistics below.)
- 3 bands x 9 = 27 dims: magnitude-weighted gradient-orientation histogram
  per band over [0, pi), L1-normalized per band.
- 5 global statistics: mean V, std V, mean S (each /255), edge density
  (mean gradient magnitude /255, clamped to [0, 1]) and head-to-overall
  brightness ratio (clamped, halved to [0, 1]).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from nanovision.inference.device import resolve_torch_device

logger = logging.getLogger(__name__)

__all__ = [
    "ColorHistEmbedder",
    "OsNetEmbedder",
    "PersonEmbedder",
    "build_embedder",
    "embed_batch",
    "load_osnet_weights",
    "osnet_status",
    "torch_available",
]

OSNET_WEIGHTS_NAME = "osnet_x0_25.pth"
OSNET_KIND = "osnet_x0_25"
OSNET_DIM = 512
COLORHIST_KIND = "colorhist_v1"
COLORHIST_DIM = 176

#: Input resolution for OSNet (height, width), torchreid's person-crop norm.
OSNET_INPUT_SIZE = (256, 128)
#: ImageNet channel statistics used by torchreid's default test transform.
OSNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
OSNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
#: Letterbox padding value in 0..255 pixel space (YOLO convention).
OSNET_PAD_VALUE = 114.0


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class PersonEmbedder(Protocol):
    """Anything that maps a BGR person crop to an L2-normalized vector."""

    kind: str
    dim: int

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Return a ``float32`` vector of length ``dim`` (L2-normalized)."""
        ...


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return ``vector`` as float32 scaled to unit L2 norm (zeros stay zeros)."""
    vec = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0 or not np.isfinite(norm):
        return np.zeros_like(vec)
    return vec / norm


def embed_batch(embedder: PersonEmbedder, crops: list[np.ndarray]) -> np.ndarray:
    """Embed several crops, using ``embedder.batch`` when available.

    Returns an ``(N, dim)`` float32 array. Implementations may override
    ``batch`` for a single fused forward pass; the fallback loops ``embed``.
    """
    dim = int(getattr(embedder, "dim", 0) or 0)
    if not crops:
        return np.zeros((0, dim), dtype=np.float32)
    batch = getattr(embedder, "batch", None)
    if callable(batch):
        try:
            out = np.asarray(batch(crops), dtype=np.float32)
            if out.ndim == 2 and out.shape[0] == len(crops):
                return out
        except Exception:
            logger.exception("embedder batch() failed; falling back to per-crop embed")
    rows = [np.asarray(embedder.embed(crop), dtype=np.float32).ravel() for crop in crops]
    if rows and dim <= 0:
        dim = rows[0].shape[0]
    out = np.zeros((len(rows), dim), dtype=np.float32)
    for i, row in enumerate(rows):
        out[i, : min(dim, row.shape[0])] = row[:dim]
    return out


# ---------------------------------------------------------------------------
# Color histogram embedder (always available, deterministic)
# ---------------------------------------------------------------------------


def _prepare_band_crop(crop_bgr: np.ndarray | None) -> np.ndarray | None:
    """Validate/normalize a crop: 3-channel, padded to >= 8x16, height <= 128."""
    if crop_bgr is None:
        return None
    arr = np.asarray(crop_bgr)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[:, :, :3]
    height, width = arr.shape[:2]
    if height < 1 or width < 1:
        return None
    min_h, min_w = 16, 8
    if height < min_h or width < min_w:
        # Replicate-pad so tiny crops keep their colors instead of going black.
        arr = cv2_copymakeborder(arr, target_h=max(height, min_h), target_w=max(width, min_w))
    if arr.shape[0] > 128:
        scale = 128.0 / arr.shape[0]
        new_w = max(1, int(round(arr.shape[1] * scale)))
        arr = cv2_resize(arr, (new_w, 128))
    return arr


def _cv2():
    """Lazy cv2 import (keeps module import cheap when the vision stack moves)."""
    import cv2

    return cv2


def cv2_copymakeborder(arr: np.ndarray, *, target_h: int, target_w: int) -> np.ndarray:
    cv2 = _cv2()
    h, w = arr.shape[:2]
    return cv2.copyMakeBorder(arr, 0, target_h - h, 0, target_w - w, cv2.BORDER_REPLICATE)


def cv2_resize(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return _cv2().resize(arr, size, interpolation=_cv2().INTER_AREA)


class ColorHistEmbedder:
    """Deterministic HSV + gradient appearance descriptor (dim 176).

    Pure cv2/numpy, no randomness and no learned weights, so embeddings are
    reproducible across processes on the same input crop. Robust to small
    crops: anything below 8x16 pixels is replicate-padded up to the minimum.
    """

    kind = COLORHIST_KIND
    dim = COLORHIST_DIM

    HUE_BINS = 16
    SAT_BINS = 3
    ORIENT_BINS = 9
    BAND_COUNT = 3

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Return the 176-dim L2-normalized descriptor for one BGR crop."""
        img = _prepare_band_crop(crop_bgr)
        if img is None:
            return np.zeros(self.dim, dtype=np.float32)
        cv2 = _cv2()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0].astype(np.float32)
        sat = hsv[:, :, 1].astype(np.float32)
        val = hsv[:, :, 2].astype(np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        orient = np.abs(np.arctan2(gy, gx)).astype(np.float32)  # [0, pi)

        height = img.shape[0]
        thirds = (height // self.BAND_COUNT, (2 * height) // self.BAND_COUNT)
        bounds = [(0, thirds[0]), (thirds[0], thirds[1]), (thirds[1], height)]

        feats: list[np.ndarray] = []
        for r0, r1 in bounds:
            band_hue = hue[r0:r1].ravel()
            band_sat = sat[r0:r1].ravel()
            hist, _, _ = np.histogram2d(
                band_hue,
                band_sat,
                bins=[self.HUE_BINS, self.SAT_BINS],
                range=[[0.0, 180.0], [0.0, 256.0]],
            )
            feats.append(_l1(hist.ravel()))
            band_mag = mag[r0:r1].ravel()
            band_orient = orient[r0:r1].ravel()
            ohist, _ = np.histogram(
                band_orient,
                bins=self.ORIENT_BINS,
                range=(0.0, float(np.pi)),
                weights=band_mag,
            )
            feats.append(_l1(ohist))

        head_mean_v = float(val[: max(thirds[0], 1)].mean())
        overall_mean_v = max(float(val.mean()), 1.0)
        stats = np.array(
            [
                float(val.mean()) / 255.0,
                float(val.std()) / 255.0,
                float(sat.mean()) / 255.0,
                min(1.0, float(mag.mean()) / 255.0),
                min(1.0, max(0.0, head_mean_v / overall_mean_v)),
            ],
            dtype=np.float32,
        )
        feats.append(stats)
        return _l2_normalize(np.concatenate(feats))

    def batch(self, crops: list[np.ndarray]) -> np.ndarray:
        """Embed several crops (loop; the descriptor has no state to fuse)."""
        return np.stack([self.embed(c) for c in crops], axis=0).astype(np.float32)


def _l1(hist: np.ndarray) -> np.ndarray:
    """L1-normalize a histogram (all-zero histograms stay all-zero)."""
    arr = np.asarray(hist, dtype=np.float32).ravel()
    total = float(arr.sum())
    if total > 0.0:
        return arr / np.float32(total)
    return arr


# ---------------------------------------------------------------------------
# OSNet x0.25 (torchreid adaptation, MIT — see module docstring)
# ---------------------------------------------------------------------------


def torch_available() -> bool:
    """Return True when torch imports (checked lazily, cached by importlib)."""
    try:
        _import_torch()
        return True
    except Exception:
        return False


def _import_torch():
    import torch

    return torch


def osnet_weights_path(settings) -> Path:
    """Path of the expected OSNet x0.25 checkpoint under the data dir."""
    models_dir = getattr(settings, "models_dir", None) or Path("data/models")
    return Path(str(models_dir)) / OSNET_WEIGHTS_NAME


def osnet_status(settings) -> tuple[bool, str]:
    """Return ``(available, reason)`` for OSNet weights + torch in this process."""
    weights = osnet_weights_path(settings)
    if not weights.is_file():
        return False, (
            f"osnet weights missing: {weights} "
            "(run `python -m nanovision.reid.download` to fetch them)"
        )
    if not torch_available():
        return False, "torch is not importable in this environment"
    return True, f"osnet weights present: {weights}"


# -- Architecture (adapted from torchreid osnet.py; names kept compatible) ---


def _build_osnet_module(torch):
    """Define the OSNet modules against the live torch module.

    Kept in a factory so importing this file never imports torch. The class
    and attribute names below MUST match torchreid's ``osnet.py`` exactly —
    published checkpoints key on them.
    """
    from torch import nn
    from torch.nn import functional as F  # noqa: F401  (used by OSBlock forward)

    class ConvLayer(nn.Module):
        """Convolution layer (conv + bn + relu) — torchreid-compatible."""

        def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, groups=1):
            super().__init__()
            self.conv = nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
                groups=groups,
            )
            self.bn = nn.BatchNorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        """1x1 convolution + bn + relu."""

        def __init__(self, in_ch, out_ch, stride=1, groups=1):
            super().__init__()
            self.conv = nn.Conv2d(
                in_ch, out_ch, 1, stride=stride, padding=0, bias=False, groups=groups
            )
            self.bn = nn.BatchNorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        """1x1 convolution + bn (no non-linearity)."""

        def __init__(self, in_ch, out_ch, stride=1):
            super().__init__()
            self.conv = nn.Conv2d(in_ch, out_ch, 1, stride=stride, padding=0, bias=False)
            self.bn = nn.BatchNorm2d(out_ch)

        def forward(self, x):
            return self.bn(self.conv(x))

    class LightConv3x3(nn.Module):
        """Lightweight 3x3 block: 1x1 (linear) + depthwise 3x3 (nonlinear)."""

        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False)
            self.conv2 = nn.Conv2d(
                out_ch, out_ch, 3, stride=1, padding=1, bias=False, groups=out_ch
            )
            self.bn = nn.BatchNorm2d(out_ch)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class ChannelGate(nn.Module):
        """Channel-wise gate conditioned on the global average pool."""

        def __init__(self, in_ch, num_gates=None, reduction=16):
            super().__init__()
            if num_gates is None:
                num_gates = in_ch
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(in_ch, in_ch // reduction, kernel_size=1, bias=True, padding=0)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(in_ch // reduction, num_gates, kernel_size=1, bias=True, padding=0)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x):
            input_x = x
            x = self.global_avgpool(x)
            x = self.relu(self.fc1(x))
            x = self.gate_activation(self.fc2(x))
            return input_x * x

    class OSBlock(nn.Module):
        """Omni-scale feature learning block (torchreid-compatible)."""

        def __init__(self, in_ch, out_ch, bottleneck_reduction=4):
            super().__init__()
            mid_ch = out_ch // bottleneck_reduction
            self.conv1 = Conv1x1(in_ch, mid_ch)
            self.conv2a = LightConv3x3(mid_ch, mid_ch)
            self.conv2b = nn.Sequential(LightConv3x3(mid_ch, mid_ch), LightConv3x3(mid_ch, mid_ch))
            self.conv2c = nn.Sequential(
                LightConv3x3(mid_ch, mid_ch),
                LightConv3x3(mid_ch, mid_ch),
                LightConv3x3(mid_ch, mid_ch),
            )
            self.conv2d = nn.Sequential(
                LightConv3x3(mid_ch, mid_ch),
                LightConv3x3(mid_ch, mid_ch),
                LightConv3x3(mid_ch, mid_ch),
                LightConv3x3(mid_ch, mid_ch),
            )
            self.gate = ChannelGate(mid_ch)
            self.conv3 = Conv1x1Linear(mid_ch, out_ch)
            self.downsample = None
            if in_ch != out_ch:
                self.downsample = Conv1x1Linear(in_ch, out_ch)

        def forward(self, x):
            identity = x
            x1 = self.conv1(x)
            x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1))
            x2 = x2 + self.gate(self.conv2c(x1)) + self.gate(self.conv2d(x1))
            x3 = self.conv3(x2)
            if self.downsample is not None:
                identity = self.downsample(identity)
            return F.relu(x3 + identity)

    class OSNet(nn.Module):
        """Omni-Scale Network (Zhou et al., ICCV 2019 / TPAMI 2021)."""

        def __init__(self, num_classes, blocks, layers, channels, feature_dim=512):
            super().__init__()
            num_blocks = len(blocks)
            if num_blocks != len(layers) or num_blocks != len(channels) - 1:
                raise ValueError("OSNet blocks/layers/channels mismatch")
            self.feature_dim = feature_dim
            self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = self._make_layer(blocks[0], layers[0], channels[0], channels[1], True)
            self.conv3 = self._make_layer(blocks[1], layers[1], channels[1], channels[2], True)
            self.conv4 = self._make_layer(blocks[2], layers[2], channels[2], channels[3], False)
            self.conv5 = Conv1x1(channels[3], channels[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = self._construct_fc_layer(self.feature_dim, channels[3])
            self.classifier = nn.Linear(self.feature_dim, num_classes)
            self._init_params()

        @staticmethod
        def _make_layer(block, layer, in_ch, out_ch, reduce_spatial_size):
            modules = [block(in_ch, out_ch)]
            for _ in range(1, layer):
                modules.append(block(out_ch, out_ch))
            if reduce_spatial_size:
                modules.append(nn.Sequential(Conv1x1(out_ch, out_ch), nn.AvgPool2d(2, stride=2)))
            return nn.Sequential(*modules)

        @staticmethod
        def _construct_fc_layer(fc_dims, input_dim):
            modules = [
                nn.Linear(input_dim, fc_dims),
                nn.BatchNorm1d(fc_dims),
                nn.ReLU(inplace=True),
            ]
            return nn.Sequential(*modules)

        def _init_params(self):
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    if m.weight is not None:
                        nn.init.constant_(m.weight, 1)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

        def featuremaps(self, x):
            x = self.conv1(x)
            x = self.maxpool(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            x = self.conv5(x)
            return x

        def forward(self, x):
            x = self.featuremaps(x)
            v = self.global_avgpool(x)
            v = v.view(v.size(0), -1)
            v = self.fc(v)
            if not self.training:
                return v  # eval mode: 512-d person features
            return self.classifier(v)

    def osnet_x0_25(num_classes=1000):
        """OSNet width x0.25: channels [16, 64, 96, 128], layers [2, 2, 2]."""
        return OSNet(
            num_classes,
            blocks=[OSBlock, OSBlock, OSBlock],
            layers=[2, 2, 2],
            channels=[16, 64, 96, 128],
        )

    return osnet_x0_25


def _torch_load(torch, path: Path):
    """Load a checkpoint safely; falls back to legacy unpickling if needed."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        # torchreid-era checkpoints may carry non-tensor scalars; the file is
        # user-provided (download CLI verifies keys), so allow full unpickling.
        logger.warning("safe torch.load failed for %s; retrying with weights_only=False", path)
        return torch.load(str(path), map_location="cpu", weights_only=False)


def _unwrap_state_dict(obj) -> dict | None:
    """Unwrap ``{'state_dict': ...}`` / ``{'model': ...}`` checkpoint nesting."""
    if not isinstance(obj, dict):
        return None
    for key in ("state_dict", "model"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner:
            return inner
    return obj


def load_osnet_weights(model, checkpoint) -> tuple[int, list[str]]:
    """Load torchreid weights into ``model`` tolerantly.

    Handles ``{'state_dict': ...}`` nesting, strips ``module.`` prefixes and
    ``classifier.*`` keys, and skips anything missing or shape-mismatched
    (e.g. checkpoints trained with a different class count). Returns
    ``(matched_count, skipped_keys)`` and warns about skipped keys.
    """
    state = _unwrap_state_dict(checkpoint)
    if state is None:
        return 0, ["<checkpoint is not a mapping>"]
    model_dict = model.state_dict()
    filtered: dict = {}
    skipped: list[str] = []
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("classifier."):
            skipped.append(key)
            continue
        target = model_dict.get(key)
        if target is None or tuple(target.shape) != tuple(value.shape):
            skipped.append(key)
            continue
        filtered[key] = value
    model.load_state_dict(filtered, strict=False)
    if not filtered:
        logger.warning(
            "osnet checkpoint matched 0 tensors; the model keeps random weights "
            "(skipped %d keys, e.g. %s)",
            len(skipped),
            skipped[:5],
        )
    elif skipped:
        logger.warning(
            "osnet checkpoint loaded %d tensors; skipped %d mismatched keys (e.g. %s)",
            len(filtered),
            len(skipped),
            skipped[:5],
        )
    return len(filtered), skipped


class OsNetEmbedder:
    """OSNet x0.25 person embedder (dim 512, ``kind="osnet_x0_25"``).

    Weights load lazily on first use from ``data/models/osnet_x0_25.pth``
    (torchreid's ``osnet_x0_25`` num_classes=1000 checkpoint). Pass
    ``weights_path=None`` for a random-initialized model (architecture tests
    only — not for real identification).

    ``available`` / ``available_reason`` report readiness without loading:
    unavailable when torch is missing, the weights file is missing, or a
    previous load attempt failed.
    """

    kind = OSNET_KIND
    dim = OSNET_DIM

    def __init__(self, weights_path: Path | str | None, settings=None) -> None:
        self._weights_path = Path(weights_path) if weights_path is not None else None
        self._settings = settings
        self._model = None
        self._device: object | None = None
        self._load_error: str | None = None
        self._forward_lock = threading.Lock()

    # -- readiness -----------------------------------------------------------

    @property
    def available(self) -> bool:
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        if self._weights_path is not None and not self._weights_path.is_file():
            return False
        return torch_available()

    @property
    def available_reason(self) -> str:
        if self._model is not None:
            device = getattr(self._device, "type", self._device) or "cpu"
            return f"osnet model loaded on {device}"
        if self._load_error is not None:
            return f"osnet load failed: {self._load_error}"
        if self._weights_path is not None and not self._weights_path.is_file():
            return (
                f"osnet weights missing: {self._weights_path} "
                "(run `python -m nanovision.reid.download`)"
            )
        if not torch_available():
            return "torch is not importable in this environment"
        return "osnet ready (weights load on first embed)"

    # -- loading -------------------------------------------------------------

    def _resolve_device(self):
        if self._settings is not None:
            try:
                return resolve_torch_device(self._settings)[1]
            except Exception:
                logger.exception("osnet device resolution failed; using cpu")
        return "cpu"

    def _ensure_loaded(self) -> None:
        """Lazily build + load the model (idempotent, thread-safe)."""
        if self._model is not None or self._load_error is not None:
            return
        if self._weights_path is not None and not self._weights_path.is_file():
            self._load_error = f"osnet weights missing: {self._weights_path}"
            return
        try:
            torch = _import_torch()
            builder = _build_osnet_module(torch)
            model = builder(num_classes=1000)
            if self._weights_path is not None:
                checkpoint = _torch_load(torch, self._weights_path)
                load_osnet_weights(model, checkpoint)
            else:
                logger.warning("osnet embedder built without weights (random init)")
            device = torch.device(self._resolve_device())
            model.to(device)
            model.eval()
            self._model = model
            self._device = device
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.exception("osnet weights failed to load from %s", self._weights_path)

    # -- preprocessing -------------------------------------------------------

    @staticmethod
    def _preprocess(crop_bgr: np.ndarray | None):
        """BGR crop -> normalized (1, 3, 256, 128) float tensor, or None."""
        if crop_bgr is None:
            return None
        arr = np.asarray(crop_bgr)
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
            return None
        cv2 = _cv2()
        arr = arr[:, :, :3]
        in_h, in_w = OSNET_INPUT_SIZE
        height, width = arr.shape[:2]
        scale = min(in_w / width, in_h / height)
        new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
        resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, left = max(0, (in_h - new_h) // 2), max(0, (in_w - new_w) // 2)
        canvas = np.full((in_h, in_w, 3), OSNET_PAD_VALUE, dtype=resized.dtype)
        canvas[top : top + new_h, left : left + new_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - OSNET_MEAN) / OSNET_STD
        return torch_module().from_numpy(rgb.transpose(2, 0, 1)[None]).float()

    # -- embedding -----------------------------------------------------------

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Embed one crop; returns a 512-dim L2-normalized float32 vector."""
        return self.batch([crop_bgr])[0]

    def batch(self, crops: list[np.ndarray]) -> np.ndarray:
        """Embed several crops in one forward pass (device lock held)."""
        self._ensure_loaded()
        if self._model is None:
            raise RuntimeError(self.available_reason)
        tensors = [self._preprocess(crop) for crop in crops]
        valid = [(i, t) for i, t in enumerate(tensors) if t is not None]
        out = np.zeros((len(crops), self.dim), dtype=np.float32)
        if not valid:
            return out
        torch = torch_module()
        batched = torch.cat([t for _, t in valid], dim=0)
        with self._forward_lock, torch.no_grad():
            feats = self._model(batched.to(self._device))
        feats = torch.nn.functional.normalize(feats.detach().float().cpu(), p=2, dim=1).numpy()
        for row, (index, _) in enumerate(valid):
            out[index] = feats[row]
        return out.astype(np.float32)


def torch_module():
    """Return the already-imported torch module (embeddings only run when loaded)."""
    return _import_torch()


# ---------------------------------------------------------------------------
# build_embedder
# ---------------------------------------------------------------------------


def build_embedder(settings) -> tuple[PersonEmbedder | None, str]:
    """Resolve ``NV_REID_EMBEDDER`` (``auto|osnet|colorhist``) to an embedder.

    Returns ``(embedder, reason)``; ``embedder`` is ``None`` when the
    requested embedder cannot be provided:

    - ``auto``: OSNet when torch + weights are present, else ColorHist.
    - ``osnet``: requires torch + ``data/models/osnet_x0_25.pth`` (no silent
      fallback to colorhist — the user asked for OSNet explicitly).
    - ``colorhist``: always available.
    """
    choice = str(getattr(settings, "reid_embedder", "auto") or "auto").strip().lower()
    weights = osnet_weights_path(settings)
    if choice == "colorhist":
        return ColorHistEmbedder(), "colorhist embedder selected (NV_REID_EMBEDDER=colorhist)"
    if choice == "osnet":
        available, reason = osnet_status(settings)
        if not available:
            return None, f"NV_REID_EMBEDDER=osnet but unavailable: {reason}"
        return OsNetEmbedder(weights, settings), f"osnet embedder selected ({reason})"
    # auto
    available, reason = osnet_status(settings)
    if available:
        return OsNetEmbedder(weights, settings), f"auto: {reason}"
    return ColorHistEmbedder(), f"auto: {reason}; using colorhist embedder"
