"""Test-only synthetic scenes rendered with numpy and OpenCV.

Each scene is a static pre-rendered background plus a handful of moving
sprites (persons, cars) driven by deterministic, wall-clock-paced motion
paths.  Sprites are drawn with anti-aliased OpenCV primitives and report
their exact pixel bounding box, which the scene converts into the
normalized ground-truth metadata consumed by the test ``MockDetector``
(:mod:`helpers.mock_detector`) — so the test pipeline produces realistic
detections without a neural network.  The product itself ships no synthetic
sources; ``tests/conftest.py`` registers this module's scenes as the
``synthetic`` source kind for the test session only.

All geometry is authored in normalized coordinates and converted to
pixels, so scenes render correctly at any frame size.  The background
(including baked-in sensor noise) is rendered once per ``(scene, size)``
pair and cached module-wide; a frame costs one background copy plus a
few small sprite draw calls, keeping per-frame cost well under 3 ms at
720p on a modern laptop.
"""

from __future__ import annotations

import logging
import math
import threading
import zlib
from collections.abc import Callable

import numpy as np

try:  # pragma: no cover - trivial import guard
    import cv2
except ImportError as _exc:  # pragma: no cover
    raise ImportError("synthetic scenes require opencv-python (pip install opencv-python)") from _exc

log = logging.getLogger(__name__)

LINE = cv2.LINE_AA

#: Available scene names (also exposed via :attr:`SyntheticSource.SCENES`).
SCENES = ["street", "parking", "lobby", "gate", "office", "yard", "warehouse"]

# ---------------------------------------------------------------------------
# Colors.  Authored in RGB for readability; converted to BGR at use sites.
# ---------------------------------------------------------------------------


def _C(r: int, g: int, b: int) -> tuple[int, int, int]:
    """Convert an RGB triple to the BGR tuple OpenCV expects."""
    return (int(b), int(g), int(r))


def _shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Darken a BGR color by ``factor`` (0..1)."""
    return tuple(max(0, min(255, int(round(c * factor)))) for c in color)


SHIRT_RGB = [
    (40, 60, 92),     # navy
    (0, 110, 118),    # teal
    (115, 32, 48),    # burgundy
    (108, 118, 60),   # olive
    (120, 126, 136),  # gray
    (208, 118, 38),   # orange
    (96, 62, 132),    # purple
    (200, 200, 205),  # white
]
PANTS_RGB = [
    (45, 48, 56),     # charcoal
    (30, 42, 64),     # navy
    (148, 138, 108),  # khaki
    (72, 92, 124),    # jeans
    (32, 32, 34),     # black
]
SKIN_RGB = [
    (235, 200, 172),
    (210, 162, 122),
    (160, 112, 82),
]
HAIR_RGB = [
    (36, 28, 24),
    (82, 56, 34),
    (152, 152, 156),
    (24, 20, 18),
]
CAR_RGB = [
    (226, 228, 232),  # white
    (172, 176, 182),  # silver
    (176, 44, 48),    # red
    (44, 74, 142),    # blue
    (62, 64, 70),     # dark gray
    (26, 27, 30),     # black
    (240, 192, 42),   # taxi yellow
    (74, 122, 74),    # green
]
BUILDING_RGB = [
    (150, 156, 166),
    (122, 130, 142),
    (168, 162, 150),
    (140, 146, 156),
    (108, 114, 124),
    (176, 172, 164),
]

GLASS = _C(140, 168, 196)
TIRE = _C(28, 28, 30)
HUB = _C(172, 174, 178)
SPOKE = _C(96, 98, 102)
SHOE = _C(28, 26, 26)
HEADLIGHT = _C(238, 240, 252)
TAILLIGHT = _C(52, 46, 214)
SHADOW_GRASS = _C(30, 30, 34)
HELMET = _C(250, 196, 40)        # hard-hat yellow (PPE demo)
HELMET_DARK = _C(196, 148, 26)
SMOKE = _C(168, 168, 174)        # cigarette smoke puff gray
CRATE_WOOD = _C(148, 104, 62)
CRATE_WOOD_DARK = _C(112, 78, 46)
CRATE_SLAT = _C(176, 132, 86)
FORKLIFT = _C(224, 132, 32)      # safety orange
BENCH_WOOD = _C(158, 118, 78)
SHELF_METAL = _C(120, 126, 138)


# ---------------------------------------------------------------------------
# Small drawing helpers
# ---------------------------------------------------------------------------


def _rect(img, x1, y1, x2, y2, color, thickness=-1) -> None:
    """Draw a rectangle with int-rounded coordinates."""
    cv2.rectangle(img, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color, thickness, LINE)


def _vgradient(w: int, h: int, top_rgb: tuple, bottom_rgb: tuple) -> np.ndarray:
    """Vertical gradient image (BGR) from ``top_rgb`` to ``bottom_rgb`` (RGB)."""
    top = np.array(_C(*top_rgb), dtype=np.float32)
    bottom = np.array(_C(*bottom_rgb), dtype=np.float32)
    rows = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1.0 - rows) + bottom[None, None, :] * rows
    return np.repeat(grad, w, axis=1).astype(np.uint8)


def _grain(img: np.ndarray, rng: np.random.Generator, sigma: float = 2.5) -> np.ndarray:
    """Bake subtle sensor noise into the background."""
    noise = rng.normal(0.0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _dashed_hline(img, y, x0, x1, color, dash, gap, thickness) -> None:
    """Horizontal dashed line (lane markings)."""
    x = int(x0)
    while x < x1:
        cv2.line(img, (x, int(y)), (int(min(x + dash, x1)), int(y)), color, int(thickness))
        x += int(dash + gap)


def _clouds(img, rng) -> None:
    """A few soft white cloud blobs in the sky area."""
    for _ in range(int(rng.integers(2, 4))):
        cx = int(rng.uniform(0.08, 0.92) * img.shape[1])
        cy = int(rng.uniform(0.05, 0.20) * img.shape[0])
        s = int(rng.uniform(0.035, 0.075) * img.shape[1])
        col = _C(242, 246, 250)
        for dx, dy, f in ((0, 0, 1.0), (-0.8, 0.18, 0.72), (0.85, 0.22, 0.62)):
            cv2.ellipse(
                img,
                (int(cx + dx * s), int(cy + dy * s)),
                (int(s * f), max(3, int(s * 0.42 * f))),
                0,
                0,
                360,
                col,
                -1,
                LINE,
            )


def _hedge_band(img, rng, y0, y1) -> None:
    """Green shrubbery band with blobby texture."""
    _rect(img, 0, y0, img.shape[1], y1, _C(64, 102, 58))
    n = max(6, int(img.shape[1] / 55))
    for _ in range(n):
        cx = int(rng.uniform(0, img.shape[1]))
        cy = int(rng.uniform(y0, y1))
        ax = int(rng.uniform(0.015, 0.045) * img.shape[1])
        ay = int(rng.uniform(0.25, 0.6) * max(4, (y1 - y0)))
        col = _C(52, 88, 48) if rng.random() < 0.5 else _C(82, 122, 66)
        cv2.ellipse(img, (cx, cy), (ax, ay), rng.uniform(-20, 20), 0, 360, col, -1, LINE)


def _pick(rng, palette):
    """Pick a deterministic color from a palette."""
    return palette[int(rng.integers(0, len(palette)))]


def _clip_bbox(x1, y1, x2, y2, size) -> tuple[float, float, float, float] | None:
    """Clip a pixel bbox to the canvas; None when (nearly) fully outside."""
    w, h = size
    cx1 = max(0.0, min(float(x1), float(w)))
    cy1 = max(0.0, min(float(y1), float(h)))
    cx2 = max(0.0, min(float(x2), float(w)))
    cy2 = max(0.0, min(float(y2), float(h)))
    if cx2 - cx1 < 1.0 or cy2 - cy1 < 1.0:
        return None
    return (cx1, cy1, cx2, cy2)


# ---------------------------------------------------------------------------
# Motion paths (deterministic, pure functions of time)
# ---------------------------------------------------------------------------


class _Path:
    """Base class for sprite motion paths (pixel domain)."""

    def moving(self, t: float) -> float:
        """Return walk/drive intensity 0..1 at time ``t`` (drives animation)."""
        return 1.0

    def heading(self, t: float) -> int:
        """Return -1, 0 or +1 for the horizontal facing (0 = unknown/static)."""
        p0 = self.position(t - 0.05)
        p1 = self.position(t + 0.05)
        if p0 is None or p1 is None:
            return 0
        return 1 if p1[0] >= p0[0] else -1

    def position(self, t: float) -> tuple[float, float] | None:
        """Return the (x, y) anchor at time ``t``, or None when hidden."""
        raise NotImplementedError


class _LinearWrap(_Path):
    """Constant-speed horizontal movement with wrap-around (traffic, walkers)."""

    def __init__(self, x0: float, y: float, speed: float, width: int, margin: int) -> None:
        self._x0 = float(x0)
        self._y = float(y)
        self._speed = float(speed)
        self._span = float(width) + 2.0 * margin
        self._margin = float(margin)

    def position(self, t):
        x = (self._x0 + self._speed * t) % self._span - self._margin
        return (x, self._y)

    def heading(self, t):
        return 1 if self._speed >= 0 else -1


class _PingPong(_Path):
    """Smooth back-and-forth movement between two anchors."""

    def __init__(self, a: tuple[float, float], b: tuple[float, float], period: float, phase: float = 0.0) -> None:
        self._a = (float(a[0]), float(a[1]))
        self._b = (float(b[0]), float(b[1]))
        self._period = max(0.1, float(period))
        self._phase = float(phase)

    def position(self, t):
        u = ((t / self._period) + self._phase) % 1.0
        tri = 1.0 - abs(2.0 * u - 1.0)  # 0 -> 1 -> 0 triangle wave
        s = tri * tri * (3.0 - 2.0 * tri)  # smoothstep easing
        return (
            self._a[0] + (self._b[0] - self._a[0]) * s,
            self._a[1] + (self._b[1] - self._a[1]) * s,
        )


class _Static(_Path):
    """Stationary anchor with optional subtle sway (standing persons)."""

    def __init__(self, x: float, y: float, sway: float = 0.0, rate: float = 0.9, move: float = 0.0) -> None:
        self._x = float(x)
        self._y = float(y)
        self._sway = float(sway)
        self._rate = float(rate)
        self._move = float(move)

    def position(self, t):
        return (self._x + math.sin(t * self._rate) * self._sway, self._y)

    def moving(self, t):
        return self._move

    def heading(self, t):
        return 0


class _PhasePath(_Path):
    """Looping piecewise path: move / pause / hide segments.

    ``phases`` is a list of tuples: ``("move", (x, y), seconds)`` continuing
    from the previous anchor (or the start position), ``("pause", seconds)``
    holding the current anchor, or ``("hide", seconds)`` with no sprite.
    Movement uses linear or smoothstep easing, chosen per path.
    """

    def __init__(self, start: tuple[float, float], phases: list, ease: str = "linear") -> None:
        self._segments: list[tuple[str, float, float, tuple[float, float], tuple[float, float]]] = []
        cur = (float(start[0]), float(start[1]))
        elapsed = 0.0
        for phase in phases:
            kind = phase[0]
            if kind == "move":
                target = (float(phase[1][0]), float(phase[1][1]))
                dur = float(phase[2])
                self._segments.append(("move", elapsed, dur, cur, target))
                cur = target
            elif kind == "pause":
                dur = float(phase[1])
                self._segments.append(("pause", elapsed, dur, cur, cur))
            elif kind == "hide":
                dur = float(phase[1])
                self._segments.append(("hide", elapsed, dur, cur, cur))
            else:  # pragma: no cover - programmer error
                raise ValueError(f"unknown phase kind: {kind!r}")
            elapsed += dur
        self._total = max(0.1, elapsed)
        self._ease = ease

    def position(self, t):
        tt = t % self._total
        for kind, t0, dur, a, b in self._segments:
            if tt < t0 + dur:
                if kind == "hide":
                    return None
                if kind == "pause":
                    return a
                u = (tt - t0) / max(dur, 1e-6)
                if self._ease == "smooth":
                    u = u * u * (3.0 - 2.0 * u)
                return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
        return self._segments[-1][4]  # loop seam: last segment's end anchor

    def moving(self, t):
        tt = t % self._total
        for kind, t0, dur, _a, _b in self._segments:
            if tt < t0 + dur:
                if kind == "move":
                    return 1.0
                if kind == "pause":
                    return 0.05
                return 0.0
        return 0.0


# ---------------------------------------------------------------------------
# Sprites
# ---------------------------------------------------------------------------


class _Sprite:
    """Base class for drawable moving objects with exact bounding boxes."""

    label = "sprite"
    #: Stage label vocabulary carried in ground truth.
    #: Emitted as the optional ``"labels"`` gt key ONLY when non-empty so the
    #: historical ground-truth format stays byte-compatible.
    labels: tuple[str, ...] = ()

    def __init__(self, conf: float) -> None:
        self.conf = float(conf)
        self.size: tuple[int, int] = (0, 0)  # assigned by _Scene after build

    def bbox(self, t: float) -> tuple[float, float, float, float] | None:
        """Pixel bbox at time ``t`` clipped to the canvas, or None if off-screen."""
        raise NotImplementedError

    def draw(self, img: np.ndarray, t: float) -> tuple[float, float, float, float] | None:
        raise NotImplementedError


class _Person(_Sprite):
    """Walking/standing person: head, torso capsule, swinging arms and legs."""

    label = "person"
    labels: tuple[str, ...] = ()  # plain persons carry no stage labels

    def __init__(self, path: _Path, height: float, shirt, pants, skin, hair, conf: float, shadow) -> None:
        super().__init__(conf)
        self.path = path
        self.height = float(height)
        self.shirt = tuple(shirt)
        self.shirt_dark = _shade(tuple(shirt), 0.6)
        self.pants = tuple(pants)
        self.skin = tuple(skin)
        self.skin_dark = _shade(tuple(skin), 0.78)
        self.hair = tuple(hair)
        self.shadow = tuple(shadow)
        self.step_rate = 8.5  # walk-cycle radians per second

    def _pose(self, t: float):
        pos = self.path.position(t)
        if pos is None:
            return None
        x, y = pos
        h = self.height
        swing = self.path.moving(t) * h * 0.13
        half_w = h * 0.17 + swing
        return x, y, h, swing, half_w

    def bbox(self, t):
        pose = self._pose(t)
        if pose is None:
            return None
        x, y, h, _swing, half_w = pose
        return _clip_bbox(x - half_w, y - h, x + half_w, y, self.size)

    def draw(self, img, t):
        pose = self._pose(t)
        if pose is None:
            return None
        x, y, h, swing, half_w = pose
        ix = int(round(x))
        iy = int(round(y))
        # Ground shadow grounds the figure visually.
        cv2.ellipse(img, (ix, iy), (max(2, int(half_w * 0.8)), max(2, int(h * 0.032))), 0, 0, 360, self.shadow, -1, LINE)

        head_r = max(2, int(round(h * 0.075)))
        head_cy = iy - int(round(h)) + head_r + 1
        sh_y = iy - int(round(h * 0.74))
        hip_y = iy - int(round(h * 0.46))
        tw = max(3, int(h * 0.13))  # torso thickness
        lw = max(2, int(h * 0.055))  # leg thickness
        aw = max(2, int(h * 0.038))  # arm thickness
        phase = t * self.step_rate

        # Legs (swing in antiphase) + shoes.
        for side in (0.0, math.pi):
            ph = phase + side
            fx = x + math.sin(ph) * swing
            lift = max(0.0, math.cos(ph)) * h * 0.055 * (swing / max(h * 0.13, 1e-6))
            fy = iy - int(round(lift))
            hx = ix + (lw if side == 0.0 else -lw)
            cv2.line(img, (hx, hip_y), (int(round(fx)), fy), self.pants, lw, LINE)
            cv2.circle(img, (int(round(fx)), fy - 1), max(1, int(lw * 0.65)), SHOE, -1, LINE)

        # Torso capsule with a darker outline for a bit of shading.
        cv2.line(img, (ix, sh_y), (ix, hip_y), self.shirt_dark, tw + 2, LINE)
        cv2.line(img, (ix, sh_y), (ix, hip_y), self.shirt, tw, LINE)

        # Arms swinging opposite to the legs.
        for side in (0.0, math.pi):
            ph = phase + side + math.pi
            ax = x + math.sin(ph) * swing * 0.7 + (1 if side == 0.0 else -1) * tw * 0.55
            ay = iy - h * 0.40 + math.cos(ph) * h * 0.02
            cv2.line(img, (ix, sh_y + tw // 3), (int(round(ax)), int(round(ay))), self.shirt_dark, aw, LINE)

        # Head: outline, skin, hair cap on top.
        cv2.circle(img, (ix, head_cy), head_r + 1, self.skin_dark, -1, LINE)
        cv2.circle(img, (ix, head_cy), head_r, self.skin, -1, LINE)
        cv2.ellipse(img, (ix, head_cy), (head_r, head_r), 0, 180, 360, self.hair, -1, LINE)
        return self.bbox(t)


class _SeatedPerson(_Sprite):
    """Person seated at a desk: head and torso only, bottom clipped at desk."""

    label = "person"

    def __init__(self, x: float, torso_bottom: float, height: float, shirt, skin, hair, conf: float) -> None:
        super().__init__(conf)
        self.x = float(x)
        self.bottom = float(torso_bottom)
        self.height = float(height)
        self.shirt = tuple(shirt)
        self.shirt_dark = _shade(tuple(shirt), 0.6)
        self.skin = tuple(skin)
        self.skin_dark = _shade(tuple(skin), 0.78)
        self.hair = tuple(hair)

    def bbox(self, t):
        half_w = self.height * 0.16
        return _clip_bbox(self.x - half_w, self.bottom - self.height, self.x + half_w, self.bottom, self.size)

    def draw(self, img, t):
        x = self.x + math.sin(t * 0.8) * 1.2  # subtle idle sway
        h = self.height
        tw = max(4, int(h * 0.22))
        head_r = max(3, int(h * 0.11))
        head_cy = int(round(self.bottom - h + head_r + 1))
        sh_y = int(round(self.bottom - h * 0.62))
        bottom = int(round(self.bottom))
        ix = int(round(x))
        # Shoulders + torso.
        cv2.line(img, (ix, sh_y), (ix, bottom), self.shirt_dark, int(tw * 1.35) + 2, LINE)
        cv2.line(img, (ix, sh_y), (ix, bottom), self.shirt, int(tw * 1.35), LINE)
        # Head.
        cv2.circle(img, (ix, head_cy), head_r + 1, self.skin_dark, -1, LINE)
        cv2.circle(img, (ix, head_cy), head_r, self.skin, -1, LINE)
        cv2.ellipse(img, (ix, head_cy), (head_r, head_r), 0, 180, 360, self.hair, -1, LINE)
        return self.bbox(t)


class _Car(_Sprite):
    """Side-view car: chamfered body, cabin with glass, wheels with spin."""

    label = "car"
    labels: tuple[str, ...] = ()

    def __init__(self, path: _Path, length: float, body, conf: float, shadow) -> None:
        super().__init__(conf)
        self.path = path
        self.length = float(length)
        self.body = tuple(body)
        self.roof = _shade(tuple(body), 0.82)
        self.dark = _shade(tuple(body), 0.55)
        self.shadow = tuple(shadow)

    def _pose(self, t: float):
        pos = self.path.position(t)
        if pos is None:
            return None
        x, y = pos
        length = self.length
        half = length / 2.0
        wr = max(3.0, length * 0.085)  # wheel radius
        body_h = max(4.0, length * 0.20)
        cab_h = max(3.0, length * 0.14)
        body_bot = y - wr * 0.7
        body_top = body_bot - body_h
        cab_top = body_top - cab_h
        return x, y, half, wr, body_top, body_bot, cab_top, length

    def bbox(self, t):
        pose = self._pose(t)
        if pose is None:
            return None
        x, y, half, _wr, _body_top, _body_bot, cab_top, _length = pose
        return _clip_bbox(x - half, cab_top, x + half, y, self.size)

    def draw(self, img, t):
        pose = self._pose(t)
        if pose is None:
            return None
        x, y, half, wr, body_top, body_bot, cab_top, length = pose
        hd = self.path.heading(t)
        # Ground shadow.
        cv2.ellipse(img, (int(round(x)), int(round(y))), (max(3, int(half * 0.9)), max(2, int(wr * 0.45))), 0, 0, 360, self.shadow, -1, LINE)

        # Wheels first; the body overlaps their tops.
        spin = t * 9.0 * (1 if hd >= 0 else -1) if self.path.moving(t) > 0.05 else 0.0
        wheel_dx = length * 0.30
        for side in (-1.0, 1.0):
            wx = int(round(x + side * wheel_dx))
            wy = int(round(y - wr))
            r = int(round(wr))
            cv2.circle(img, (wx, wy), r, TIRE, -1, LINE)
            cv2.circle(img, (wx, wy), max(1, r // 2), HUB, -1, LINE)
            if spin:
                sx = int(round(math.cos(spin) * r * 0.8))
                sy = int(round(math.sin(spin) * r * 0.8))
                cv2.line(img, (wx - sx, wy - sy), (wx + sx, wy + sy), SPOKE, 1, LINE)

        # Body: chamfered rectangle.
        ch = max(2, int(length * 0.05))
        ix = int(round(x))
        hh = int(round(half))
        b_top, b_bot = int(round(body_top)), int(round(body_bot))
        pts = np.array(
            [
                [ix - hh + ch, b_top],
                [ix + hh - ch, b_top],
                [ix + hh, b_top + ch],
                [ix + hh, b_bot - ch],
                [ix + hh - ch, b_bot],
                [ix - hh + ch, b_bot],
                [ix - hh, b_bot - ch],
                [ix - hh, b_top + ch],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], self.body)
        cv2.polylines(img, [pts], True, self.dark, 1, LINE)

        # Cabin with glass and a center pillar.
        cab_l = ix - int(half * 0.58)
        cab_r = ix + int(half * 0.58)
        c_top = int(round(cab_top))
        cabin = np.array(
            [
                [cab_l, b_top],
                [cab_r, b_top],
                [cab_r - int(length * 0.09), c_top],
                [cab_l + int(length * 0.09), c_top],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [cabin], self.roof)
        glass = np.array(
            [
                [cab_l + int(length * 0.055), b_top - 1],
                [cab_r - int(length * 0.055), b_top - 1],
                [cab_r - int(length * 0.13), c_top + 1],
                [cab_l + int(length * 0.13), c_top + 1],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [glass], GLASS)
        cv2.line(img, (ix, c_top + 1), (ix, b_top - 1), self.roof, max(1, int(length * 0.02)))

        # Head- and taillights when the heading is known.
        if hd:
            ly = b_top + int((b_bot - b_top) * 0.35)
            lr = max(1, int(length * 0.02))
            front = ix + int(hd * (hh - length * 0.035))
            rear = ix - int(hd * (hh - length * 0.035))
            cv2.circle(img, (front, ly), lr, HEADLIGHT, -1, LINE)
            cv2.circle(img, (rear, ly), lr, TAILLIGHT, -1, LINE)
        return self.bbox(t)


class _HelmetPerson(_Person):
    """Worker wearing a yellow hard hat; ground truth carries ``["helmet"]``."""

    labels = ("helmet",)

    def draw(self, img, t):
        bbox = super().draw(img, t)
        pose = self._pose(t)
        if pose is None or bbox is None:
            return bbox
        x, y, h, _swing, _half_w = pose
        head_r = max(2, int(round(h * 0.075)))
        head_cy = int(round(y)) - int(round(h)) + head_r + 1
        # Dome + brim over the top half of the head.
        cv2.ellipse(img, (int(round(x)), head_cy), (head_r + 2, max(2, int(head_r * 0.9))), 0, 180, 360, HELMET, -1, LINE)
        _rect(img, x - head_r - 3, head_cy - 2, x + head_r + 3, head_cy, HELMET_DARK, -1)
        return bbox


class _SmokerPerson(_Person):
    """Stationary person with a gray smoke puff above the head."""

    labels = ("cigarette",)

    def draw(self, img, t):
        bbox = super().draw(img, t)
        pose = self._pose(t)
        if pose is None or bbox is None:
            return bbox
        x, y, h, _swing, _half_w = pose
        head_r = max(2, int(round(h * 0.075)))
        head_cy = int(round(y)) - int(round(h)) + head_r + 1
        for k in range(3):  # cheap drifting puffs
            r = max(1, int(head_r * (0.32 + 0.16 * k)))
            drift = math.sin(t * 1.3 + k) * head_r * 0.7
            cy = head_cy - head_r - int(h * 0.02) - int(k * r * 1.6)
            cv2.circle(img, (int(round(x + drift + k * 1.2)), cy), r, SMOKE, -1, LINE)
        return bbox


class _Motorcycle(_Sprite):
    """Side-view motorcycle with a rider: two wheels, frame, seated figure."""

    label = "motorcycle"
    labels: tuple[str, ...] = ()

    def __init__(self, path: _Path, length: float, body, rider, conf: float, shadow) -> None:
        super().__init__(conf)
        self.path = path
        self.length = float(length)
        self.body = tuple(body)
        self.rider = tuple(rider)
        self.rider_dark = _shade(tuple(rider), 0.7)
        self.shadow = tuple(shadow)

    def _pose(self, t: float):
        pos = self.path.position(t)
        if pos is None:
            return None
        x, y = pos
        length = self.length
        wr = max(3.0, length * 0.16)
        return x, y, wr

    def bbox(self, t):
        pose = self._pose(t)
        if pose is None:
            return None
        x, y, wr = pose
        top = y - wr - self.length * 0.42  # rider head height above the wheels
        return _clip_bbox(x - self.length / 2.0, top, x + self.length / 2.0, y, self.size)

    def draw(self, img, t):
        pose = self._pose(t)
        if pose is None:
            return None
        x, y, wr = pose
        length = self.length
        hd = self.path.heading(t)
        cv2.ellipse(img, (int(round(x)), int(round(y))), (max(3, int(length * 0.42)), max(2, int(wr * 0.4))), 0, 0, 360, self.shadow, -1, LINE)

        ix = int(round(x))
        iy = int(round(y))
        wr_i = int(round(wr))
        spin = t * 12.0 * (1 if hd >= 0 else -1) if self.path.moving(t) > 0.05 else 0.0
        wx = int(round(length * 0.34))
        for side in (-wx, wx):
            cv2.circle(img, (ix + side, iy - wr_i), wr_i, TIRE, -1, LINE)
            cv2.circle(img, (ix + side, iy - wr_i), max(1, wr_i // 2), HUB, -1, LINE)
            if spin:
                sx = int(round(math.cos(spin) * wr_i * 0.8))
                sy = int(round(math.sin(spin) * wr_i * 0.8))
                cv2.line(img, (ix + side - sx, iy - wr_i - sy), (ix + side + sx, iy - wr_i + sy), SPOKE, 1, LINE)

        # Frame + seat block between the wheels.
        _rect(img, ix - wx + 1, iy - wr_i * 1.6, ix + wx - 1, iy - wr_i * 0.7, self.body, -1)
        _rect(img, ix - wx * 0.7, iy - int(wr_i * 1.9), ix + wx * 0.9, iy - int(wr_i * 1.4), _shade(self.body, 0.8), -1)

        # Rider: torso leaning forward plus helmeted head above the seat.
        rider_h = max(4, int(length * 0.42))
        rx = ix - int(length * 0.04)
        shoulder_y = iy - int(wr_i * 1.9) - int(rider_h * 0.55)
        cv2.line(img, (rx, shoulder_y), (rx + int(length * 0.06), iy - int(wr_i * 1.5)), self.rider_dark, max(2, int(rider_h * 0.28)), LINE)
        cv2.line(img, (rx, shoulder_y), (rx + int(length * 0.08), iy - int(wr_i * 1.6)), self.rider, max(2, int(rider_h * 0.24)), LINE)
        head_r = max(2, int(rider_h * 0.22))
        head_cy = shoulder_y - head_r
        cv2.circle(img, (rx + int(length * 0.03), head_cy), head_r, self.rider, -1, LINE)
        cv2.ellipse(img, (rx + int(length * 0.03), head_cy), (head_r, head_r), 0, 180, 360, HELMET, -1, LINE)
        return self.bbox(t)


class _Crate(_Sprite):
    """Static wooden crate (object-left prop); COCO class ``backpack`` proxy."""

    label = "backpack"
    labels: tuple[str, ...] = ()

    def __init__(self, x: float, bottom: float, box_size: float, conf: float, label: str = "backpack") -> None:
        super().__init__(conf)
        self.x = float(x)
        self.bottom = float(bottom)
        self.box_size = float(box_size)
        self.label = label

    def bbox(self, t):
        half = self.box_size / 2.0
        return _clip_bbox(self.x - half, self.bottom - self.box_size, self.x + half, self.bottom, self.size)

    def draw(self, img, t):
        half = self.box_size / 2.0
        ix = int(round(self.x))
        top = int(round(self.bottom - self.box_size))
        bot = int(round(self.bottom))
        left, right = int(ix - half), int(ix + half)
        _rect(img, left, top, right, bot, CRATE_WOOD, -1)
        _rect(img, left, top, right, top + max(2, int(self.box_size * 0.1)), CRATE_SLAT, -1)
        _rect(img, left, bot - max(2, int(self.box_size * 0.1)), right, bot, CRATE_SLAT, -1)
        cv2.line(img, (left + 2, top + 2), (right - 2, bot - 2), CRATE_WOOD_DARK, max(1, int(self.box_size * 0.05)), LINE)
        cv2.line(img, (right - 2, top + 2), (left + 2, bot - 2), CRATE_WOOD_DARK, max(1, int(self.box_size * 0.05)), LINE)
        cv2.rectangle(img, (left, top), (right, bot), CRATE_WOOD_DARK, 2, LINE)
        return self.bbox(t)


# ---------------------------------------------------------------------------
# Scene backgrounds + sprite assembly
# ---------------------------------------------------------------------------


def _build_street(rng: np.random.Generator, w: int, h: int):
    """Dusk-free daytime street: sky, building strip, sidewalk, two-lane road."""
    horizon = int(h * 0.40)
    img = _vgradient(w, h, (88, 138, 196), (212, 230, 243))
    _clouds(img, rng)

    # Building strip above the horizon, with semi-random window grids.
    bx = -int(w * 0.03)
    limit = w + int(w * 0.02)
    while bx < limit:
        bw = int(w * rng.uniform(0.09, 0.16))
        bh = int(h * rng.uniform(0.10, 0.28))
        top = horizon - bh
        col = _C(*_pick(rng, BUILDING_RGB))
        _rect(img, bx, top, bx + bw, horizon, col)
        cv2.line(img, (bx, top), (bx + bw, top), _shade(col, 0.7), 2)
        ww = max(4, int(bw * 0.12))
        wh = max(4, int(h * 0.024))
        gx = int(ww * 1.8)
        gy = int(wh * 2.1)
        for wy in range(top + int(bh * 0.15), horizon - gy, gy):
            for wx in range(bx + int(bw * 0.10), bx + bw - ww, gx):
                if rng.random() < 0.85:
                    lit = rng.random() < 0.18
                    wc = _C(252, 218, 128) if lit else _C(66, 78, 96)
                    _rect(img, wx, wy, wx + ww, wy + wh, wc)
        bx += bw + int(w * rng.uniform(0.004, 0.02))

    # Sidewalk + curb.
    sw_bot = int(h * 0.50)
    _rect(img, 0, horizon, w, sw_bot, _C(188, 187, 183))
    for jx in range(0, w, max(40, int(w * 0.07))):
        cv2.line(img, (jx, horizon), (jx, sw_bot), _C(158, 158, 156), 1)
    curb = max(2, h // 240)
    _rect(img, 0, sw_bot - curb, w, sw_bot, _C(124, 126, 130))

    # Road with edge line and dashed center line.
    _rect(img, 0, sw_bot, w, h, _C(54, 56, 60))
    cv2.line(img, (0, int(h * 0.545)), (w, int(h * 0.545)), _C(96, 98, 102), max(2, h // 360))
    _dashed_hline(img, int(h * 0.72), 0, w, _C(228, 224, 212), dash=int(w * 0.04), gap=int(w * 0.03), thickness=max(3, h // 200))

    img = _grain(img, rng, 2.5)

    sprites = [
        _Car(  # far lane, right -> left
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.665), -0.115 * w, w, int(0.22 * w)),
            length=0.135 * w,
            body=_C(*_pick(rng, CAR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _Car(  # near lane, left -> right
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.90), 0.235 * w, w, int(0.28 * w)),
            length=0.215 * w,
            body=_C(*_pick(rng, CAR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _Person(
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.487), 0.052 * w, w, int(0.12 * w)),
            height=0.165 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _Person(
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.470), -0.045 * w, w, int(0.12 * w)),
            height=0.155 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
    ]
    return img, sprites


def _build_parking(rng: np.random.Generator, w: int, h: int):
    """Parking lot: hedge, painted bay rows, poles; parked + driving cars, walker."""
    img = _vgradient(w, h, (96, 98, 102), (66, 68, 72))
    _hedge_band(img, rng, 0, int(h * 0.10))
    cv2.line(img, (0, int(h * 0.10)), (w, int(h * 0.10)), _C(58, 60, 64), 2)

    white = _C(232, 232, 226)
    for yy in (0.155, 0.435, 0.615, 0.895):
        cv2.line(img, (int(w * 0.02), int(yy * h)), (int(w * 0.98), int(yy * h)), white, max(2, h // 300))
    for row in ((0.155, 0.435, 0.08), (0.615, 0.895, 0.13)):
        y0, y1, x_start = row
        x = x_start
        while x < 0.96:
            cv2.line(img, (int(x * w), int(y0 * h)), (int(x * w), int(y1 * h)), white, max(2, h // 320))
            x += 0.105

    # Light poles along the hedge line.
    for px in (0.16, 0.84):
        cv2.line(img, (int(px * w), int(h * 0.015)), (int(px * w), int(h * 0.10)), _C(122, 124, 128), 3, LINE)
        _rect(img, px * w - int(w * 0.008), h * 0.008, px * w + int(w * 0.008), h * 0.024, _C(212, 212, 200))

    img = _grain(img, rng, 3.0)

    sprites = []
    bay_centers = [0.135 + i * 0.105 for i in range(8)]
    slots = sorted(rng.choice(len(bay_centers), size=3, replace=False).tolist())
    for idx in slots:
        sprites.append(
            _Car(
                _Static(bay_centers[idx] * w, int(h * 0.428)),
                length=0.115 * w,
                body=_C(*_pick(rng, CAR_RGB)),
                conf=0.9 + rng.random() * 0.09,
                shadow=_C(42, 44, 48),
            )
        )
    sprites.append(
        _Car(  # slow crossing car in the middle aisle
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.585), 0.055 * w, w, int(0.25 * w)),
            length=0.17 * w,
            body=_C(*_pick(rng, CAR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(42, 44, 48),
        )
    )
    sprites.append(
        _Person(
            _PingPong((0.16 * w, int(h * 0.945)), (0.84 * w, int(h * 0.945)), period=16.0),
            height=0.17 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(46, 48, 52),
        )
    )
    return img, sprites


def _build_lobby(rng: np.random.Generator, w: int, h: int):
    """Indoor lobby: tiled floor, reception desk, double door, plants."""
    wall_h = int(h * 0.32)
    img = _vgradient(w, h, (208, 211, 216), (222, 220, 214))
    _rect(img, 0, wall_h, w, h, _C(216, 213, 205))
    _rect(img, 0, wall_h - max(3, h // 160), w, wall_h, _C(150, 148, 144))

    # Floor tile grid.
    tile = _C(196, 193, 186)
    for jx in range(0, w, max(50, int(w * 0.09))):
        cv2.line(img, (jx, wall_h), (jx, h), tile, 1)
    for jy in range(wall_h, h, max(40, int(h * 0.09))):
        cv2.line(img, (0, jy), (w, jy), tile, 1)

    # Double door on the back wall.
    dx0, dx1 = int(w * 0.28), int(w * 0.44)
    _rect(img, dx0 - 3, h * 0.07 - 3, dx1 + 3, wall_h - 2, _C(96, 100, 106))
    _rect(img, dx0, h * 0.07, dx0 + (dx1 - dx0) // 2 - 2, wall_h - 4, _C(70, 84, 100))
    _rect(img, dx0 + (dx1 - dx0) // 2 + 2, h * 0.07, dx1, wall_h - 4, _C(70, 84, 100))
    for px in (dx0 + (dx1 - dx0) // 2 - 6, dx0 + (dx1 - dx0) // 2 + 6):
        cv2.circle(img, (px, int(h * 0.20)), 2, _C(210, 210, 215), -1, LINE)

    # Reception desk.
    _rect(img, w * 0.52, h * 0.38, w * 0.88, h * 0.52, _C(140, 96, 62))
    _rect(img, w * 0.50, h * 0.34, w * 0.90, h * 0.385, _C(186, 156, 118))
    cv2.line(img, (int(w * 0.52), int(h * 0.45)), (int(w * 0.88), int(h * 0.45)), _C(118, 80, 52), 2)
    _rect(img, w * 0.52, h * 0.52, w * 0.88, h * 0.535, _C(176, 174, 168))

    # Potted plants at both ends.
    for cx in (0.05, 0.95):
        px = int(cx * w)
        pot = np.array(
            [
                [px - int(w * 0.022), int(h * 0.30)],
                [px + int(w * 0.022), int(h * 0.30)],
                [px + int(w * 0.016), int(h * 0.345)],
                [px - int(w * 0.016), int(h * 0.345)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pot], _C(122, 74, 60))
        for _ in range(6):
            lx = px + int(rng.uniform(-0.028, 0.028) * w)
            ly = int(rng.uniform(0.16, 0.29) * h)
            cv2.ellipse(img, (lx, ly), (int(w * 0.016), int(h * 0.035)), rng.uniform(-40, 40), 0, 360, _C(64, 118, 56), -1, LINE)

    img = _grain(img, rng, 2.0)

    def _person(path, height):
        return _Person(
            path,
            height=height,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(164, 162, 156),
        )

    sprites = [
        _person(_Static(0.68 * w, int(h * 0.575), sway=1.2, move=0.05), height=0.19 * h),  # dwell demo
        _person(_LinearWrap(0.10 * w, int(h * 0.64), 0.055 * w, w, int(0.12 * w)), height=0.20 * h),
        _person(_PingPong((0.10 * w, int(h * 0.86)), (0.92 * w, int(h * 0.50)), period=13.0), height=0.21 * h),
    ]
    return img, sprites


def _build_gate(rng: np.random.Generator, w: int, h: int):
    """Fence with a gate opening; pedestrian crossing a painted line every ~8s."""
    img = _vgradient(w, h, (168, 205, 232), (214, 228, 240))

    # Distant road behind the fence (occasional passing car).
    _rect(img, 0, h * 0.16, w, h * 0.30, _C(88, 90, 94))
    _dashed_hline(img, h * 0.23, 0, w, _C(200, 200, 195), dash=int(w * 0.03), gap=int(w * 0.025), thickness=2)

    # Hedge band.
    _hedge_band(img, rng, h * 0.30, h * 0.38)

    # Fence: vertical bars + rails, with a gate opening (gap) in the middle.
    bar_gap = max(10, w // 90)
    gate_l, gate_r = int(w * 0.40), int(w * 0.56)
    bar_col = _C(138, 140, 146)
    rail_col = _C(118, 120, 126)
    for bx in range(0, w, bar_gap):
        if gate_l <= bx <= gate_r:
            continue
        cv2.line(img, (bx, int(h * 0.24)), (bx, int(h * 0.62)), bar_col, 3, LINE)
    for y, segs in ((0.30, ((0, gate_l), (gate_r, w))), (0.56, ((0, gate_l), (gate_r, w)))):
        for x0, x1 in segs:
            cv2.line(img, (x0, int(y * h)), (x1, int(y * h)), rail_col, 4)
    for px in (gate_l, gate_r):  # gate posts
        cv2.line(img, (px, int(h * 0.22)), (px, int(h * 0.62)), _C(104, 106, 112), 6, LINE)

    # Concrete foreground with expansion joints and a painted guide line.
    _rect(img, 0, h * 0.62, w, h, _C(152, 152, 148))
    for jx in range(int(w * 0.09), w, int(w * 0.18)):
        cv2.line(img, (jx, int(h * 0.62)), (jx, h), _C(130, 130, 128), 2)
    for _ in range(8):  # subtle stains
        cv2.ellipse(
            img,
            (int(rng.uniform(0, w)), int(rng.uniform(0.66, 0.95) * h)),
            (int(rng.uniform(0.02, 0.05) * w), int(rng.uniform(3, 8))),
            0,
            0,
            360,
            _C(140, 140, 138),
            -1,
            LINE,
        )
    cv2.line(img, (int(w * 0.665), int(h * 0.62)), (int(w * 0.665), h), _C(70, 200, 242), max(4, w // 220))

    img = _grain(img, rng, 2.5)

    sprites = [
        _Car(  # long wrap so it only passes occasionally
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.275), 0.16 * w, w, int(0.5 * w)),
            length=0.14 * w,
            body=_C(*_pick(rng, CAR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(60, 62, 66),
        ),
        _Person(  # approaches from the left every ~8s and crosses the painted line
            _PhasePath((0.03 * w, int(h * 0.80)), [("move", (0.97 * w, int(h * 0.80)), 5.6), ("hide", 2.4)], ease="linear"),
            height=0.22 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(110, 110, 108),
        ),
    ]
    return img, sprites


def _build_office(rng: np.random.Generator, w: int, h: int):
    """Open-plan office: windows, two desks with seated workers, one walker."""
    wall_h = int(h * 0.34)
    img = _vgradient(w, h, (216, 218, 224), (204, 206, 212))
    _rect(img, 0, wall_h, w, h, _C(96, 100, 112))
    _rect(img, 0, wall_h - max(3, h // 160), w, wall_h, _C(72, 74, 82))

    # Windows with frames and blind slats.
    for wx0, wx1 in ((0.06, 0.30), (0.68, 0.92)):
        x0, x1 = int(wx0 * w), int(wx1 * w)
        _rect(img, x0 - 3, h * 0.06 - 3, x1 + 3, h * 0.26 + 3, _C(112, 112, 118))
        _rect(img, x0, h * 0.06, x1, h * 0.26, _C(172, 200, 228))
        for sy in range(int(h * 0.09), int(h * 0.26), max(4, int(h * 0.03))):
            cv2.line(img, (x0, sy), (x1, sy), _C(150, 178, 206), 1)

    # Desks (surface + front panel), monitors, chairs.
    for dx0, dx1, mcx in ((0.10, 0.42, 0.26), (0.58, 0.90, 0.74)):
        _rect(img, dx0 * w, h * 0.44, dx1 * w, h * 0.465, _C(182, 150, 108))
        _rect(img, (dx0 + 0.01) * w, h * 0.465, (dx1 - 0.01) * w, h * 0.58, _C(160, 130, 92))
        _rect(img, mcx * w - w * 0.04, h * 0.33, mcx * w + w * 0.04, h * 0.42, _C(30, 32, 36))
        _rect(img, mcx * w - w * 0.034, h * 0.336, mcx * w + w * 0.034, h * 0.412, _C(122, 152, 182))
        cv2.line(img, (int(mcx * w), int(h * 0.42)), (int(mcx * w), int(h * 0.44)), _C(60, 62, 68), 3)
        _rect(img, mcx * w - w * 0.035, h * 0.30, mcx * w + w * 0.035, h * 0.44, _C(52, 54, 60))

    img = _grain(img, rng, 3.5)

    def _seated(cx_norm):
        return _SeatedPerson(
            cx_norm * w,
            torso_bottom=h * 0.44,
            height=0.17 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
        )

    walker = _Person(
        _PhasePath(
            (0.08 * w, int(h * 0.88)),
            [
                ("move", (0.45 * w, int(h * 0.88)), 2.4),
                ("pause", 1.4),
                ("move", (0.92 * w, int(h * 0.88)), 2.6),
                ("pause", 1.0),
                ("hide", 0.8),
            ],
            ease="smooth",
        ),
        height=0.22 * h,
        shirt=_C(*_pick(rng, SHIRT_RGB)),
        pants=_C(*_pick(rng, PANTS_RGB)),
        skin=_C(*_pick(rng, SKIN_RGB)),
        hair=_C(*_pick(rng, HAIR_RGB)),
        conf=0.9 + rng.random() * 0.09,
        shadow=_C(58, 60, 70),
    )
    sprites = [_seated(0.26), _seated(0.74), walker]
    return img, sprites


def _build_yard(rng: np.random.Generator, w: int, h: int):
    """Outdoor yard: fence, parked car, helmeted workers, one smoker, motorcycle."""
    horizon = int(h * 0.30)
    img = _vgradient(w, h, (98, 148, 202), (216, 232, 244))
    _clouds(img, rng)

    # Grassy ground with a dirt yard strip in the foreground.
    _rect(img, 0, horizon, w, h, _C(96, 138, 74))
    _rect(img, 0, int(h * 0.52), w, h, _C(148, 128, 102))
    for jx in range(int(w * 0.06), w, int(w * 0.13)):  # dirt strip texture
        cv2.line(img, (jx, int(h * 0.56)), (jx, int(h * 0.94)), _C(132, 114, 92), 2)
        cv2.line(img, (int(jx * 0.5), int(h * 0.60)), (int(jx * 0.5) + int(w * 0.05), int(h * 0.60)), _C(132, 114, 92), 1)

    # Hedge + fence line across the horizon with a slatted gate.
    _hedge_band(img, rng, horizon - int(h * 0.08), horizon)
    bar_gap = max(10, w // 80)
    bar_col = _C(140, 142, 148)
    for bx in range(0, w, bar_gap):
        cv2.line(img, (bx, int(h * 0.12)), (bx, horizon), bar_col, 3, LINE)
    cv2.line(img, (0, int(h * 0.16)), (w, int(h * 0.16)), _C(118, 120, 126), 4)
    cv2.line(img, (0, int(h * 0.24)), (w, int(h * 0.24)), _C(118, 120, 126), 4)

    # Wooden bench near the smoker's spot (right side).
    bx0, bx1 = int(w * 0.72), int(w * 0.88)
    by = int(h * 0.62)
    _rect(img, bx0, by, bx1, by + int(h * 0.025), BENCH_WOOD)
    for px in (bx0 + int(w * 0.01), bx1 - int(w * 0.02)):
        _rect(img, px, by + int(h * 0.025), px + max(3, int(w * 0.006)), by + int(h * 0.07), CRATE_WOOD_DARK)

    img = _grain(img, rng, 2.5)

    sprites = [
        _Car(  # parked car beside the fence (static)
            _Static(0.20 * w, int(h * 0.50)),
            length=0.15 * w,
            body=_C(*_pick(rng, CAR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _Motorcycle(  # occasionally rides along the dirt strip
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.72), 0.19 * w, w, int(0.24 * w)),
            length=0.085 * w,
            body=_C(*_pick(rng, CAR_RGB)),
            rider=_C(*_pick(rng, SHIRT_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _HelmetPerson(  # worker crossing the yard left -> right
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.80), 0.045 * w, w, int(0.12 * w)),
            height=0.20 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _HelmetPerson(  # second worker, opposite direction, slightly smaller
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.86), -0.038 * w, w, int(0.12 * w)),
            height=0.185 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
        _SmokerPerson(  # stationary near the bench (dwell demo)
            _Static(0.66 * w, int(h * 0.68), sway=1.0, move=0.04),
            height=0.175 * h,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=SHADOW_GRASS,
        ),
    ]
    return img, sprites


def _build_warehouse(rng: np.random.Generator, w: int, h: int):
    """Indoor warehouse: shelving rows, static crates, slow forklift, crowd."""
    wall_h = int(h * 0.26)
    img = _vgradient(w, h, (188, 192, 200), (204, 202, 196))
    _rect(img, 0, wall_h, w, h, _C(104, 108, 116))  # concrete floor
    for jy in range(wall_h + int(h * 0.06), h, max(36, int(h * 0.08))):
        cv2.line(img, (0, jy), (w, jy), _C(94, 98, 106), 1)

    # Two shelving rows (uprights + shelf boards + random boxes).
    for row_y in (wall_h + int(h * 0.04),):
        for shelf_x0, shelf_x1 in ((0.04, 0.44), (0.56, 0.96)):
            x0, x1 = int(shelf_x0 * w), int(shelf_x1 * w)
            uprights = range(x0, x1 + 1, max(40, int(w * 0.08)))
            for px in uprights:
                cv2.line(img, (px, row_y), (px, row_y + int(h * 0.16)), SHELF_METAL, 4, LINE)
            for level in (0.33, 0.66, 1.0):
                ly = row_y + int(h * 0.16 * level)
                _rect(img, x0, ly - max(2, h // 300), x1, ly + max(2, h // 300), SHELF_METAL)
                bx = x0 + int(w * 0.01)
                while bx < x1 - int(w * 0.05):
                    bw = int(w * rng.uniform(0.03, 0.05))
                    bh = int(h * rng.uniform(0.03, 0.05))
                    box_col = _C(*_pick(rng, (CRATE_WOOD, CRATE_SLAT, (168, 168, 172))))
                    _rect(img, bx, ly - bh - max(2, h // 300), bx + bw, ly - max(2, h // 300), box_col)
                    bx += bw + int(w * rng.uniform(0.012, 0.03))
    # Yellow floor guide lanes.
    for lx in (0.25, 0.75):
        _dashed_hline(img, int(h * 0.62), int((lx - 0.09) * w), int((lx + 0.09) * w), _C(228, 196, 60), dash=int(w * 0.02), gap=int(w * 0.015), thickness=max(2, h // 320))

    img = _grain(img, rng, 2.0)

    def _walker(anchor_x, anchor_y, height, speed):
        return _Person(
            _LinearWrap(anchor_x, anchor_y, speed * w, w, int(0.14 * w)),
            height=height,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(52, 54, 60),
        )

    def _stander(anchor_x, anchor_y, height, sway=1.1):
        return _Person(
            _Static(anchor_x, anchor_y, sway=sway, move=0.05),
            height=height,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(52, 54, 60),
        )

    def _helmet(path, height):
        return _HelmetPerson(
            path,
            height=height,
            shirt=_C(*_pick(rng, SHIRT_RGB)),
            pants=_C(*_pick(rng, PANTS_RGB)),
            skin=_C(*_pick(rng, SKIN_RGB)),
            hair=_C(*_pick(rng, HAIR_RGB)),
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(52, 54, 60),
        )

    sprites = [
        # Static crates on the floor (object_left props; COCO class proxy).
        _Crate(0.16 * w, int(h * 0.90), 0.075 * w, 0.9 + rng.random() * 0.09),
        _Crate(0.24 * w, int(h * 0.92), 0.085 * w, 0.9 + rng.random() * 0.09),
        _Crate(0.83 * w, int(h * 0.86), 0.070 * w, 0.9 + rng.random() * 0.09),
        # Forklift proxy (car class) creeping down the aisle.
        _Car(
            _LinearWrap(rng.uniform(0, 1) * w, int(h * 0.62), 0.03 * w, w, int(0.20 * w)),
            length=0.11 * w,
            body=FORKLIFT,
            conf=0.9 + rng.random() * 0.09,
            shadow=_C(46, 48, 54),
        ),
        # Crowd: six persons (>= 2 helmeted, 1 smoker) for density/counting.
        _helmet(_Static(0.36 * w, int(h * 0.80), sway=1.0, move=0.05), 0.21 * h),
        _helmet(_LinearWrap(0.55 * w, int(h * 0.88), 0.030 * w, w, int(0.14 * w)), 0.22 * h),
        _SmokerPerson(_Static(0.70 * w, int(h * 0.84), sway=0.9, move=0.04), height=0.19 * h,
                      shirt=_C(*_pick(rng, SHIRT_RGB)), pants=_C(*_pick(rng, PANTS_RGB)),
                      skin=_C(*_pick(rng, SKIN_RGB)), hair=_C(*_pick(rng, HAIR_RGB)),
                      conf=0.9 + rng.random() * 0.09, shadow=_C(52, 54, 60)),
        _stander(0.46 * w, int(h * 0.94), 0.23 * h),
        _stander(0.62 * w, int(h * 0.96), 0.24 * h, sway=0.8),
        _walker(0.88 * w, int(h * 0.78), 0.20 * h, -0.026),
    ]
    return img, sprites


_BUILDERS: dict[str, Callable] = {
    "street": _build_street,
    "parking": _build_parking,
    "lobby": _build_lobby,
    "gate": _build_gate,
    "office": _build_office,
    "yard": _build_yard,
    "warehouse": _build_warehouse,
}


def _seed(scene: str) -> int:
    """Deterministic seed per scene name."""
    return zlib.crc32(scene.encode("utf-8")) & 0xFFFFFFFF


class _Scene:
    """A rendered synthetic scene: cached background + moving sprites."""

    def __init__(self, name: str, size: tuple[int, int]) -> None:
        self.name = name
        self.width, self.height = int(size[0]), int(size[1])
        rng = np.random.default_rng(_seed(name))
        self.background, self.sprites = _BUILDERS[name](rng, self.width, self.height)
        for sprite in self.sprites:
            sprite.size = (self.width, self.height)

    def render(self, t: float) -> np.ndarray:
        """Render one frame at scene time ``t`` seconds (fresh BGR array)."""
        canvas = self.background.copy()
        for sprite in self.sprites:
            sprite.draw(canvas, t)
        return canvas

    def ground_truth(self, t: float) -> list[dict]:
        """Ground-truth detections (normalized xyxy) for scene time ``t``.

        Entries carry the optional ``"labels"`` key (stage vocabulary) only
        when the sprite has labels.
        """
        out = []
        for sprite in self.sprites:
            bb = sprite.bbox(t)
            if bb is None:
                continue
            x1, y1, x2, y2 = bb
            item = {
                "label": sprite.label,
                "confidence": round(sprite.conf, 3),
                "bbox": [
                    round(x1 / self.width, 4),
                    round(y1 / self.height, 4),
                    round(x2 / self.width, 4),
                    round(y2 / self.height, 4),
                ],
            }
            sprite_labels = tuple(getattr(sprite, "labels", ()) or ())
            if sprite_labels:
                item["labels"] = list(sprite_labels)
            out.append(item)
        return out


_SCENE_CACHE: dict[tuple[str, int, int], _Scene] = {}
_CACHE_LOCK = threading.Lock()


def build_scene(scene: str, size: tuple[int, int]) -> _Scene:
    """Build (or fetch from cache) a scene for ``(scene, size)``."""
    key = (scene, int(size[0]), int(size[1]))
    with _CACHE_LOCK:
        inst = _SCENE_CACHE.get(key)
        if inst is None:
            inst = _Scene(scene, (key[1], key[2]))
            _SCENE_CACHE[key] = inst
            log.debug("built synthetic scene %s at %dx%d", scene, key[1], key[2])
        return inst
