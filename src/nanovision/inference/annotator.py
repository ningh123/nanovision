"""Frame annotation: zones, detections, tracks, trails, alarm state.

Pure OpenCV drawing (no supervision dependency) tuned for speed: a 720p frame
with a handful of boxes/zones annotates in well under 8 ms on typical
hardware. The input frame is never mutated -- every draw starts from a copy.

Colors are stable: per object class (hash of the label) and per zone (hash of
the zone id), so a given class/zone keeps the same color across frames and
restarts.
"""

from __future__ import annotations

import hashlib
import logging

import cv2
import numpy as np

from nanovision.models import DetectionFrame, Zone

logger = logging.getLogger(__name__)

# Vivid BGR palette (OpenCV color order).
_PALETTE: list[tuple[int, int, int]] = [
    (0, 220, 60),     # green
    (60, 20, 220),    # red
    (240, 180, 20),   # sky blue
    (20, 130, 250),   # orange
    (230, 50, 230),   # magenta-ish
    (0, 255, 255),    # yellow
    (255, 100, 60),   # teal
    (120, 60, 200),   # purple
    (80, 240, 250),   # light yellow-green
    (60, 60, 240),    # full red-orange
    (250, 140, 30),   # light blue
    (150, 200, 60),   # olive
]

_ALARM_RED = (40, 40, 230)
_ALARM_CHIP_BG = (30, 30, 200)
_TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
_ZONE_FILL_ALPHA = 0.30
_TRAIL_MAX_ALPHA = 0.9
#: Single source of truth for motion-trail length (pipeline deque maxlen AND
#: the slice used when drawing — previously duplicated as a literal 24).
TRAIL_MAX_POINTS = 24


def _stable_index(key: str, modulo: int) -> int:
    """Stable palette index derived from a string key."""
    digest = hashlib.md5(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % modulo


def _color_for_key(key: str) -> tuple[int, int, int]:
    return _PALETTE[_stable_index(key, len(_PALETTE))]


def _clamp_point(x: int, y: int, w: int, h: int) -> tuple[int, int]:
    return max(0, min(w - 1, x)), max(0, min(h - 1, y))


def _draw_chip(img, text: str, org: tuple[int, int], color, text_color=(10, 10, 10), scale: float = 0.45, pad: int = 3):
    """Filled label chip with ``text`` anchored at top-left ``org`` (clamped)."""
    h, w = img.shape[:2]
    (tw, th), base = cv2.getTextSize(text, _TEXT_FONT, scale, 1)
    x, y = org
    x = max(0, min(x, w - tw - 2 * pad - 1))
    y = max(th + 2 * pad, min(y, h - 1))
    top = y - th - pad * 2
    cv2.rectangle(img, (x, top), (x + tw + pad * 2, y + base + pad), color, -1)
    cv2.putText(img, text, (x + pad, y), _TEXT_FONT, scale, text_color, 1, cv2.LINE_AA)
    return (x + tw + pad * 2, top)


class Annotator:
    """Renders zones, detections, tracks and alarm state onto BGR frames."""

    def __init__(self, settings):
        self._jpeg_quality = int(getattr(settings, "jpeg_quality", 70))

    # -- public API ----------------------------------------------------------

    def annotate(
        self,
        frame_bgr: np.ndarray,
        dframe: DetectionFrame | None,
        zones: list[Zone],
        alarm: bool = False,
        extra: dict | None = None,
    ) -> np.ndarray:
        """Return an annotated copy of ``frame_bgr`` (input is not mutated)."""
        img = frame_bgr.copy()
        if img.ndim != 3:
            return img
        h, w = img.shape[:2]
        extra = extra or {}

        for zone in zones or []:
            try:
                self._draw_zone(img, zone, w, h)
            except Exception:  # a bad zone must never kill the video pipeline
                logger.exception("failed to draw zone %s", getattr(zone, "id", "?"))

        trails = extra.get("trails") or {}
        track_colors: dict[int, tuple[int, int, int]] = {}

        if dframe is not None:
            if dframe.tracks:
                for track in dframe.tracks:
                    color = _color_for_key(track.label)
                    track_colors[track.track_id] = color
                    x1, y1 = _clamp_point(int(track.bbox[0] * w), int(track.bbox[1] * h), w, h)
                    x2, y2 = _clamp_point(int(track.bbox[2] * w), int(track.bbox[3] * h), w, h)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    label = f"{track.label} {track.confidence:.2f} #{track.track_id}"
                    chip_bottom = _draw_chip(img, label, (x1, max(y1 - 2, 14)), color)
                    stage_labels = getattr(track, "labels", None) or {}
                    if stage_labels:  # zero-cost when no stage labels attached
                        chip_bottom = self._draw_stage_chips(img, stage_labels, x1, chip_bottom, w)
            else:
                for det in dframe.detections:
                    color = _color_for_key(det.label)
                    x1, y1 = _clamp_point(int(det.bbox[0] * w), int(det.bbox[1] * h), w, h)
                    x2, y2 = _clamp_point(int(det.bbox[2] * w), int(det.bbox[3] * h), w, h)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    label = f"{det.label} {det.confidence:.2f}"
                    _draw_chip(img, label, (x1, max(y1 - 2, 14)), color)

        self._draw_trails(img, trails, track_colors, w, h)

        if alarm:
            self._draw_alarm(img, w, h)

        osd_text = extra.get("osd_text")
        if osd_text:
            self._draw_osd(img, str(osd_text), w, h)

        return img

    def encode_jpeg(self, img: np.ndarray, quality: int | None = None) -> bytes:
        """Encode a BGR image to JPEG bytes."""
        q = int(quality) if quality is not None else self._jpeg_quality
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, q))])
        if not ok:
            raise ValueError("JPEG encoding failed")
        return buf.tobytes()

    # -- stage label chips -------------------------------------------------------

    def _draw_stage_chips(
        self,
        img: np.ndarray,
        stage_labels: dict,
        x: int,
        chip_bottom_top: tuple[int, int],
        w: int,
    ) -> tuple[int, int]:
        """Stack stage label chips above the id chip; distinct color per stage.

        ``chip_bottom_top`` is the ``(x + width, top)`` of the chip drawn just
        below; each stage chip anchors above it and returns its own extent so
        multiple stages/labels stack upward. Called only when labels exist.
        """
        y_next = chip_bottom_top[1] - 2
        for stage_name in sorted(stage_labels):
            color = _color_for_key(f"stage:{stage_name}")
            for text in stage_labels[stage_name] or []:
                if not text:
                    continue
                extent = _draw_chip(img, str(text), (x, y_next), color)
                y_next = extent[1] - 2
        return (x, y_next)

    # -- drawing helpers -------------------------------------------------------

    def _draw_zone(self, img: np.ndarray, zone: Zone, w: int, h: int) -> None:
        color = _color_for_key(f"zone:{zone.id}")
        pts = [(int(p.x * w), int(p.y * h)) for p in zone.points]

        if zone.kind == "polygon":
            if len(pts) < 3:
                return
            self._fill_polygon(img, pts, color)
            cv2.polylines(img, [np.asarray(pts, np.int32)], True, color, 2, cv2.LINE_AA)
            top = min(pts, key=lambda p: p[1])
            _draw_chip(img, zone.name, (top[0], max(top[1] - 4, 14)), color)

        elif zone.kind == "rectangle":
            if len(pts) < 2:
                return
            (ax, ay), (bx, by) = pts[0], pts[1]
            rect_pts = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
            self._fill_polygon(img, rect_pts, color)
            cv2.rectangle(img, (min(ax, bx), min(ay, by)), (max(ax, bx), max(ay, by)), color, 2, cv2.LINE_AA)
            _draw_chip(img, zone.name, (min(ax, bx), max(min(ay, by) - 4, 14)), color)

        elif zone.kind == "line":
            if len(pts) < 2:
                return
            a, b = pts[0], pts[1]
            cv2.line(img, a, b, color, 3, cv2.LINE_AA)
            if zone.direction in ("a_to_b", "both"):
                self._draw_arrowhead(img, a, b, color)
            if zone.direction in ("b_to_a", "both"):
                self._draw_arrowhead(img, b, a, color)
            for point, tag in ((a, "A"), (b, "B")):
                cv2.circle(img, point, 5, color, -1, cv2.LINE_AA)
                cv2.circle(img, point, 6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, tag, (point[0] + 8, point[1] - 8), _TEXT_FONT, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
            _draw_chip(img, zone.name, (mid[0], max(mid[1] - 8, 14)), color)

        elif zone.kind == "point":
            if not pts:
                return
            cx, cy = pts[0]
            radius = max(4, int(zone.radius * min(w, h)))
            overlay_color = np.full_like(img, color)
            mask = np.zeros((h, w), np.uint8)
            cv2.circle(mask, (cx, cy), radius, 255, -1)
            _blend_mask(img, overlay_color, mask, _ZONE_FILL_ALPHA)
            cv2.circle(img, (cx, cy), radius, color, 2, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), 4, color, -1, cv2.LINE_AA)
            _draw_chip(img, zone.name, (cx, max(cy - radius - 6, 14)), color)

    def _fill_polygon(self, img: np.ndarray, pts: list[tuple[int, int]], color) -> None:
        """Translucent polygon fill via a bounding-box ROI mask (fast)."""
        h, w = img.shape[:2]
        arr = np.asarray(pts, np.int32)
        x, y, bw, bh = cv2.boundingRect(arr)
        if bw <= 0 or bh <= 0:
            return
        # Clamp the ROI to the canvas: zone polygons may touch or exceed the
        # frame edge (e.g. a rectangle spanning the full frame), and numpy
        # slicing would then return fewer rows/cols than boundingRect asked
        # for, breaking the mask/ROI broadcast below.
        x2, y2 = min(x + bw, w), min(y + bh, h)
        roi = img[y:y2, x:x2]
        if roi.size == 0:
            return
        overlay = np.full_like(roi, color)
        blended = cv2.addWeighted(roi, 1.0 - _ZONE_FILL_ALPHA, overlay, _ZONE_FILL_ALPHA, 0)
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillPoly(mask, [arr - np.asarray([x, y], np.int32)], 255)
        m = mask.astype(bool)[:, :, None]
        np.copyto(roi, blended, where=m)

    @staticmethod
    def _draw_arrowhead(img, origin: tuple[int, int], target: tuple[int, int], color) -> None:
        import math

        dx, dy = target[0] - origin[0], target[1] - origin[1]
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return
        ux, uy = dx / length, dy / length
        size = 12
        for sign in (-1, 1):
            ang = math.pi * 0.72 * sign
            wx = ux * math.cos(ang) - uy * math.sin(ang)
            wy = ux * math.sin(ang) + uy * math.cos(ang)
            p = (int(target[0] + wx * size), int(target[1] + wy * size))
            cv2.line(img, target, p, color, 2, cv2.LINE_AA)

    def _draw_trails(self, img, trails: dict, track_colors: dict, w: int, h: int) -> None:
        """Fade-out motion trail dots; ``trails`` maps track_id -> [(x, y)] normalized."""
        for key, points in trails.items():
            color = track_colors.get(int(key), (200, 200, 200))
            pts = list(points)[-TRAIL_MAX_POINTS:]
            n = len(pts)
            for i, (x, y) in enumerate(pts):
                px, py = _clamp_point(int(x * w), int(y * h), w, h)
                factor = (i + 1) / n if n else 1.0
                faded = tuple(int(c * (0.25 + 0.75 * factor) * _TRAIL_MAX_ALPHA + 8) for c in color)
                cv2.circle(img, (px, py), 3, faded, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_alarm(img, w: int, h: int) -> None:
        cv2.rectangle(img, (2, 2), (w - 3, h - 3), _ALARM_RED, 4, cv2.LINE_AA)
        cv2.rectangle(img, (10, 10), (108, 44), _ALARM_CHIP_BG, -1)
        cv2.rectangle(img, (10, 10), (108, 44), _ALARM_RED, 1, cv2.LINE_AA)
        cv2.putText(img, "ALARM", (20, 34), _TEXT_FONT, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _draw_osd(img, text: str, w: int, h: int) -> None:
        (tw, th), base = cv2.getTextSize(text, _TEXT_FONT, 0.45, 1)
        x, y = 10, h - 12
        cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + base + 4), (0, 0, 0), -1)
        cv2.putText(img, text, (x + 4, y), _TEXT_FONT, 0.45, (235, 235, 235), 1, cv2.LINE_AA)


def _blend_mask(img: np.ndarray, overlay: np.ndarray, mask: np.ndarray, alpha: float) -> None:
    """Blend ``overlay`` into ``img`` where ``mask`` is set (in place)."""
    blended = cv2.addWeighted(img, 1.0 - alpha, overlay, alpha, 0)
    m = mask.astype(bool)[:, :, None]
    np.copyto(img, blended, where=m)
