"""Pure geometry helpers for zones and detection boxes.

Every function operates on *normalized* frame coordinates in ``[0, 1]`` with
the origin at the top-left corner (y grows downward). Only the Python standard
library is used, so the module imports without numpy/cv2 and is cheap enough
to call on every analysis tick.

Conventions
-----------
- Points are ``(x, y)`` tuples; boxes are ``(x1, y1, x2, y2)`` tuples.
- Polygon boundaries count as *inside* (inclusive) so tracks touching a zone
  edge are not lost to floating point noise.
- For the directed line ``a -> b`` used by the crossing helpers, the sign of
  ``segment_side`` splits the plane into two half-planes: negative on one
  side, positive on the other, zero exactly on the line. In screen coords
  (y down) a point is on the positive side when it lies to the *right* of the
  direction ``a -> b``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

from ..models import Zone, bbox_bottom_center, bbox_center

log = logging.getLogger(__name__)

__all__ = [
    "point_in_polygon",
    "point_in_rect",
    "point_in_zone",
    "segment_side",
    "segments_intersect",
    "segment_crossed",
    "crossing_direction",
    "point_segment_distance",
    "bbox_area",
    "bbox_center",
    "bbox_bottom_center",
    "distance",
    "clamp",
]

# Tolerance used for boundary-inclusive geometric tests.
EPS = 1e-12

Pt = tuple[float, float]


def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp ``v`` into the closed interval ``[lo, hi]``."""
    return lo if v < lo else hi if v > hi else v


def distance(p: Pt, q: Pt) -> float:
    """Euclidean distance between two points."""
    return math.hypot(p[0] - q[0], p[1] - q[1])


def bbox_area(bbox: tuple[float, float, float, float]) -> float:
    """Area of a normalized ``(x1, y1, x2, y2)`` box (never negative)."""
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def point_segment_distance(pt: Pt, a: Pt, b: Pt) -> float:
    """Distance from ``pt`` to the closest point of segment ``a``-``b``.

    A degenerate segment (``a == b``) is treated as a point.
    """
    ax, ay = a
    bx, by = b
    px, py = pt
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= EPS:
        return distance(pt, a)
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
    t = clamp(t, 0.0, 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_in_polygon(pt: Pt, points: Sequence[Pt]) -> bool:
    """Ray-casting point-in-polygon test.

    ``points`` form a closed polygon (the last point is NOT repeated). Points
    exactly on an edge or vertex count as inside. Fewer than 3 points can
    never contain anything.
    """
    n = len(points)
    if n < 3:
        return False
    # Boundary-inclusive: on-edge points are inside.
    for i in range(n):
        if point_segment_distance(pt, points[i], points[(i + 1) % n]) <= EPS:
            return True
    x, y = pt
    inside = False
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        # Strict comparisons make horizontal ray/vertex collisions consistent.
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def point_in_rect(pt: Pt, a: Pt, b: Pt) -> bool:
    """Point-in-rectangle test where ``a``/``b`` are any two opposite corners."""
    x, y = pt
    x1, x2 = sorted((a[0], b[0]))
    y1, y2 = sorted((a[1], b[1]))
    return (x1 - EPS) <= x <= (x2 + EPS) and (y1 - EPS) <= y <= (y2 + EPS)


def point_in_zone(pt: Pt, zone: Zone) -> bool:
    """Test a point against a zone, dispatching by ``zone.kind``.

    - ``polygon``: ray casting over the zone points.
    - ``rectangle``: the two points are treated as opposite corners.
    - ``line``: tolerance band of half-width ``zone.width`` around A-B.
    - ``point``: disk of radius ``zone.radius`` around the single point.
    """
    pts: list[Pt] = [(p.x, p.y) for p in zone.points]
    if zone.kind == "polygon":
        return point_in_polygon(pt, pts)
    if zone.kind == "rectangle":
        return len(pts) == 2 and point_in_rect(pt, pts[0], pts[1])
    if zone.kind == "line":
        return len(pts) == 2 and point_segment_distance(pt, pts[0], pts[1]) <= max(zone.width, EPS)
    if zone.kind == "point":
        return len(pts) == 1 and distance(pt, pts[0]) <= max(zone.radius, EPS)
    return False


def segment_side(line_a: Pt, line_b: Pt, pt: Pt) -> float:
    """Signed side of ``pt`` relative to the directed line ``line_a -> line_b``.

    Returns the z-component of the cross product ``(b - a) x (pt - a)``:
    positive on one side, negative on the other, ~0 on the line itself.
    """
    ax, ay = line_a
    bx, by = line_b
    px, py = pt
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _on_segment(a: Pt, b: Pt, c: Pt) -> bool:
    """True when point ``c`` lies within the bounding box of segment ``a``-``b``."""
    return (
        min(a[0], b[0]) - EPS <= c[0] <= max(a[0], b[0]) + EPS
        and min(a[1], b[1]) - EPS <= c[1] <= max(a[1], b[1]) + EPS
    )


def segments_intersect(p1: Pt, p2: Pt, q1: Pt, q2: Pt) -> bool:
    """True when segment ``p1``-``p2`` and segment ``q1``-``q2`` intersect.

    Uses the standard orientation test; touching endpoints and collinear
    overlap count as intersecting.
    """
    d1 = segment_side(q1, q2, p1)
    d2 = segment_side(q1, q2, p2)
    d3 = segment_side(p1, p2, q1)
    d4 = segment_side(p1, p2, q2)
    if (d1 > EPS and d2 < -EPS or d1 < -EPS and d2 > EPS) and (
        d3 > EPS and d4 < -EPS or d3 < -EPS and d4 > EPS
    ):
        return True
    if abs(d1) <= EPS and _on_segment(q1, q2, p1):
        return True
    if abs(d2) <= EPS and _on_segment(q1, q2, p2):
        return True
    if abs(d3) <= EPS and _on_segment(p1, p2, q1):
        return True
    if abs(d4) <= EPS and _on_segment(p1, p2, q2):
        return True
    return False


def segment_crossed(prev: Pt, cur: Pt, a: Pt, b: Pt) -> bool:
    """True when the movement segment ``prev -> cur`` crossed the line ``a``-``b``."""
    return segments_intersect(prev, cur, a, b)


def crossing_direction(prev: Pt, cur: Pt, a: Pt, b: Pt) -> str | None:
    """Direction in which ``prev -> cur`` crossed the directed line ``a -> b``.

    Compares the side signs of ``prev`` and ``cur``:

    - negative -> positive returns ``"a_to_b"``
    - positive -> negative returns ``"b_to_a"``
    - same side, or an endpoint exactly on the line (ambiguous) returns ``None``

    This checks side changes only; pair it with :func:`segment_crossed` when
    an actual segment intersection must be proven.
    """
    s_prev = segment_side(a, b, prev)
    s_cur = segment_side(a, b, cur)
    if abs(s_prev) <= EPS or abs(s_cur) <= EPS:
        return None
    if s_prev < 0 < s_cur:
        return "a_to_b"
    if s_cur < 0 < s_prev:
        return "b_to_a"
    return None
