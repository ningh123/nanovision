"""Unit tests for nanovision.rules.geometry."""

import math

import pytest

from nanovision.models import Point, Zone
from nanovision.rules.geometry import (
    bbox_area,
    bbox_bottom_center,
    bbox_center,
    clamp,
    crossing_direction,
    distance,
    point_in_polygon,
    point_in_rect,
    point_in_zone,
    point_segment_distance,
    segment_crossed,
    segment_side,
    segments_intersect,
)

SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
# Concave U-shape: the slot between the two arms (x in 0.3..0.7 above y=0.3) is outside.
U_SHAPE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.7, 1.0), (0.7, 0.3), (0.3, 0.3), (0.3, 1.0), (0.0, 1.0)]


class TestPointInPolygon:
    def test_inside_outside(self):
        assert point_in_polygon((0.5, 0.5), SQUARE)
        assert not point_in_polygon((1.5, 0.5), SQUARE)
        assert not point_in_polygon((-0.1, 0.5), SQUARE)

    def test_boundary_and_vertices_are_inside(self):
        assert point_in_polygon((0.0, 0.0), SQUARE)  # vertex
        assert point_in_polygon((0.5, 0.0), SQUARE)  # edge midpoint
        assert point_in_polygon((1.0, 0.7), SQUARE)  # right edge

    def test_fewer_than_three_points_is_false(self):
        assert not point_in_polygon((0.5, 0.5), [])
        assert not point_in_polygon((0.5, 0.5), [(0.1, 0.1)])

    def test_concave_slot_is_outside(self):
        assert not point_in_polygon((0.5, 0.5), U_SHAPE)  # inside the slot between the arms
        assert point_in_polygon((0.1, 0.5), U_SHAPE)  # inside the left arm
        assert point_in_polygon((0.9, 0.5), U_SHAPE)  # inside the right arm

    def test_horizontal_ray_through_vertex(self):
        diamond = [(0.2, 0.5), (0.5, 0.2), (0.8, 0.5), (0.5, 0.8)]
        assert point_in_polygon((0.3, 0.5), diamond)  # ray exits at vertex (0.8, 0.5)
        assert not point_in_polygon((0.9, 0.5), diamond)


class TestRect:
    def test_any_corner_order(self):
        assert point_in_rect((0.5, 0.5), (0.1, 0.1), (0.9, 0.9))
        assert point_in_rect((0.5, 0.5), (0.9, 0.1), (0.1, 0.9))
        assert point_in_rect((0.5, 0.5), (0.9, 0.9), (0.1, 0.1))

    def test_edges_inclusive_and_outside(self):
        assert point_in_rect((0.1, 0.5), (0.1, 0.1), (0.9, 0.9))
        assert not point_in_rect((0.95, 0.5), (0.1, 0.1), (0.9, 0.9))


class TestPointInZone:
    def test_polygon_zone(self):
        zone = Zone(name="poly", kind="polygon", points=[Point(x=x, y=y) for x, y in U_SHAPE])
        assert point_in_zone((0.1, 0.5), zone)
        assert not point_in_zone((0.5, 0.5), zone)

    def test_rectangle_zone(self):
        zone = Zone(name="rect", kind="rectangle", points=[Point(x=0.1, y=0.1), Point(x=0.9, y=0.9)])
        assert point_in_zone((0.5, 0.5), zone)
        assert not point_in_zone((0.05, 0.5), zone)

    def test_line_zone_is_tolerance_band(self):
        zone = Zone(
            name="line",
            kind="line",
            points=[Point(x=0.2, y=0.5), Point(x=0.8, y=0.5)],
            width=0.02,
        )
        assert point_in_zone((0.5, 0.505), zone)  # within band
        assert not point_in_zone((0.5, 0.55), zone)  # too far away
        # beyond the segment ends the distance is to the nearest endpoint
        assert not point_in_zone((0.85, 0.51), zone)

    def test_point_zone_radius(self):
        zone = Zone(name="pt", kind="point", points=[Point(x=0.5, y=0.5)], radius=0.1)
        assert point_in_zone((0.55, 0.5), zone)
        assert not point_in_zone((0.7, 0.5), zone)

    def test_empty_zone_is_false(self):
        zone = Zone(name="empty", kind="polygon", points=[])
        assert not point_in_zone((0.5, 0.5), zone)


class TestCrossing:
    A = (0.2, 0.5)
    B = (0.8, 0.5)

    def test_segment_side_signs(self):
        # y-down coords: above the line (smaller y) is negative.
        assert segment_side(self.A, self.B, (0.5, 0.3)) < 0
        assert segment_side(self.A, self.B, (0.5, 0.7)) > 0
        assert abs(segment_side(self.A, self.B, (0.5, 0.5))) < 1e-12

    def test_segments_intersect_basic(self):
        assert segments_intersect((0.5, 0.3), (0.5, 0.7), self.A, self.B)
        assert not segments_intersect((0.1, 0.3), (0.1, 0.7), self.A, self.B)  # left of line
        assert not segments_intersect((0.5, 0.55), (0.5, 0.8), self.A, self.B)  # same side

    def test_segments_intersect_touching(self):
        assert segments_intersect((0.0, 0.0), (0.5, 0.5), self.A, self.B)  # endpoint on line
        assert segments_intersect((0.5, 0.5), (0.5, 0.7), self.A, self.B)  # T touch
        # near miss: segment passes below the line without touching it
        assert not segments_intersect((0.3, 0.51), (0.4, 0.6), self.A, self.B)

    def test_parallel_and_collinear(self):
        assert not segments_intersect((0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, 0.5))
        assert segments_intersect((0.0, 0.0), (1.0, 0.0), (0.5, 0.0), (2.0, 0.0))  # collinear overlap

    def test_segment_crossed(self):
        assert segment_crossed((0.5, 0.3), (0.5, 0.7), self.A, self.B)
        assert not segment_crossed((0.5, 0.2), (0.5, 0.4), self.A, self.B)

    def test_crossing_direction_both_ways(self):
        assert crossing_direction((0.5, 0.3), (0.5, 0.7), self.A, self.B) == "a_to_b"
        assert crossing_direction((0.5, 0.7), (0.5, 0.3), self.A, self.B) == "b_to_a"

    def test_crossing_direction_none_cases(self):
        assert crossing_direction((0.5, 0.3), (0.5, 0.4), self.A, self.B) is None  # same side
        assert crossing_direction((0.5, 0.5), (0.5, 0.7), self.A, self.B) is None  # started on line
        assert crossing_direction((0.5, 0.3), (0.5, 0.7), (0.9, 0.1), (0.95, 0.9)) is None  # other line


class TestDistancesAndBoxes:
    def test_point_segment_distance_perpendicular(self):
        d = point_segment_distance((0.5, 0.6), (0.2, 0.5), (0.8, 0.5))
        assert math.isclose(d, 0.1, abs_tol=1e-9)

    def test_point_segment_distance_beyond_ends(self):
        d = point_segment_distance((0.9, 0.5), (0.2, 0.5), (0.8, 0.5))
        assert math.isclose(d, 0.1, abs_tol=1e-9)  # nearest point is endpoint

    def test_point_segment_distance_degenerate(self):
        d = point_segment_distance((0.5, 0.5), (0.3, 0.3), (0.3, 0.3))
        assert math.isclose(d, math.sqrt(0.2 * 0.2 * 2), abs_tol=1e-9)

    def test_bbox_helpers(self):
        bbox = (0.2, 0.3, 0.6, 0.9)
        assert bbox_area(bbox) == pytest.approx(0.24)
        assert bbox_center(bbox) == (0.4, 0.6)
        assert bbox_bottom_center(bbox) == (0.4, 0.9)
        assert bbox_area((0.6, 0.3, 0.2, 0.9)) == 0.0  # inverted box clamps to 0

    def test_distance_and_clamp(self):
        assert distance((0.0, 0.0), (3.0, 4.0)) == pytest.approx(5.0)
        assert clamp(0.5, 0.0, 1.0) == 0.5
        assert clamp(-1.0, 0.0, 1.0) == 0.0
        assert clamp(2.0, 0.0, 1.0) == 1.0
