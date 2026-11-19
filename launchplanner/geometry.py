"""Distance from a landing point to a hazard, in the pad's local east/north frame (metres).

Hazards are GeoJSON geometries in lon/lat. They're converted with geo.LocalFrame, then:

    Point       distance = |P - Q|
    LineString  shortest point-to-segment distance over all segments
    Polygon     0 if P is inside (ray casting, holes respected), else distance to the edge

Point-to-segment distance: project P onto segment AB and clamp to the segment,

    t = ((P - A) . (B - A)) / |B - A|^2,   t clamped to [0, 1],   C = A + t*(B - A),   d = |P - C|
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geo import LocalFrame

Point = tuple[float, float]


def point_segment(p: Point, a: Point, b: Point) -> tuple[float, Point]:
    """(distance, closest point) from p to segment ab."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length2))
    c = (ax + t * dx, ay + t * dy)
    return math.hypot(p[0] - c[0], p[1] - c[1]), c


def point_polyline(p: Point, pts: list[Point]) -> tuple[float, Point]:
    if len(pts) == 1:
        return math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]), pts[0]
    return min((point_segment(p, a, b) for a, b in zip(pts[:-1], pts[1:])), key=lambda x: x[0])


def point_in_ring(p: Point, ring: list[Point]) -> bool:
    """Ray casting: count edge crossings of a ray going +x from p."""
    x, y = p
    inside = False
    n = len(ring)
    for i in range(n):
        (x1, y1), (x2, y2) = ring[i], ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


@dataclass
class FeatureDistance:
    distance_m: float
    inside: bool
    closest_en: Point


def _local(frame: LocalFrame, coords) -> list[Point]:
    return [frame.to_local(lat, lon) for lon, lat, *_ in coords]


def _polygon(p: Point, rings: list[list[Point]]) -> FeatureDistance:
    d, c = min((point_polyline(p, ring + ring[:1]) for ring in rings), key=lambda x: x[0])
    inside = point_in_ring(p, rings[0]) and not any(point_in_ring(p, hole) for hole in rings[1:])
    return FeatureDistance(0.0 if inside else d, inside, c)


def distance_to_geometry(p: Point, geometry: dict, frame: LocalFrame) -> FeatureDistance:
    """Distance from local point p to a GeoJSON geometry (lon/lat)."""
    kind, coords = geometry.get("type"), geometry.get("coordinates")
    if kind == "Point":
        q = _local(frame, [coords])[0]
        return FeatureDistance(math.hypot(p[0] - q[0], p[1] - q[1]), False, q)
    if kind == "MultiPoint":
        return min((distance_to_geometry(p, {"type": "Point", "coordinates": c}, frame) for c in coords),
                   key=lambda f: f.distance_m)
    if kind == "LineString":
        d, c = point_polyline(p, _local(frame, coords))
        return FeatureDistance(d, False, c)
    if kind == "MultiLineString":
        return min((distance_to_geometry(p, {"type": "LineString", "coordinates": c}, frame) for c in coords),
                   key=lambda f: f.distance_m)
    if kind == "Polygon":
        return _polygon(p, [_local(frame, ring) for ring in coords])
    if kind == "MultiPolygon":
        return min((_polygon(p, [_local(frame, ring) for ring in poly]) for poly in coords),
                   key=lambda f: (not f.inside, f.distance_m))
    if kind == "GeometryCollection":
        return min((distance_to_geometry(p, g, frame) for g in geometry.get("geometries", [])),
                   key=lambda f: (not f.inside, f.distance_m))
    raise ValueError(f"Unsupported geometry type: {kind}")
