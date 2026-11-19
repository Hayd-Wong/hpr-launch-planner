"""Geodesy and direction conventions.

Local frame: a flat east/north plane tangent to the WGS-84 ellipsoid at the pad.

    north = M(phi0) * (phi - phi0)
    east  = N(phi0) * cos(phi0) * (lambda - lambda0)       (angles in radians)

    M = a*(1 - e^2) / (1 - e^2*sin^2(phi0))^(3/2)   meridional radius of curvature
    N = a / sqrt(1 - e^2*sin^2(phi0))               prime-vertical radius of curvature

Over the few miles a rocket can drift this is accurate to centimetres.

Wind convention: meteorological, the same as NWS, Open-Meteo and OpenRocket 24.12.
The direction theta is where the wind blows FROM, in degrees clockwise from true
north. The air's velocity vector (where it blows TO) is

    W_east  = -V * sin(theta)
    W_north = -V * cos(theta)

So a north wind (theta = 0) blows toward the south: W = (0, -V).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WGS84_A = 6378137.0                  # semi-major axis [m]
WGS84_F = 1.0 / 298.257223563        # flattening
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared


def radii_of_curvature(lat_deg: float) -> tuple[float, float]:
    """(M, N) in metres at the given latitude."""
    s2 = math.sin(math.radians(lat_deg)) ** 2
    w = 1.0 - WGS84_E2 * s2
    return WGS84_A * (1.0 - WGS84_E2) / w**1.5, WGS84_A / math.sqrt(w)


@dataclass(frozen=True)
class LocalFrame:
    """Converts between lat/lon and metres east/north of an origin (the pad)."""

    lat0_deg: float
    lon0_deg: float
    _m: float = field(init=False, repr=False)
    _n_cos: float = field(init=False, repr=False)

    def __post_init__(self):
        m, n = radii_of_curvature(self.lat0_deg)
        object.__setattr__(self, "_m", m)
        object.__setattr__(self, "_n_cos", n * math.cos(math.radians(self.lat0_deg)))

    def to_local(self, lat_deg, lon_deg):
        east = self._n_cos * np.radians(np.asarray(lon_deg, dtype=float) - self.lon0_deg)
        north = self._m * np.radians(np.asarray(lat_deg, dtype=float) - self.lat0_deg)
        if np.ndim(east) == 0:
            return float(east), float(north)
        return east, north

    def to_latlon(self, east_m, north_m):
        lat = self.lat0_deg + np.degrees(np.asarray(north_m, dtype=float) / self._m)
        lon = self.lon0_deg + np.degrees(np.asarray(east_m, dtype=float) / self._n_cos)
        if np.ndim(lat) == 0:
            return float(lat), float(lon)
        return lat, lon


def wind_vector(speed_ms, from_deg):
    """Air velocity (east, north) for a wind of `speed_ms` blowing FROM `from_deg`."""
    theta = np.radians(from_deg)
    east, north = -np.asarray(speed_ms) * np.sin(theta), -np.asarray(speed_ms) * np.cos(theta)
    if np.ndim(east) == 0:
        return float(east), float(north)
    return east, north


def wind_from_vector(east_ms, north_ms):
    """Inverse of :func:`wind_vector`: (speed, FROM-direction in degrees)."""
    speed = np.hypot(east_ms, north_ms)
    from_deg = np.degrees(np.arctan2(-np.asarray(east_ms), -np.asarray(north_ms))) % 360.0
    if np.ndim(speed) == 0:
        return float(speed), float(from_deg)
    return speed, from_deg


def bearing_deg(east_m, north_m):
    """Compass bearing of a displacement (0 = north, 90 = east)."""
    b = np.degrees(np.arctan2(east_m, north_m)) % 360.0
    return float(b) if np.ndim(b) == 0 else b


def angle_between_deg(a_deg: float, b_deg: float) -> float:
    """Smallest absolute difference between two compass directions, 0-180 degrees."""
    d = (a_deg - b_deg) % 360.0
    return min(d, 360.0 - d)


_POINTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def compass_point(deg: float) -> str:
    """16-point compass name, e.g. 337.5 -> 'NNW'."""
    return _POINTS[int((deg % 360.0) / 22.5 + 0.5) % 16]


def magnetic_to_true(magnetic_deg: float, declination_deg: float) -> float:
    """Convert a compass (magnetic) bearing to true north.

    Declination is positive east and negative west. Northern Vermont is about
    -14 deg (14 deg W), so a compass reading of 300 deg is about 286 deg true.
    """
    return (magnetic_deg + declination_deg) % 360.0
