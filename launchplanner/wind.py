"""Wind profile: wind velocity as a function of height above the pad.

Stored as the east and north components of the air velocity (where the air moves
TO) at increasing heights AGL. Between points each component is interpolated
linearly in height. Interpolating components rather than speed and direction
avoids the 350 -> 10 deg wrap-around problem. Outside the data the end values are
held (np.interp's behaviour). That is conservative near the ground, because the
10 m wind is used all the way down to the grass.

Weather sources (NWS surface wind, Open-Meteo pressure levels), the OpenRocket
constant or multi-level wind, and manual field measurements all become a
WindProfile. The model only ever sees this class.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geo import wind_from_vector, wind_vector


@dataclass(frozen=True, eq=False)
class WindProfile:
    height_agl_m: np.ndarray
    east_ms: np.ndarray
    north_ms: np.ndarray
    source: str = ""

    def __post_init__(self):
        h = np.atleast_1d(np.asarray(self.height_agl_m, dtype=float))
        e = np.atleast_1d(np.asarray(self.east_ms, dtype=float))
        n = np.atleast_1d(np.asarray(self.north_ms, dtype=float))
        if not (len(h) == len(e) == len(n)) or len(h) == 0:
            raise ValueError("WindProfile needs matching, non-empty height/east/north arrays.")
        order = np.argsort(h, kind="stable")
        object.__setattr__(self, "height_agl_m", h[order])
        object.__setattr__(self, "east_ms", e[order])
        object.__setattr__(self, "north_ms", n[order])

    # -- constructors -------------------------------------------------------

    @classmethod
    def constant(cls, speed_ms: float, from_deg: float, source: str = "constant") -> "WindProfile":
        e, n = wind_vector(speed_ms, from_deg)
        return cls(np.array([0.0]), np.array([e]), np.array([n]), source)

    @classmethod
    def from_speed_direction(cls, heights_agl_m, speeds_ms, from_degs, source: str = "") -> "WindProfile":
        e, n = wind_vector(np.asarray(speeds_ms, dtype=float), np.asarray(from_degs, dtype=float))
        return cls(np.asarray(heights_agl_m, dtype=float), np.atleast_1d(e), np.atleast_1d(n), source)

    # -- evaluation ---------------------------------------------------------

    def at(self, h_agl):
        """Air velocity (east, north) at height(s) h_agl."""
        e = np.interp(h_agl, self.height_agl_m, self.east_ms)
        n = np.interp(h_agl, self.height_agl_m, self.north_ms)
        if np.ndim(h_agl) == 0:
            return float(e), float(n)
        return e, n

    def speed_direction_at(self, h_agl):
        """(speed, FROM-direction in degrees) at height(s) h_agl."""
        return wind_from_vector(*self.at(h_agl))

    def mean_along(self, heights_agl_m, times_s) -> tuple[float, float]:
        """Time-weighted mean air velocity along a trajectory sampled at (t_i, h_i).

            W_mean = (1/T) * integral of W(h(t)) dt     (trapezoidal rule)
        """
        t = np.asarray(times_s, dtype=float)
        if len(t) < 2 or t[-1] <= t[0]:
            return self.at(float(np.asarray(heights_agl_m, dtype=float)[0]))
        e, n = self.at(np.asarray(heights_agl_m, dtype=float))
        span = t[-1] - t[0]
        return float(np.trapezoid(e, t) / span), float(np.trapezoid(n, t) / span)

    # -- adjustments (matching a field measurement, what-if winds) ----------

    def scaled(self, factor: float) -> "WindProfile":
        return WindProfile(self.height_agl_m, self.east_ms * factor, self.north_ms * factor,
                           f"{self.source} x{factor:.3g}")

    def rotated(self, delta_deg: float) -> "WindProfile":
        """Rotate the whole profile clockwise (as seen on a compass) by delta_deg.

        A compass bearing b becomes b + delta. For a vector (e, n):
            e' =  e*cos(d) + n*sin(d)
            n' = -e*sin(d) + n*cos(d)
        """
        d = np.radians(delta_deg)
        e = self.east_ms * np.cos(d) + self.north_ms * np.sin(d)
        n = -self.east_ms * np.sin(d) + self.north_ms * np.cos(d)
        return WindProfile(self.height_agl_m, e, n, f"{self.source} rot{delta_deg:+.3g}")
