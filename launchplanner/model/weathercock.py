"""Weathercocking: where apogee ends up, and how fast the rocket is still moving there.

A stable rocket turns into the relative wind as soon as it leaves the rail, so in a
crosswind it arcs upwind. We don't simulate that arc. We calibrate it from the
OpenRocket sim (see flightdata.WeathercockCalibration) and scale it with the wind:

    apogee offset   d(V) = k1*V + k2*V^2   upwind      (k2 = 0 with a single sim)
    apogee velocity u(V) = c1*V + c2*V^2   upwind

With one sim, k1 = d_sim / V_sim, a straight line through zero wind. If the file
has two or more sims of the same motor configuration at different wind speeds,
(k1, k2) are fitted by least squares, which captures the curvature at higher wind.

V is the ascent-time-weighted mean wind: each altitude is weighted by how long the
rocket spends there (dt = dh/v). That's the same 1/v that makes the crosswind angle
of attack about W/v, and for a constant wind it equals the sim's wind. So at the
sim's own conditions the calibration reproduces the sim's apogee exactly.

The apogee velocity matters because a weathercocked rocket is still flying upwind
when the drogue opens, and keeps going for a few seconds (see descent.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..geo import wind_from_vector
from ..ork.flightdata import SimAnalysis, WeathercockCalibration
from ..wind import WindProfile

#: Warn when the planning wind exceeds the calibration wind by this factor.
EXTRAPOLATION_WARN_RATIO = 2.0


@dataclass
class WeathercockModel:
    k1: float                      # upwind offset per unit wind [m per m/s]
    k2: float = 0.0                # [m per (m/s)^2]
    c1: float = 0.0                # apogee upwind velocity per unit wind [(m/s) per (m/s)]
    c2: float = 0.0
    cross_per_ms: float = 0.0      # crosswind offset per unit wind (usually ~0)
    crossvel_per_ms: float = 0.0
    calibration_winds_ms: tuple[float, ...] = ()

    @classmethod
    def from_calibrations(cls, calibs: list[WeathercockCalibration]) -> "WeathercockModel":
        calibs = [c for c in calibs if c is not None]
        if not calibs:
            raise ValueError("No weathercocking calibration available.")
        winds = np.array([c.wind_speed_ms for c in calibs])
        d = np.array([c.upwind_offset_m for c in calibs])
        u = np.array([c.upwind_velocity_ms for c in calibs])
        cross = float(np.mean([c.crosswind_per_ms for c in calibs]))
        crossvel = float(np.mean([c.crossvelocity_per_ms for c in calibs]))
        if len(np.unique(np.round(winds, 3))) >= 2:
            # Least squares through the origin: d = k1*V + k2*V^2
            design = np.column_stack([winds, winds**2])
            (k1, k2), *_ = np.linalg.lstsq(design, d, rcond=None)
            (c1, c2), *_ = np.linalg.lstsq(design, u, rcond=None)
        else:
            k1, k2 = float(np.mean(d / winds)), 0.0
            c1, c2 = float(np.mean(u / winds)), 0.0
        return cls(float(k1), float(k2), float(c1), float(c2), cross, crossvel, tuple(winds.tolist()))

    def offset_m(self, wind_ms: float) -> float:
        return self.k1 * wind_ms + self.k2 * wind_ms**2

    def velocity_ms(self, wind_ms: float) -> float:
        return self.c1 * wind_ms + self.c2 * wind_ms**2


@dataclass
class ApogeeState:
    altitude_m: float
    east_m: float
    north_m: float
    v_east_ms: float
    v_north_ms: float
    mean_wind_ms: float
    mean_wind_from_deg: float
    upwind_offset_m: float
    notes: list[str] = field(default_factory=list)


def ascent_mean_wind(profile: WindProfile, analysis: SimAnalysis) -> tuple[float, float]:
    """Time-weighted mean air velocity (east, north) over the sim's ascent."""
    if len(analysis.ascent_time_s) >= 2:
        return profile.mean_along(analysis.ascent_altitude_m, analysis.ascent_time_s)
    top = analysis.apogee_m or 0.0
    heights = np.linspace(0.0, top, 50)
    return float(np.mean(profile.at(heights)[0])), float(np.mean(profile.at(heights)[1]))


def apogee_state(model: WeathercockModel | None, analysis: SimAnalysis, profile: WindProfile,
                 apogee_m: float | None = None) -> ApogeeState:
    """Apogee position and horizontal velocity relative to the pad for the planning wind.

    With the mean wind blowing FROM theta, the upwind unit vector is
    up = (sin(theta), cos(theta)), and right = (cos(theta), -sin(theta)) points to the
    right when facing into the wind. Then

        P_apogee = d(V)*up + cross*V*right
        v_apogee = u(V)*up + crossvel*V*right
    """
    altitude = apogee_m if apogee_m is not None else (analysis.apogee_m or 0.0)
    w_e, w_n = ascent_mean_wind(profile, analysis)
    speed, from_deg = wind_from_vector(w_e, w_n)
    state = ApogeeState(altitude, 0.0, 0.0, 0.0, 0.0, float(speed), float(from_deg), 0.0)
    if model is None:
        state.notes.append("No weathercocking calibration (the sim had no wind); apogee assumed over the pad.")
        return state
    if speed < 1e-6:
        return state
    th = math.radians(from_deg)
    up, right = (math.sin(th), math.cos(th)), (math.cos(th), -math.sin(th))
    d, cross = model.offset_m(speed), model.cross_per_ms * speed
    u, crossvel = model.velocity_ms(speed), model.crossvel_per_ms * speed
    state.east_m, state.north_m = d * up[0] + cross * right[0], d * up[1] + cross * right[1]
    state.v_east_ms, state.v_north_ms = u * up[0] + crossvel * right[0], u * up[1] + crossvel * right[1]
    state.upwind_offset_m = d
    top = max(model.calibration_winds_ms, default=0.0)
    if top and speed > EXTRAPOLATION_WARN_RATIO * top:
        state.notes.append(
            f"Mean ascent wind ({speed / 0.44704:.0f} mph) is more than {EXTRAPOLATION_WARN_RATIO:g}x the sim's "
            f"wind ({top / 0.44704:.1f} mph), so weathercocking is extrapolated. Save an OpenRocket sim near this "
            "wind for a better estimate.")
    return state
