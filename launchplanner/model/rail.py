"""Rail exit: how fast the rocket leaves the rail, and the angle of attack the crosswind imposes.

Speed
-----
The rocket is guided until it has travelled the rail's effective length:

    L_eff = L_rail - (aft rail button's height above the rail's base)

The default offset is 0, which matches OpenRocket. From the sim's time series we
know speed against distance travelled, s(t) = integral of |v| dt, so

    v_exit = v(s = L_eff)          interpolated, for whichever rail you pick

For a rail longer than the sim's, this reads the speed the sim reached after that
much travel in free flight. That is nearly identical, because the rocket barely
turns in the first metres. Without a time series we fall back to constant
acceleration along the rail:

    v^2 = 2*a*s  =>  v_exit = v_sim * sqrt(L_eff / L_sim)

Angle of attack
---------------
On the rail the rocket points straight up the rail. The air it meets is its own
motion plus the crosswind W, so the relative wind arrives at

    alpha = atan(W / v_exit)

A common rule of thumb is v_exit of at least about 4 to 5 times W (alpha under about
11 to 14 deg). Gusts are shown separately as the worst case.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..ork.flightdata import SimAnalysis


@dataclass
class RailExit:
    rail_length_m: float
    effective_length_m: float
    velocity_ms: float | None
    method: str
    wind_ms: float | None = None
    gust_ms: float | None = None
    aoa_deg: float | None = None
    aoa_gust_deg: float | None = None


def angle_of_attack_deg(wind_ms: float, velocity_ms: float) -> float:
    """alpha = atan(W / v)."""
    return math.degrees(math.atan2(wind_ms, velocity_ms))


def velocity_at_travel(analysis: SimAnalysis, travel_m: float) -> tuple[float | None, str]:
    s, v = analysis.path_length_m, analysis.path_velocity_ms
    if len(s) >= 2 and s[-1] >= travel_m:
        method = "sim time series"
        if analysis.rail_length_m and travel_m > analysis.rail_length_m + 1e-6:
            method += " (past the sim's rail end, free-flight speed)"
        return float(np.interp(travel_m, s, v)), method
    if analysis.rail_exit_velocity_ms and analysis.rail_length_m:
        v_exit = analysis.rail_exit_velocity_ms * math.sqrt(travel_m / analysis.rail_length_m)
        return v_exit, "scaled from the sim's rail exit with v ~ sqrt(L) (estimate)"
    return None, "unknown: no simulation data"


def rail_exit(analysis: SimAnalysis | None, rail_length_m: float, *, wind_ms: float | None = None,
              gust_ms: float | None = None, button_offset_m: float = 0.0,
              manual_velocity_ms: float | None = None) -> RailExit:
    effective = max(rail_length_m - button_offset_m, 0.0)
    if manual_velocity_ms is not None:
        velocity, method = manual_velocity_ms, "entered by hand"
    elif analysis is not None:
        velocity, method = velocity_at_travel(analysis, effective)
    else:
        velocity, method = None, "unknown: no simulation data"
    out = RailExit(rail_length_m, effective, velocity, method, wind_ms, gust_ms)
    if velocity:
        if wind_ms is not None:
            out.aoa_deg = angle_of_attack_deg(wind_ms, velocity)
        if gust_ms is not None:
            out.aoa_gust_deg = angle_of_attack_deg(gust_ms, velocity)
    return out
