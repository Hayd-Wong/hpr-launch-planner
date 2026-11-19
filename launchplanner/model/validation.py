"""Model vs. OpenRocket on a saved simulation.

Rerun the planning model under the sim's own conditions (its wind, launch altitude,
atmosphere and gravity), then measure how far our predicted landing point is from
the point where OpenRocket's simulated rocket hit the ground. The weathercocking
calibration comes from the same sim, so apogee matches by construction. This test
checks the descent physics, which is where the drift comes from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..atmosphere import G0, Atmosphere
from ..ork.flightdata import analyze_simulation
from ..ork.models import RocketDesign, Simulation
from .predict import predict

TARGET_MISS_M = 15.24   # 50 ft, the tolerance from the spec


@dataclass
class ValidationRow:
    rocket: str
    simulation: str
    apogee_m: float
    openrocket_east_m: float
    openrocket_north_m: float
    full_east_m: float
    full_north_m: float
    layer_east_m: float
    layer_north_m: float
    openrocket_descent_s: float
    full_descent_s: float

    @property
    def full_miss_m(self) -> float:
        return math.hypot(self.full_east_m - self.openrocket_east_m, self.full_north_m - self.openrocket_north_m)

    @property
    def layer_miss_m(self) -> float:
        return math.hypot(self.layer_east_m - self.openrocket_east_m,
                          self.layer_north_m - self.openrocket_north_m)


def simulation_atmosphere(sim: Simulation) -> Atmosphere:
    c = sim.conditions
    if c.atmosphere_model == "extendedisa":
        return Atmosphere(c.launch_altitude_m or 0.0, c.base_temperature_k, c.base_pressure_pa)
    return Atmosphere(c.launch_altitude_m or 0.0)


def compare_with_openrocket(design: RocketDesign, sim: Simulation) -> ValidationRow | None:
    """None when the sim has no descent data to compare against."""
    a = analyze_simulation(design, sim)
    if not a.descent_phases or a.landing_east_m is None or a.wind_profile is None:
        return None
    branch = sim.main_branch
    g = float(np.nanmean(branch.get("gravity"))) if branch.has("gravity") else G0
    p = predict(design, a, a.wind_profile, simulation_atmosphere(sim), gravity=g)
    t_ground = branch.first_event_time("groundhit") or float(branch.get("time")[-1])
    return ValidationRow(
        rocket=design.name,
        simulation=sim.name,
        apogee_m=a.apogee_m,
        openrocket_east_m=a.landing_east_m,
        openrocket_north_m=a.landing_north_m,
        full_east_m=p.full.landing_east_m,
        full_north_m=p.full.landing_north_m,
        layer_east_m=p.layer.landing_east_m,
        layer_north_m=p.layer.landing_north_m,
        openrocket_descent_s=t_ground - a.apogee_time_s,
        full_descent_s=p.full.descent_time_s + 0.0,
    )
