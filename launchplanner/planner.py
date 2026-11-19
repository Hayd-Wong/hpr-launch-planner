"""Launch-window planner: the prediction and go/no-go checks for every forecast hour."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .checks import CAUTION, GO, NO_GO, WARN, GoNoGo, evaluate
from .geo import bearing_deg
from .model.descent import DEFAULT_LAYER_M
from .model.predict import Prediction, predict
from .model.weathercock import WeathercockModel
from .ork.flightdata import SimAnalysis
from .ork.models import RocketDesign
from .sites import HazardDistance, Pad, Rail, Site, hazard_distances
from .weather.conditions import HourlyConditions
from .wind import WindProfile


@dataclass
class Tuning:
    """Per-rocket corrections learned from the flight log (1.0 = as simulated)."""

    descent_rate_factor: float = 1.0
    weathercock_factor: float = 1.0


@dataclass
class RocketSelection:
    label: str
    design: RocketDesign
    analysis: SimAnalysis
    weathercock: WeathercockModel | None = None
    tuning: Tuning = field(default_factory=Tuning)
    descent_mass_kg: float | None = None


@dataclass
class HourPlan:
    conditions: HourlyConditions
    prediction: Prediction | None
    hazards: list[HazardDistance]
    gonogo: GoNoGo
    pad: Pad
    landing_lat: float | None = None
    landing_lon: float | None = None
    apogee_lat: float | None = None
    apogee_lon: float | None = None
    error: str | None = None

    @property
    def landing_distance_m(self) -> float | None:
        if self.prediction is None:
            return None
        return math.hypot(self.prediction.landing_east_m, self.prediction.landing_north_m)

    @property
    def landing_bearing_deg(self) -> float | None:
        if self.prediction is None:
            return None
        return bearing_deg(self.prediction.landing_east_m, self.prediction.landing_north_m)


def hour_wind_profile(c: HourlyConditions) -> WindProfile | None:
    if c.wind_profile is not None:
        return c.wind_profile
    if c.surface_wind_ms is not None and c.surface_wind_from_deg is not None:
        return WindProfile.constant(c.surface_wind_ms, c.surface_wind_from_deg, "surface wind only")
    return None


def plan_hour(selection: RocketSelection, site: Site, pad: Pad, rail: Rail | None, conditions: HourlyConditions,
              thresholds: dict[str, float], *, layer_m: float = DEFAULT_LAYER_M) -> HourPlan:
    prediction, error = None, None
    profile = hour_wind_profile(conditions)
    try:
        if profile is None:
            raise ValueError("no wind data for this hour")
        prediction = predict(
            selection.design, selection.analysis, profile, conditions.atmosphere(site.elevation_m),
            weathercock=selection.weathercock, rail_length_m=rail.length_m if rail else None,
            surface_wind_ms=conditions.surface_wind_ms, gust_ms=conditions.gust_ms, layer_m=layer_m,
            descent_mass_kg=selection.descent_mass_kg,
            descent_rate_factor=selection.tuning.descent_rate_factor,
            weathercock_factor=selection.tuning.weathercock_factor)
    except (ValueError, RuntimeError) as exc:
        error = str(exc)
    hazards = (hazard_distances(site, pad, prediction.landing_east_m, prediction.landing_north_m)
               if prediction is not None else [])
    gonogo = evaluate(conditions=conditions, prediction=prediction, analysis=selection.analysis, site=site,
                      hazards=hazards, thresholds=thresholds, rail_name=rail.name if rail else None,
                      prediction_error=error)
    plan = HourPlan(conditions, prediction, hazards, gonogo, pad, error=error)
    if prediction is not None:
        frame = site.frame(pad)
        plan.landing_lat, plan.landing_lon = frame.to_latlon(prediction.landing_east_m, prediction.landing_north_m)
        plan.apogee_lat, plan.apogee_lon = frame.to_latlon(prediction.apogee.east_m, prediction.apogee.north_m)
    return plan


def plan_window(selection: RocketSelection, site: Site, pad: Pad, rail: Rail | None,
                hours: list[HourlyConditions], thresholds: dict[str, float], *,
                layer_m: float = DEFAULT_LAYER_M) -> list[HourPlan]:
    return [plan_hour(selection, site, pad, rail, c, thresholds, layer_m=layer_m) for c in hours]


def best_hour_index(plans: list[HourPlan]) -> int | None:
    """Best hour to fly: GO before CAUTION before NO-GO, then fewest cautions, then closest landing."""
    rank = {GO: 0, CAUTION: 1, NO_GO: 2}
    scored = [(rank[p.gonogo.overall], sum(r.status == WARN for r in p.gonogo.results),
               p.landing_distance_m if p.landing_distance_m is not None else float("inf"), i)
              for i, p in enumerate(plans)]
    return min(scored)[3] if scored else None
