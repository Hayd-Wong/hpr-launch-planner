"""Flight log: predicted vs. actual, and tuning the model from real flights.

Each logged flight stores the prediction made before launch, including the wind
profile and atmosphere it used, so the model can be rerun later. After the flight you
enter the altimeter apogee and the landing spot (GPS or a map click). You can also
enter the wind you measured at launch time.

Comparison
    apogee error = actual - predicted
    landing miss = |actual - predicted landing|, split along the surface wind:
        downwind   + = the rocket landed farther downwind than predicted
                   (descent slower than modelled, or more wind than forecast)
        crosswind  + = to the right when facing downwind
    The wind axis is used rather than the pad->landing line because weathercocking can
    put the predicted landing upwind of the pad.

Tuning (suggested only; you choose whether to apply it)
    Rerun each flown flight, with the measured launch wind when you entered one, and
    search for the descent-rate factor r and weathercock factor w that minimise the
    mean squared landing miss: first r with w = 1, then w with that r
    (golden-section search). Measured wind keeps forecast error out of the tuning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .atmosphere import Atmosphere
from .geo import LocalFrame
from .model.predict import predict
from .planner import HourPlan, RocketSelection, Tuning
from .sites import Rail, Site
from .units import c_to_k, m_to_ft, mph_to_ms
from .weather.conditions import HourlyConditions, manual_conditions
from .wind import WindProfile


def profile_to_dict(p: WindProfile) -> dict:
    return {"height_agl_m": p.height_agl_m.tolist(), "east_ms": p.east_ms.tolist(),
            "north_ms": p.north_ms.tolist(), "source": p.source}


def profile_from_dict(d: dict) -> WindProfile:
    return WindProfile(np.array(d["height_agl_m"]), np.array(d["east_ms"]), np.array(d["north_ms"]),
                       d.get("source", ""))


def prediction_record(plan: HourPlan, selection: RocketSelection, site: Site, rail: Rail | None,
                      config_id: str | None) -> dict:
    """Everything needed to show this prediction later and to rerun it for tuning."""
    p, c = plan.prediction, plan.conditions
    rec = {
        "planned_for": c.time.isoformat(),
        "site_id": site.id,
        "site_elevation_m": site.elevation_m,
        "pad": {"name": plan.pad.name, "lat": plan.pad.lat, "lon": plan.pad.lon},
        "rail": {"name": rail.name, "length_m": rail.length_m} if rail else None,
        "config_id": config_id,
        "rocket_label": selection.label,
        "overall": plan.gonogo.overall,
        "reasons": plan.gonogo.reasons,
        "tuning": {"descent_rate_factor": selection.tuning.descent_rate_factor,
                   "weathercock_factor": selection.tuning.weathercock_factor},
        "conditions": {
            "surface_wind_ms": c.surface_wind_ms, "surface_wind_from_deg": c.surface_wind_from_deg,
            "gust_ms": c.gust_ms, "temperature_c": c.temperature_c, "surface_pressure_pa": c.surface_pressure_pa,
            "sky_cover_pct": c.sky_cover_pct, "sources": c.sources,
            "profile": profile_to_dict(c.wind_profile) if c.wind_profile is not None else None,
        },
    }
    if p is not None:
        rec.update({
            "apogee_m": p.apogee.altitude_m, "apogee_east_m": p.apogee.east_m, "apogee_north_m": p.apogee.north_m,
            "landing_east_m": p.landing_east_m, "landing_north_m": p.landing_north_m,
            "landing_lat": plan.landing_lat, "landing_lon": plan.landing_lon,
            "layer_landing_east_m": p.layer.landing_east_m, "layer_landing_north_m": p.layer.landing_north_m,
            "descent_time_s": p.full.descent_time_s, "ground_speed_ms": p.full.ground_speed_ms,
            "rail_exit_velocity_ms": p.rail.velocity_ms if p.rail else None,
        })
    return rec


@dataclass
class FlightComparison:
    apogee_predicted_ft: float | None
    apogee_actual_ft: float | None
    landing_miss_ft: float | None
    downwind_ft: float | None
    crosswind_ft: float | None
    actual_east_m: float | None = None
    actual_north_m: float | None = None

    @property
    def apogee_error_ft(self) -> float | None:
        if self.apogee_predicted_ft is None or self.apogee_actual_ft is None:
            return None
        return self.apogee_actual_ft - self.apogee_predicted_ft

    @property
    def apogee_error_pct(self) -> float | None:
        err = self.apogee_error_ft
        return None if err is None or not self.apogee_predicted_ft else 100.0 * err / self.apogee_predicted_ft


def compare(prediction: dict, actual: dict) -> FlightComparison:
    apo_p = m_to_ft(prediction["apogee_m"]) if prediction.get("apogee_m") is not None else None
    apo_a = actual.get("apogee_ft")
    out = FlightComparison(apo_p, apo_a, None, None, None)
    pad = prediction.get("pad")
    if not pad or actual.get("landing_lat") is None or prediction.get("landing_east_m") is None:
        return out
    frame = LocalFrame(pad["lat"], pad["lon"])
    ae, an = frame.to_local(actual["landing_lat"], actual["landing_lon"])
    pe, pn = prediction["landing_east_m"], prediction["landing_north_m"]
    de, dn = ae - pe, an - pn
    out.actual_east_m, out.actual_north_m = ae, an
    out.landing_miss_ft = m_to_ft(math.hypot(de, dn))
    wind_from = (prediction.get("conditions") or {}).get("surface_wind_from_deg")
    if actual.get("wind_from_deg") is not None:
        wind_from = actual["wind_from_deg"]
    if wind_from is not None:
        th = math.radians(wind_from)
        ue, un = -math.sin(th), -math.cos(th)        # unit vector pointing downwind
        out.downwind_ft = m_to_ft(de * ue + dn * un)
        out.crosswind_ft = m_to_ft(de * un - dn * ue)   # right-hand side when facing downwind
    return out


def rerun_conditions(prediction: dict, actual: dict) -> HourlyConditions | None:
    """The conditions to rerun a flight with: the stored forecast, adjusted to any measured wind."""
    c = prediction.get("conditions") or {}
    if not c.get("profile"):
        return None
    from datetime import datetime
    base = HourlyConditions(time=datetime.fromisoformat(prediction["planned_for"]),
                            surface_wind_ms=c.get("surface_wind_ms"),
                            surface_wind_from_deg=c.get("surface_wind_from_deg"),
                            temperature_c=c.get("temperature_c"), surface_pressure_pa=c.get("surface_pressure_pa"),
                            wind_profile=profile_from_dict(c["profile"]))
    if actual.get("wind_mph") is not None and actual.get("wind_from_deg") is not None:
        return manual_conditions(base.time, mph_to_ms(float(actual["wind_mph"])), float(actual["wind_from_deg"]),
                                 base=base)
    return base


def _golden(f, lo: float, hi: float, iters: int = 18) -> float:
    g = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2.0


@dataclass
class TuningSuggestion:
    tuning: Tuning
    flights_used: int
    rms_miss_before_ft: float
    rms_miss_after_ft: float


def suggest_tuning(cases: list[tuple[RocketSelection, dict, dict]]) -> TuningSuggestion | None:
    """cases: (selection, prediction record, actual record) for each flown flight with a landing spot."""
    usable = []
    for selection, pred, actual in cases:
        cond = rerun_conditions(pred, actual)
        if cond is None or actual.get("landing_lat") is None or not pred.get("pad"):
            continue
        frame = LocalFrame(pred["pad"]["lat"], pred["pad"]["lon"])
        target = frame.to_local(actual["landing_lat"], actual["landing_lon"])
        t = cond.temperature_c
        atm = Atmosphere(pred.get("site_elevation_m", 0.0), c_to_k(t) if t is not None else None,
                         cond.surface_pressure_pa)
        usable.append((selection, cond, atm, target))
    if not usable:
        return None

    def rms(r: float, w: float) -> float:
        total = 0.0
        for selection, cond, atm, (te, tn) in usable:
            p = predict(selection.design, selection.analysis, cond.wind_profile, atm,
                        weathercock=selection.weathercock, descent_mass_kg=selection.descent_mass_kg,
                        descent_rate_factor=r, weathercock_factor=w, dt_max=0.1)
            total += (p.landing_east_m - te) ** 2 + (p.landing_north_m - tn) ** 2
        return math.sqrt(total / len(usable))

    before = rms(1.0, 1.0)
    r = _golden(lambda x: rms(x, 1.0), 0.5, 2.0)
    w = _golden(lambda x: rms(r, x), 0.0, 3.0)
    return TuningSuggestion(Tuning(round(r, 3), round(w, 3)), len(usable), m_to_ft(before), m_to_ft(rms(r, w)))


def actual_from_inputs(apogee_ft: float | None, landing_lat: float | None, landing_lon: float | None, *,
                       wind_mph: float | None = None, wind_from_deg: float | None = None,
                       gust_mph: float | None = None, temperature_f: float | None = None,
                       flown_at: str | None = None, altimeter: str = "") -> dict:
    return {k: v for k, v in {
        "apogee_ft": apogee_ft, "landing_lat": landing_lat, "landing_lon": landing_lon, "wind_mph": wind_mph,
        "wind_from_deg": wind_from_deg, "gust_mph": gust_mph, "temperature_f": temperature_f,
        "flown_at": flown_at, "altimeter": altimeter or None}.items() if v is not None}


__all__ = ["FlightComparison", "TuningSuggestion", "actual_from_inputs", "compare", "prediction_record",
           "profile_from_dict", "profile_to_dict", "rerun_conditions", "suggest_tuning"]
