"""Hour-by-hour launch conditions: NWS for the surface, Open-Meteo for the winds aloft.

Merging rule, for each UTC hour:
  * Surface wind, gusts, sky cover, precipitation chance, temperature, dewpoint,
    visibility, ceiling and thunder come from the NWS forecast for the pad when it
    has them (it's the official forecast), otherwise from Open-Meteo.
  * The wind profile starts with that surface wind at 10 m and continues with
    Open-Meteo's 80/120/180 m winds and pressure levels up past apogee.
  * Cloud base: the NWS ceiling if given, otherwise Open-Meteo's pressure-level
    clouds. If neither shows cloud but low cloud is forecast, we use the
    dewpoint-spread estimate

        h_base ~ 125 m * (T - Td)      (about 400 ft per degC; for cumulus bases)

Every value records where it came from.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..atmosphere import Atmosphere
from ..geo import wind_vector
from ..units import c_to_k
from ..wind import WindProfile
from .cache import Fetched
from .nws import NwsHour, NwsObservation
from .openmeteo import CLOUD_COVER_PCT, OpenMeteoHour, profile_from_levels

SURFACE_HEIGHT_M = 10.0


@dataclass
class HourlyConditions:
    time: datetime                         # UTC, timezone-aware
    surface_wind_ms: float | None = None   # 10 m wind
    surface_wind_from_deg: float | None = None
    gust_ms: float | None = None
    sky_cover_pct: float | None = None
    precip_pct: float | None = None
    temperature_c: float | None = None
    dewpoint_c: float | None = None
    visibility_m: float | None = None
    surface_pressure_pa: float | None = None
    thunder: bool = False
    weather_text: str | None = None
    ceiling_m: float | None = None         # AGL; lowest layer covering more than half the sky
    ceiling_source: str = ""
    cloud_base_m: float | None = None      # AGL; lowest noticeable layer (may be scattered)
    cloud_source: str = ""
    wind_profile: WindProfile | None = None
    sources: list[str] = field(default_factory=list)
    manual: bool = False

    def atmosphere(self, site_elevation_m: float) -> Atmosphere:
        t = c_to_k(self.temperature_c) if self.temperature_c is not None else None
        return Atmosphere(site_elevation_m, t, self.surface_pressure_pa)


def lcl_height_m(temperature_c: float, dewpoint_c: float) -> float:
    """Lifting-condensation-level estimate of a cumulus base: 125 m per degC of dewpoint spread."""
    return 125.0 * max(temperature_c - dewpoint_c, 0.0)


def build_profile(surface_ms: float | None, surface_from_deg: float | None,
                  om: OpenMeteoHour | None, source: str) -> WindProfile | None:
    levels = [lv for lv in (om.levels if om else []) if lv[0] > SURFACE_HEIGHT_M]
    if surface_ms is not None and surface_from_deg is not None:
        levels = [(SURFACE_HEIGHT_M, surface_ms, surface_from_deg)] + levels
    elif om is not None:
        levels = list(om.levels)
    return profile_from_levels(levels, source)


def _first(*pairs):
    """(value, source) of the first pair whose value isn't None."""
    for value, src in pairs:
        if value is not None:
            return value, src
    return None, ""


def merge_hour(time: datetime, nws: NwsHour | None, om: OpenMeteoHour | None) -> HourlyConditions:
    n = nws or NwsHour(time)
    o = om or OpenMeteoHour(time)
    c = HourlyConditions(time=time)
    wind, wsrc = _first((n.wind_ms, "NWS"), (o.wind_ms, "Open-Meteo"))
    direction, _ = _first((n.wind_from_deg if n.wind_ms is not None else None, "NWS"),
                          (o.wind_from_deg, "Open-Meteo"))
    c.surface_wind_ms, c.surface_wind_from_deg = wind, direction
    c.gust_ms, _ = _first((n.gust_ms, "NWS"), (o.gust_ms, "Open-Meteo"))
    c.sky_cover_pct, _ = _first((n.sky_cover_pct, "NWS"), (o.cloud_cover_pct, "Open-Meteo"))
    c.precip_pct, _ = _first((n.precip_pct, "NWS"), (o.precip_pct, "Open-Meteo"))
    c.temperature_c, _ = _first((n.temperature_c, "NWS"), (o.temperature_c, "Open-Meteo"))
    c.dewpoint_c, _ = _first((n.dewpoint_c, "NWS"), (o.dewpoint_c, "Open-Meteo"))
    c.visibility_m, _ = _first((n.visibility_m, "NWS"), (o.visibility_m, "Open-Meteo"))
    c.surface_pressure_pa = o.surface_pressure_pa
    c.thunder, c.weather_text = n.thunder, n.weather_text

    c.ceiling_m, c.ceiling_source = _first((n.ceiling_m, "NWS forecast ceiling"),
                                           (o.ceiling_m, "Open-Meteo pressure-level cloud (estimate)"))
    c.cloud_base_m, c.cloud_source = _first((o.cloud_base_m, "Open-Meteo pressure-level cloud (estimate)"),
                                            (c.ceiling_m, c.ceiling_source))
    if (c.cloud_base_m is None and (o.cloud_low_pct or 0.0) >= CLOUD_COVER_PCT
            and c.temperature_c is not None and c.dewpoint_c is not None):
        c.cloud_base_m = lcl_height_m(c.temperature_c, c.dewpoint_c)
        c.cloud_source = "dewpoint-spread estimate (125 m per degC)"

    c.sources = [s for s, present in (("NWS", nws is not None), ("Open-Meteo", om is not None)) if present]
    label = " + ".join(c.sources) or "no data"
    c.wind_profile = build_profile(wind, direction, om, f"{wsrc or 'forecast'} surface, Open-Meteo aloft"
                                   if om else label)
    return c


def merge_forecasts(nws_hours: list[NwsHour], om_hours: list[OpenMeteoHour]) -> list[HourlyConditions]:
    by_nws = {h.time: h for h in nws_hours}
    by_om = {h.time: h for h in om_hours}
    return [merge_hour(t, by_nws.get(t), by_om.get(t)) for t in sorted(set(by_nws) | set(by_om))]


def with_observation(c: HourlyConditions, obs: NwsObservation) -> HourlyConditions:
    """Copy of an hour with the station's measured surface wind and cloud heights swapped in."""
    out = copy.copy(c)
    label = f"{obs.station_id or 'station'} observation"
    if obs.wind_ms is not None and obs.wind_from_deg is not None:
        if c.wind_profile is not None and c.surface_wind_ms:
            out.wind_profile = adjust_profile(c.wind_profile, obs.wind_ms, obs.wind_from_deg)
        else:
            out.wind_profile = WindProfile.constant(obs.wind_ms, obs.wind_from_deg, label)
        out.surface_wind_ms, out.surface_wind_from_deg = obs.wind_ms, obs.wind_from_deg
    if obs.gust_ms is not None:
        out.gust_ms = obs.gust_ms
    if obs.cloud_layers:
        out.ceiling_m, out.ceiling_source = obs.ceiling_m, label
        out.cloud_base_m, out.cloud_source = obs.lowest_cloud_m, label
    if obs.visibility_m is not None:
        out.visibility_m = obs.visibility_m
    out.sources = c.sources + [label]
    return out


#: Height over which a surface measurement is blended into the forecast winds aloft (~1,000 ft).
BLEND_TOP_M = 300.0


def adjust_profile(profile: WindProfile, wind_ms: float, from_deg: float,
                   blend_top_m: float = BLEND_TOP_M) -> WindProfile:
    """Match a forecast profile to a wind measured at the surface.

    The difference between measured and forecast wind at 10 m is added near the ground and
    tapered linearly to zero at blend_top_m:

        W(h) = W_fcst(h) + w(h) * (W_meas - W_fcst(10 m)),   w = 1 below 10 m, 0 above blend_top_m

    Above that the forecast winds aloft are kept unchanged, because one surface reading says
    little about the wind 1,000 ft up. (Scaling the whole profile by V_meas / V_fcst instead would
    blow up the winds aloft whenever the forecast surface wind is light.)
    """
    me, mn = wind_vector(wind_ms, from_deg)
    fe, fn = profile.at(SURFACE_HEIGHT_M)
    de, dn = me - fe, mn - fn
    heights = np.unique(np.concatenate([profile.height_agl_m,
                                        [0.0, SURFACE_HEIGHT_M, 0.5 * blend_top_m, blend_top_m]]))
    e, n = profile.at(heights)
    w = np.clip((blend_top_m - heights) / (blend_top_m - SURFACE_HEIGHT_M), 0.0, 1.0)
    return WindProfile(heights, e + w * de, n + w * dn,
                       f"field measurement blended into {profile.source or 'forecast'} (to {blend_top_m:.0f} m)")


def manual_conditions(time: datetime, wind_ms: float, wind_from_deg: float, *, gust_ms: float | None = None,
                      base: HourlyConditions | None = None, keep_forecast_shape: bool = True,
                      **overrides) -> HourlyConditions:
    """Conditions from a field measurement (or when the APIs are down).

    With a forecast `base` and keep_forecast_shape=True, the measurement is blended into the
    forecast profile near the ground (see adjust_profile) and the forecast winds aloft are kept.
    Otherwise the wind is constant with height. Other fields (temperature_c, sky_cover_pct,
    ceiling_m, precip_pct, visibility_m) can be passed as keywords.
    """
    c = copy.copy(base) if base is not None else HourlyConditions(time=time)
    c.time = time
    c.manual = True
    c.surface_wind_ms, c.surface_wind_from_deg = wind_ms, wind_from_deg
    if gust_ms is not None:
        c.gust_ms = gust_ms
    if base is not None and keep_forecast_shape and base.wind_profile is not None:
        c.wind_profile = adjust_profile(base.wind_profile, wind_ms, wind_from_deg)
    else:
        c.wind_profile = WindProfile.constant(wind_ms, wind_from_deg, "measured at field (constant with height)")
    for key, value in overrides.items():
        if value is not None:
            setattr(c, key, value)
            if key == "ceiling_m":
                c.ceiling_source = "entered by hand"
                c.cloud_base_m, c.cloud_source = value, "entered by hand"
    c.sources = (base.sources if base else []) + ["field measurement"]
    return c


@dataclass
class ForecastBundle:
    hours: list[HourlyConditions]
    observation: NwsObservation | None = None
    nws_fetched: Fetched | None = None
    openmeteo_fetched: Fetched | None = None
    time_zone: str | None = None
    messages: list[str] = field(default_factory=list)

    def between(self, start: datetime, end: datetime) -> list[HourlyConditions]:
        return [h for h in self.hours if start <= h.time <= end]
