"""Weather: NWS surface forecast + observation, Open-Meteo winds aloft, merged per hour.

fetch_conditions() is the one call the app needs. If one service is down, the other
still fills in what it can; if both are down, the last cached forecast is used; and
a manual field measurement can always replace or adjust the forecast.
"""

from __future__ import annotations

from .cache import DEFAULT_USER_AGENT, Fetched, HttpCache, WeatherError
from .conditions import (
    ForecastBundle,
    HourlyConditions,
    adjust_profile,
    manual_conditions,
    merge_forecasts,
    with_observation,
)
from . import nws, openmeteo


def fetch_conditions(cache: HttpCache, lat: float, lon: float, elevation_m: float, apogee_agl_m: float,
                     days: int = 3, offline: bool = False) -> ForecastBundle:
    messages: list[str] = []
    nws_hours, om_hours = [], []
    nws_fetched = om_fetched = None
    observation = None
    time_zone = None
    try:
        point = nws.get_point(cache, lat, lon, offline=offline)
        time_zone = point.time_zone
        nws_hours, nws_fetched = nws.get_hourly(cache, point, offline=offline)
        try:
            observation = nws.get_latest_observation(cache, point, offline=offline)
        except WeatherError as exc:
            messages.append(f"No current observation: {exc}")
    except WeatherError as exc:
        messages.append(f"NWS forecast unavailable: {exc}")
    try:
        om_hours, om_fetched = openmeteo.get_forecast(cache, lat, lon, elevation_m, apogee_agl_m, days,
                                                      offline=offline)
    except WeatherError as exc:
        messages.append(f"Open-Meteo winds aloft unavailable: {exc}")
    for label, fetched in (("NWS", nws_fetched), ("Open-Meteo", om_fetched)):
        # Only worth a message when we tried the network and fell back; offline=True is deliberate.
        if fetched is not None and fetched.stale and not offline:
            messages.append(f"{label}: no connection, using the copy saved {fetched.age_s / 3600:.1f} h ago.")
    if not nws_hours and not om_hours:
        raise WeatherError("No forecast available (both services unreachable and nothing cached). "
                           "Enter the wind you measure at the field instead.")
    return ForecastBundle(merge_forecasts(nws_hours, om_hours), observation, nws_fetched, om_fetched,
                          time_zone, messages)


__all__ = [
    "DEFAULT_USER_AGENT",
    "Fetched",
    "ForecastBundle",
    "HourlyConditions",
    "HttpCache",
    "WeatherError",
    "adjust_profile",
    "fetch_conditions",
    "manual_conditions",
    "merge_forecasts",
    "nws",
    "openmeteo",
    "with_observation",
]
