"""Open-Meteo (open-meteo.com, free, no API key): winds aloft from pressure levels.

Each pressure level comes with its geopotential height in metres above sea level, so

    height above the pad = geopotential height - field elevation

Levels below the ground are dropped. Combined with the 10/80/120/180 m height-level
winds, this gives the wind profile from the ground to apogee. Levels are requested up
to just above the rocket's apogee; ISA heights are used only to choose which levels
to ask for:

    z(p) = 44330.8 * (1 - (p/1013.25)^0.190263)   [m]   (700 hPa ~ 3.0 km, 500 hPa ~ 5.6 km)

Cloud cover at each pressure level also gives a rough cloud-base estimate: the
lowest level with at least half the sky covered is a "ceiling".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from ..wind import WindProfile
from .cache import Fetched, HttpCache

BASE = "https://api.open-meteo.com/v1/forecast"
BASE_LEVELS_HPA = [1000, 975, 950, 925, 900, 850, 800, 700]
EXTRA_LEVELS_HPA = [600, 500, 400, 300]
HEIGHT_LEVELS_M = [10, 80, 120, 180]
#: Pressure levels closer than this above the top height level are skipped (avoids
#: two nearly coincident points from different model outputs).
MIN_LEVEL_AGL_M = 200.0
CEILING_COVER_PCT = 50.0    # "broken" or worse: more than half the sky
CLOUD_COVER_PCT = 20.0      # a noticeable layer


def isa_pressure_height_m(p_hpa: float) -> float:
    return 44330.8 * (1.0 - (p_hpa / 1013.25) ** 0.190263)


def levels_for(apogee_msl_m: float, margin_m: float = 500.0) -> list[int]:
    """Base levels (to ~3 km) plus higher ones until one is above apogee + margin."""
    levels = list(BASE_LEVELS_HPA)
    for p in EXTRA_LEVELS_HPA:
        if isa_pressure_height_m(levels[-1]) >= apogee_msl_m + margin_m:
            break
        levels.append(p)
    return levels


def request_params(lat: float, lon: float, elevation_m: float, levels: list[int], days: int) -> dict:
    hourly = ["temperature_2m", "dew_point_2m", "cloud_cover", "cloud_cover_low", "precipitation_probability",
              "visibility", "surface_pressure", "wind_gusts_10m"]
    for h in HEIGHT_LEVELS_M:
        hourly += [f"wind_speed_{h}m", f"wind_direction_{h}m"]
    for p in levels:
        hourly += [f"wind_speed_{p}hPa", f"wind_direction_{p}hPa", f"geopotential_height_{p}hPa",
                   f"cloud_cover_{p}hPa"]
    return {"latitude": round(lat, 4), "longitude": round(lon, 4), "elevation": round(elevation_m, 1),
            "hourly": ",".join(hourly), "wind_speed_unit": "ms", "timezone": "GMT",
            "forecast_days": int(days)}


@dataclass
class OpenMeteoHour:
    time: datetime
    wind_ms: float | None = None
    wind_from_deg: float | None = None
    gust_ms: float | None = None
    temperature_c: float | None = None
    dewpoint_c: float | None = None
    cloud_cover_pct: float | None = None
    cloud_low_pct: float | None = None
    precip_pct: float | None = None
    visibility_m: float | None = None
    surface_pressure_pa: float | None = None
    #: (height AGL m, speed m/s, FROM deg) for every height/pressure level above the ground
    levels: list[tuple[float, float, float]] = field(default_factory=list)
    ceiling_m: float | None = None       # lowest level with >= 50 % cloud, AGL
    cloud_base_m: float | None = None    # lowest level with >= 20 % cloud, AGL


def _val(hourly: dict, key: str, i: int) -> float | None:
    seq = hourly.get(key)
    if seq is None or i >= len(seq) or seq[i] is None:
        return None
    return float(seq[i])


def parse_forecast(data: dict, field_elevation_m: float) -> list[OpenMeteoHour]:
    hourly = data.get("hourly", {})
    levels = sorted({int(k.split("_")[2][:-3]) for k in hourly if k.startswith("geopotential_height_")},
                    reverse=True)
    out = []
    for i, stamp in enumerate(hourly.get("time", [])):
        hour = OpenMeteoHour(time=datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc))
        hour.wind_ms = _val(hourly, "wind_speed_10m", i)
        hour.wind_from_deg = _val(hourly, "wind_direction_10m", i)
        hour.gust_ms = _val(hourly, "wind_gusts_10m", i)
        hour.temperature_c = _val(hourly, "temperature_2m", i)
        hour.dewpoint_c = _val(hourly, "dew_point_2m", i)
        hour.cloud_cover_pct = _val(hourly, "cloud_cover", i)
        hour.cloud_low_pct = _val(hourly, "cloud_cover_low", i)
        hour.precip_pct = _val(hourly, "precipitation_probability", i)
        hour.visibility_m = _val(hourly, "visibility", i)
        sp = _val(hourly, "surface_pressure", i)
        hour.surface_pressure_pa = sp * 100.0 if sp is not None else None

        for h in HEIGHT_LEVELS_M:
            s, d = _val(hourly, f"wind_speed_{h}m", i), _val(hourly, f"wind_direction_{h}m", i)
            if s is not None and d is not None:
                hour.levels.append((float(h), s, d))
        for p in levels:
            gph = _val(hourly, f"geopotential_height_{p}hPa", i)
            if gph is None:
                continue
            agl = gph - field_elevation_m
            cover = _val(hourly, f"cloud_cover_{p}hPa", i)
            if agl > 0 and cover is not None:
                if cover >= CEILING_COVER_PCT and hour.ceiling_m is None:
                    hour.ceiling_m = agl
                if cover >= CLOUD_COVER_PCT and hour.cloud_base_m is None:
                    hour.cloud_base_m = agl
            s, d = _val(hourly, f"wind_speed_{p}hPa", i), _val(hourly, f"wind_direction_{p}hPa", i)
            if agl >= MIN_LEVEL_AGL_M and s is not None and d is not None:
                hour.levels.append((agl, s, d))
        hour.levels.sort()
        out.append(hour)
    return out


def profile_from_levels(levels: list[tuple[float, float, float]], source: str) -> WindProfile | None:
    if not levels:
        return None
    arr = np.array(levels)
    return WindProfile.from_speed_direction(arr[:, 0], arr[:, 1], arr[:, 2], source=source)


def get_forecast(cache: HttpCache, lat: float, lon: float, elevation_m: float, apogee_agl_m: float,
                 days: int = 3, offline: bool = False) -> tuple[list[OpenMeteoHour], Fetched]:
    params = request_params(lat, lon, elevation_m, levels_for(elevation_m + apogee_agl_m), days)
    fetched = cache.get_json(BASE, params=params, accept="application/json", offline=offline)
    return parse_forecast(fetched.data, elevation_m), fetched
