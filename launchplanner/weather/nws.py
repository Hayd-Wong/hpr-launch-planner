"""National Weather Service API (api.weather.gov): hourly surface forecast and latest observation.

Flow:
  1. /points/{lat},{lon} returns the forecast grid cell (office, x, y) and the
     nearby observation stations.
  2. /gridpoints/{office}/{x},{y} returns raw numeric time series: wind speed and
     gusts (km/h), wind direction (deg, FROM), sky cover (%), probability of
     precipitation (%), temperature and dewpoint (degC), visibility (m), ceiling
     height (m AGL), and a weather list (rain, thunderstorms...). Each value is valid
     for an ISO-8601 interval such as '2026-11-19T15:00:00+00:00/PT3H', which we
     expand into hourly values.
  3. /stations/{id}/observations/latest returns what the nearest station measures
     now, including cloud layers with base heights.

NWS requires a User-Agent header that identifies the application.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .cache import Fetched, HttpCache, WeatherError

BASE = "https://api.weather.gov"

#: NWS reports a ceiling of 25,000 ft (7620 m) or more when there's no real ceiling.
NO_CEILING_M = 7000.0

_UNITS = {
    "wmoUnit:km_h-1": lambda v: v / 3.6,      # -> m/s
    "wmoUnit:m_s-1": lambda v: v,
    "wmoUnit:degC": lambda v: v,
    "wmoUnit:percent": lambda v: v,
    "wmoUnit:degree_(angle)": lambda v: v,
    "wmoUnit:m": lambda v: v,
    "wmoUnit:km": lambda v: v * 1000.0,
    "wmoUnit:Pa": lambda v: v,
}

_DURATION = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")


def parse_duration(text: str) -> timedelta:
    """ISO-8601 duration such as 'PT1H', 'PT18H' or 'P3DT12H'."""
    m = _DURATION.match(text.strip())
    if not m:
        raise ValueError(f"Unrecognized duration: {text}")
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return timedelta(days=d, hours=h, minutes=mi, seconds=s)


def parse_valid_time(text: str) -> tuple[datetime, timedelta]:
    start, _, duration = text.partition("/")
    return datetime.fromisoformat(start).astimezone(timezone.utc), parse_duration(duration or "PT1H")


def _hours(start: datetime, duration: timedelta):
    t = start.replace(minute=0, second=0, microsecond=0)
    end = start + duration
    while t < end:
        yield t
        t += timedelta(hours=1)


def expand_layer(layer: dict | None) -> dict[datetime, float]:
    """{hour (UTC): value in SI} for one gridpoint layer, skipping missing values."""
    if not layer:
        return {}
    convert = _UNITS.get(layer.get("uom") or "", lambda v: v)
    out: dict[datetime, float] = {}
    for item in layer.get("values", []):
        value = item.get("value")
        if value is None:
            continue
        start, duration = parse_valid_time(item["validTime"])
        for hour in _hours(start, duration):
            out[hour] = convert(float(value))
    return out


@dataclass
class NwsPoint:
    grid_id: str
    grid_x: int
    grid_y: int
    forecast_grid_url: str
    stations_url: str
    time_zone: str | None = None
    city: str | None = None
    state: str | None = None


@dataclass
class NwsHour:
    time: datetime
    wind_ms: float | None = None
    wind_from_deg: float | None = None
    gust_ms: float | None = None
    sky_cover_pct: float | None = None
    precip_pct: float | None = None
    temperature_c: float | None = None
    dewpoint_c: float | None = None
    visibility_m: float | None = None
    ceiling_m: float | None = None          # AGL; None when NWS reports no ceiling
    thunder_pct: float | None = None
    weather_text: str | None = None
    thunder: bool = False


@dataclass
class NwsObservation:
    station_id: str | None
    station_name: str | None
    time: datetime | None
    wind_ms: float | None = None
    wind_from_deg: float | None = None
    gust_ms: float | None = None
    visibility_m: float | None = None
    temperature_c: float | None = None
    dewpoint_c: float | None = None
    text: str | None = None
    cloud_layers: list[tuple[str, float | None]] = field(default_factory=list)  # (amount, base m AGL)

    @property
    def ceiling_m(self) -> float | None:
        """Lowest broken (BKN) or overcast (OVC) layer: more than half the sky covered."""
        bases = [b for amount, b in self.cloud_layers if amount in ("BKN", "OVC", "VV") and b is not None]
        return min(bases) if bases else None

    @property
    def lowest_cloud_m(self) -> float | None:
        bases = [b for amount, b in self.cloud_layers if amount in ("FEW", "SCT", "BKN", "OVC", "VV")
                 and b is not None]
        return min(bases) if bases else None


def parse_point(data: dict) -> NwsPoint:
    p = data["properties"]
    rel = (p.get("relativeLocation") or {}).get("properties") or {}
    return NwsPoint(p["gridId"], int(p["gridX"]), int(p["gridY"]), p["forecastGridData"],
                    p["observationStations"], p.get("timeZone"), rel.get("city"), rel.get("state"))


def get_point(cache: HttpCache, lat: float, lon: float, offline: bool = False) -> NwsPoint:
    fetched = cache.get_json(f"{BASE}/points/{lat:.4f},{lon:.4f}", offline=offline)
    try:
        return parse_point(fetched.data)
    except KeyError as exc:
        raise WeatherError("NWS has no forecast grid for this location (US only).") from exc


def _weather_by_hour(layer: dict | None) -> dict[datetime, tuple[str | None, bool]]:
    out = {}
    for item in (layer or {}).get("values", []):
        parts, thunder = [], False
        for w in item.get("value") or []:
            kind = w.get("weather")
            if not kind:
                continue
            thunder |= "thunder" in kind
            words = [w.get("coverage"), w.get("intensity"), kind]
            parts.append(" ".join(x.replace("_", " ") for x in words if x))
        start, duration = parse_valid_time(item["validTime"])
        for hour in _hours(start, duration):
            out[hour] = ("; ".join(parts) or None, thunder)
    return out


def parse_gridpoint(data: dict) -> list[NwsHour]:
    p = data["properties"]
    layers = {name: expand_layer(p.get(name)) for name in (
        "windSpeed", "windDirection", "windGust", "skyCover", "probabilityOfPrecipitation", "temperature",
        "dewpoint", "visibility", "ceilingHeight", "probabilityOfThunder")}
    weather = _weather_by_hour(p.get("weather"))
    hours = sorted(set().union(*layers.values()))
    out = []
    for h in hours:
        ceiling = layers["ceilingHeight"].get(h)
        text, thunder = weather.get(h, (None, False))
        out.append(NwsHour(
            time=h,
            wind_ms=layers["windSpeed"].get(h),
            wind_from_deg=layers["windDirection"].get(h),
            gust_ms=layers["windGust"].get(h),
            sky_cover_pct=layers["skyCover"].get(h),
            precip_pct=layers["probabilityOfPrecipitation"].get(h),
            temperature_c=layers["temperature"].get(h),
            dewpoint_c=layers["dewpoint"].get(h),
            visibility_m=layers["visibility"].get(h),
            ceiling_m=None if ceiling is None or ceiling >= NO_CEILING_M else ceiling,
            thunder_pct=layers["probabilityOfThunder"].get(h),
            weather_text=text,
            thunder=thunder,
        ))
    return out


def get_hourly(cache: HttpCache, point: NwsPoint, offline: bool = False) -> tuple[list[NwsHour], Fetched]:
    fetched = cache.get_json(point.forecast_grid_url, offline=offline)
    return parse_gridpoint(fetched.data), fetched


def _q(prop: dict | None) -> float | None:
    if not prop or prop.get("value") is None:
        return None
    return _UNITS.get(prop.get("unitCode") or "", lambda v: v)(float(prop["value"]))


def parse_observation(data: dict) -> NwsObservation:
    p = data["properties"]
    layers = [(c.get("amount"), _q(c.get("base"))) for c in p.get("cloudLayers") or []]
    ts = p.get("timestamp")
    return NwsObservation(
        station_id=p.get("stationId"),
        station_name=p.get("stationName"),
        time=datetime.fromisoformat(ts).astimezone(timezone.utc) if ts else None,
        wind_ms=_q(p.get("windSpeed")),
        wind_from_deg=_q(p.get("windDirection")),
        gust_ms=_q(p.get("windGust")),
        visibility_m=_q(p.get("visibility")),
        temperature_c=_q(p.get("temperature")),
        dewpoint_c=_q(p.get("dewpoint")),
        text=p.get("textDescription"),
        cloud_layers=layers,
    )


def get_latest_observation(cache: HttpCache, point: NwsPoint, offline: bool = False,
                           max_stations: int = 3) -> NwsObservation | None:
    stations = cache.get_json(point.stations_url, offline=offline).data.get("features", [])
    for feature in stations[:max_stations]:
        sid = feature["properties"]["stationIdentifier"]
        try:
            obs = parse_observation(cache.get_json(f"{BASE}/stations/{sid}/observations/latest",
                                                   offline=offline).data)
        except (WeatherError, KeyError):
            continue
        if obs.wind_ms is not None or obs.cloud_layers:
            obs.station_id = obs.station_id or sid
            obs.station_name = obs.station_name or feature["properties"].get("name")
            return obs
    return None
