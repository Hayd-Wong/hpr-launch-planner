"""Weather clients, parsed from real NWS and Open-Meteo responses recorded on 2026-11-19
for the CRMRC area (no network needed). The live test is marked `network`."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from launchplanner.weather import (
    HttpCache,
    WeatherError,
    adjust_profile,
    fetch_conditions,
    manual_conditions,
    merge_forecasts,
    nws,
    openmeteo,
    with_observation,
)
from launchplanner.weather.conditions import lcl_height_m
from launchplanner.wind import WindProfile

W = Path(__file__).parent / "fixtures" / "weather"
FIELD_ELEV = 33.5


def load(name):
    return json.loads((W / name).read_text(encoding="utf-8"))


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class FakeSession:
    """Answers from recorded fixtures by exact URL; anything else is a connection error."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params, headers))
        if url in self.routes:
            return FakeResponse(self.routes[url])
        raise requests.ConnectionError(f"no route to {url}")


ROUTES = {
    "https://api.weather.gov/points/44.8300,-73.1500": load("nws_points_44.83_-73.15.json"),
    "https://api.weather.gov/gridpoints/BTV/88,73": load("nws_gridpoint_BTV_88_73.json"),
    "https://api.weather.gov/gridpoints/BTV/88,73/stations": load("nws_stations_BTV_88_73.json"),
    "https://api.weather.gov/stations/KFSO/observations/latest": load("nws_observation_latest.json"),
    "https://api.open-meteo.com/v1/forecast": load("openmeteo_44.83_-73.15.json"),
}


# --- NWS --------------------------------------------------------------------


@pytest.mark.parametrize("text, hours", [("PT1H", 1), ("PT18H", 18), ("P1D", 24), ("P3DT12H", 84)])
def test_iso_durations(text, hours):
    assert nws.parse_duration(text) == timedelta(hours=hours)


def test_gridpoint_first_hour():
    hours = nws.parse_gridpoint(load("nws_gridpoint_BTV_88_73.json"))
    first = hours[0]
    assert first.time == utc(2026, 11, 19, 12)
    assert first.wind_ms == pytest.approx(9.26 / 3.6)      # km/h -> m/s
    assert first.gust_ms == pytest.approx(16.668 / 3.6)
    assert first.wind_from_deg == 180
    assert first.sky_cover_pct == 54
    assert first.temperature_c == pytest.approx(5.0)
    assert first.precip_pct == 0
    assert first.ceiling_m is None                          # 7620 m means "no ceiling"
    assert not first.thunder


def test_gridpoint_intervals_expand_to_hours():
    by_time = {h.time: h for h in nws.parse_gridpoint(load("nws_gridpoint_BTV_88_73.json"))}
    # windDirection: 180 deg valid 12Z for 3 h, then 190 deg from 15Z for 6 h
    assert [by_time[utc(2026, 11, 19, h)].wind_from_deg for h in (12, 13, 14, 15, 20)] == [180, 180, 180, 190, 190]
    assert by_time[utc(2026, 11, 23, 0)].weather_text == "slight chance light rain"


def test_observation():
    obs = nws.parse_observation(load("nws_observation_latest.json"))
    assert obs.wind_ms == pytest.approx(9.36 / 3.6)
    assert obs.wind_from_deg == 180
    assert obs.cloud_layers == [("CLR", None)]
    assert obs.ceiling_m is None and obs.lowest_cloud_m is None
    assert obs.visibility_m == 16090


def test_observation_ceiling_is_lowest_broken_layer():
    obs = nws.NwsObservation("KFSO", "test", None, cloud_layers=[("FEW", 600.0), ("BKN", 1500.0), ("OVC", 2400.0)])
    assert obs.ceiling_m == 1500.0
    assert obs.lowest_cloud_m == 600.0


# --- Open-Meteo -----------------------------------------------------------------


def test_openmeteo_profile_from_pressure_levels():
    hours = openmeteo.parse_forecast(load("openmeteo_44.83_-73.15.json"), FIELD_ELEV)
    assert len(hours) == 48
    h = next(x for x in hours if x.time == utc(2026, 11, 19, 18))
    assert (h.wind_ms, h.wind_from_deg, h.gust_ms) == (5.43, 189, 8.5)
    heights = [lv[0] for lv in h.levels]
    assert heights[:4] == [10.0, 80.0, 120.0, 180.0]
    assert heights[4] == pytest.approx(420.0 - FIELD_ELEV)   # 975 hPa; 1000 hPa (175 m AGL) is skipped
    assert heights == sorted(heights) and heights[-1] > 5000
    assert h.ceiling_m is None and h.cloud_base_m is None    # a clear afternoon
    assert h.surface_pressure_pa == pytest.approx(102070.0)


def test_pressure_levels_requested_up_to_apogee():
    assert openmeteo.isa_pressure_height_m(700) == pytest.approx(3012.3, abs=1.0)
    assert openmeteo.levels_for(400.0) == openmeteo.BASE_LEVELS_HPA
    # A 10,000 ft AGL flight at CRMRC (~3.1 km MSL) needs the 600 hPa level too.
    assert openmeteo.levels_for(3048.0 + FIELD_ELEV)[-1] == 600
    params = openmeteo.request_params(44.83, -73.15, FIELD_ELEV, [850, 700], 3)
    assert "geopotential_height_700hPa" in params["hourly"] and params["wind_speed_unit"] == "ms"


# --- Merging and manual input ---------------------------------------------------


@pytest.fixture(scope="module")
def merged():
    n = nws.parse_gridpoint(load("nws_gridpoint_BTV_88_73.json"))
    o = openmeteo.parse_forecast(load("openmeteo_44.83_-73.15.json"), FIELD_ELEV)
    return n, o, merge_forecasts(n, o)


def test_merge_uses_nws_surface_and_openmeteo_aloft(merged):
    n, o, hours = merged
    t = utc(2026, 11, 19, 18)
    c = next(h for h in hours if h.time == t)
    nh = next(h for h in n if h.time == t)
    oh = next(h for h in o if h.time == t)
    assert c.surface_wind_ms == pytest.approx(nh.wind_ms)
    assert c.wind_profile.speed_direction_at(10.0)[0] == pytest.approx(nh.wind_ms)
    assert c.wind_profile.speed_direction_at(180.0)[0] == pytest.approx(8.49)   # Open-Meteo 180 m
    assert c.sources == ["NWS", "Open-Meteo"]
    assert c.surface_pressure_pa == pytest.approx(oh.surface_pressure_pa)
    assert c.atmosphere(FIELD_ELEV).density(0.0) < 1.3


def test_hours_without_nws_fall_back_to_openmeteo(merged):
    _, _, hours = merged
    early = hours[0]                          # 00Z: before the NWS grid starts
    assert early.sources == ["Open-Meteo"]
    assert early.surface_wind_ms is not None and early.wind_profile is not None


def test_observation_replaces_surface_values(merged):
    _, _, hours = merged
    obs = nws.parse_observation(load("nws_observation_latest.json"))
    c = with_observation(hours[20], obs)
    assert c.surface_wind_ms == pytest.approx(2.6)
    assert c.wind_profile.speed_direction_at(10.0)[0] == pytest.approx(2.6)
    assert "KFSO observation" in c.sources[-1]


def test_manual_wind_blends_into_forecast_aloft(merged):
    _, _, hours = merged
    base = hours[18]
    c = manual_conditions(base.time, 6.0, 300.0, gust_ms=9.0, base=base)
    assert c.manual
    speed, direction = c.wind_profile.speed_direction_at(10.0)
    assert speed == pytest.approx(6.0) and direction == pytest.approx(300.0)
    # Above ~1,000 ft the forecast winds aloft are kept as they were.
    for h in (300.0, 1000.0, 3000.0):
        assert c.wind_profile.at(h) == pytest.approx(base.wind_profile.at(h))
    # Halfway up the blend, half of the surface correction remains.
    fe, fn = base.wind_profile.at(155.0)
    me, mn = c.wind_profile.at(155.0)
    from launchplanner.geo import wind_vector
    de = wind_vector(6.0, 300.0)[0] - base.wind_profile.at(10.0)[0]
    assert me - fe == pytest.approx(0.5 * de, rel=1e-6)


def test_light_forecast_surface_does_not_inflate_winds_aloft():
    """A 3x stronger measured surface wind must not triple the wind 2,000 ft up."""
    fcst = WindProfile.from_speed_direction([10.0, 600.0], [1.0, 8.0], [270.0, 270.0])
    out = adjust_profile(fcst, 3.0, 270.0)
    assert out.speed_direction_at(10.0)[0] == pytest.approx(3.0)
    assert out.speed_direction_at(600.0)[0] == pytest.approx(8.0)


def test_manual_wind_constant_without_forecast():
    c = manual_conditions(utc(2026, 11, 21, 15), 4.0, 270.0, ceiling_m=1200.0, temperature_c=8.0)
    assert c.wind_profile.speed_direction_at(2000.0) == pytest.approx((4.0, 270.0))
    assert c.ceiling_m == 1200.0 and c.ceiling_source == "entered by hand"
    assert c.temperature_c == 8.0


def test_calm_forecast_gets_measured_wind_near_ground():
    calm = WindProfile.constant(0.1, 0.0)
    out = adjust_profile(calm, 5.0, 90.0)
    assert out.speed_direction_at(5.0) == pytest.approx((5.0, 90.0))
    assert out.speed_direction_at(500.0)[0] == pytest.approx(0.1)


def test_dewpoint_spread_cloud_base():
    assert lcl_height_m(10.0, 6.0) == pytest.approx(500.0)
    assert lcl_height_m(5.0, 7.0) == 0.0


# --- Cache and the one-call fetch -----------------------------------------------------


def test_cache_reuses_fresh_and_falls_back_to_stale(tmp_path):
    session = FakeSession(dict(ROUTES))
    cache = HttpCache(tmp_path, ttl_s=900, session=session)
    url = "https://api.weather.gov/gridpoints/BTV/88,73"
    first = cache.get_json(url)
    assert not first.from_cache and len(session.calls) == 1
    again = cache.get_json(url)
    assert again.from_cache and not again.stale and len(session.calls) == 1
    # Expired and the network is down: use the saved copy, marked stale.
    cache.ttl_s = 0
    session.routes.clear()
    stale = cache.get_json(url)
    assert stale.from_cache and stale.stale
    assert cache.get_json(url, offline=True).data == first.data
    with pytest.raises(WeatherError):
        cache.get_json("https://api.weather.gov/never-fetched")


def test_user_agent_identifies_app_without_personal_info(tmp_path):
    session = FakeSession(ROUTES)
    HttpCache(tmp_path, session=session).get_json("https://api.weather.gov/gridpoints/BTV/88,73")
    ua = session.calls[0][2]["User-Agent"]
    assert ua.startswith("hpr-launch-planner") and "@" not in ua


def test_fetch_conditions_end_to_end(tmp_path):
    bundle = fetch_conditions(HttpCache(tmp_path, session=FakeSession(ROUTES)), 44.83, -73.15, FIELD_ELEV, 500.0)
    assert bundle.time_zone == "America/New_York"
    assert bundle.observation.station_id == "KFSO"
    assert not bundle.messages
    assert len(bundle.hours) >= 48
    window = bundle.between(utc(2026, 11, 19, 14), utc(2026, 11, 19, 21))
    assert len(window) == 8 and all(h.wind_profile is not None for h in window)


def test_fetch_conditions_survives_nws_outage(tmp_path):
    routes = {k: v for k, v in ROUTES.items() if "open-meteo" in k}
    bundle = fetch_conditions(HttpCache(tmp_path, session=FakeSession(routes)), 44.83, -73.15, FIELD_ELEV, 500.0)
    assert bundle.hours and bundle.hours[0].sources == ["Open-Meteo"]
    assert any("NWS forecast unavailable" in m for m in bundle.messages)


def test_fetch_conditions_total_outage_raises(tmp_path):
    with pytest.raises(WeatherError, match="Enter the wind you measure"):
        fetch_conditions(HttpCache(tmp_path, session=FakeSession({})), 44.83, -73.15, FIELD_ELEV, 500.0)


@pytest.mark.network
def test_live_services(tmp_path):
    bundle = fetch_conditions(HttpCache(tmp_path), 44.83, -73.15, FIELD_ELEV, 600.0, days=2)
    assert bundle.hours and bundle.hours[0].wind_profile is not None
