import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from launchplanner.checks import default_thresholds
from launchplanner.ork.flightdata import analyze_simulation
from launchplanner.planner import RocketSelection, Tuning, best_hour_index, plan_hour, plan_window
from launchplanner.sites import SiteStore
from launchplanner.units import mph_to_ms
from launchplanner.weather import manual_conditions, merge_forecasts, nws, openmeteo

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "tests" / "fixtures" / "weather"


@pytest.fixture(scope="module")
def site():
    return SiteStore(ROOT / "config" / "sites").get("crmrc")


@pytest.fixture(scope="module")
def selection(dual):
    a = analyze_simulation(dual, dual.simulation("Simulation 2"))
    return RocketSelection("Dual deploy example - Simulation 2", dual, a)


@pytest.fixture(scope="module")
def forecast_hours():
    n = nws.parse_gridpoint(json.loads((W / "nws_gridpoint_BTV_88_73.json").read_text(encoding="utf-8")))
    o = openmeteo.parse_forecast(json.loads((W / "openmeteo_44.83_-73.15.json").read_text(encoding="utf-8")), 33.5)
    hours = merge_forecasts(n, o)
    start, end = datetime(2026, 11, 19, 14, tzinfo=timezone.utc), datetime(2026, 11, 19, 21, tzinfo=timezone.utc)
    return [h for h in hours if start <= h.time <= end]


def test_one_hour(selection, site):
    c = manual_conditions(datetime(2026, 11, 21, 15, tzinfo=timezone.utc), mph_to_ms(8.0), 300.0)
    plan = plan_hour(selection, site, site.pad(), site.rails[1], c, default_thresholds())
    assert plan.error is None and plan.prediction is not None
    assert plan.landing_lat is not None and plan.apogee_lat is not None
    # 8 mph from the WNW: apogee upwind (toward 300 deg), landing beyond it downwind.
    assert plan.prediction.apogee.upwind_offset_m > 0
    assert plan.gonogo.overall in ("CAUTION", "NO-GO")
    keys = {r.key for r in plan.gonogo.results}
    assert {"wind", "clouds", "waiver", "rail_exit", "rail_aoa", "ground", "hazard:vt36"} <= keys
    assert any("Not drawn yet" in reason for reason in plan.gonogo.reasons)


def test_window_from_recorded_forecast(selection, site, forecast_hours):
    plans = plan_window(selection, site, site.pad(), site.rails[3], forecast_hours, default_thresholds())
    assert len(plans) == 8 and all(p.prediction is not None for p in plans)
    best = best_hour_index(plans)
    assert best is not None and 0 <= best < 8
    assert all(p.landing_distance_m < 1000.0 for p in plans)


def test_tuning_changes_the_prediction(selection, site):
    c = manual_conditions(datetime(2026, 11, 21, 15, tzinfo=timezone.utc), mph_to_ms(10.0), 270.0)
    base = plan_hour(selection, site, site.pad(), None, c, default_thresholds())
    slower = copy.copy(selection)
    slower.tuning = Tuning(descent_rate_factor=0.8, weathercock_factor=1.0)
    tuned = plan_hour(slower, site, site.pad(), None, c, default_thresholds())
    # Slower descent = more time aloft = farther downwind (east, for a west wind).
    assert tuned.prediction.landing_east_m > base.prediction.landing_east_m
    assert any("tuned" in n for n in tuned.prediction.notes)


def test_unpredictable_rocket_is_no_go(selection, site):
    broken = copy.copy(selection)
    broken.analysis = copy.copy(selection.analysis)
    broken.analysis.descent_phases = []
    broken.design = None
    c = manual_conditions(datetime(2026, 11, 21, 15, tzinfo=timezone.utc), mph_to_ms(5.0), 0.0)
    plan = plan_hour(broken, site, site.pad(), None, c, default_thresholds())
    assert plan.error and plan.gonogo.overall == "NO-GO"
    assert plan.gonogo.reasons[0].startswith("Flight prediction")
