import copy
from datetime import datetime, timezone
from pathlib import Path

import pytest

from launchplanner import checks as ck
from launchplanner.atmosphere import Atmosphere
from launchplanner.model.predict import predict
from launchplanner.ork.flightdata import analyze_simulation
from launchplanner.sites import SiteStore
from launchplanner.units import ft_to_m, miles_to_m, mph_to_ms
from launchplanner.weather import manual_conditions

CONFIG_SITES = Path(__file__).resolve().parents[1] / "config" / "sites"
T = ck.default_thresholds()


def cond(wind_mph=8.0, from_deg=270.0, gust_mph=None, sky=10.0, ceiling_ft=None, base_ft=None, precip=0.0,
         vis_mi=10.0, thunder=False):
    c = manual_conditions(datetime(2026, 11, 21, 15, tzinfo=timezone.utc), mph_to_ms(wind_mph), from_deg,
                          gust_ms=mph_to_ms(gust_mph) if gust_mph is not None else None)
    c.sky_cover_pct, c.precip_pct, c.thunder = sky, precip, thunder
    c.visibility_m = miles_to_m(vis_mi) if vis_mi is not None else None
    c.ceiling_m = ft_to_m(ceiling_ft) if ceiling_ft is not None else None
    c.cloud_base_m = ft_to_m(base_ft) if base_ft is not None else c.ceiling_m
    c.ceiling_source = c.cloud_source = "test"
    return c


@pytest.fixture(scope="module")
def site():
    return SiteStore(CONFIG_SITES).get("crmrc")


@pytest.fixture(scope="module")
def analyses(drago):
    return {s.name: analyze_simulation(drago, s) for s in drago.simulations}


def by_status(results):
    return {r.key: r.status for r in results}


# --- thresholds and the overall rule -----------------------------------------------


def test_threshold_file_overrides_defaults(tmp_path):
    path = tmp_path / "checks.json"
    ck.save_thresholds(path, {"wind_fail_mph": 18, "not_a_threshold": 1})
    values = ck.load_thresholds(path)
    assert values["wind_fail_mph"] == 18.0 and values["wind_warn_mph"] == 15.0
    assert "not_a_threshold" not in values
    assert ck.load_thresholds(tmp_path / "missing.json") == ck.default_thresholds()


def test_overall_rule():
    r = lambda s, req=True: ck.CheckResult("k", "n", s, "", "", required=req)   # noqa: E731
    assert ck.overall_status([r("pass"), r("n/a", req=False)]) == "GO"
    assert ck.overall_status([r("pass"), r("warn")]) == "CAUTION"
    assert ck.overall_status([r("pass"), r("n/a")]) == "CAUTION"      # required data missing
    assert ck.overall_status([r("warn"), r("fail")]) == "NO-GO"


# --- weather checks ------------------------------------------------------------------


@pytest.mark.parametrize("mph, status", [(10, "pass"), (17, "warn"), (22, "fail")])
def test_surface_wind_bands(mph, status):
    assert ck.check_surface_wind(cond(wind_mph=mph), T).status == status


def test_gusts_shown_separately():
    assert ck.check_gusts(cond(gust_mph=25), T).status == "warn"
    missing = ck.check_gusts(cond(), T)
    assert missing.status == "n/a" and not missing.required


@pytest.mark.parametrize(
    "kwargs, status",
    [
        (dict(ceiling_ft=1200), "fail"),                # deck below apogee + 500 ft
        (dict(base_ft=1200, sky=30), "warn"),           # scattered below apogee: wait for a gap
        (dict(base_ft=1200, sky=70), "fail"),           # broken below apogee
        (dict(sky=80), "warn"),                         # overcast, height unknown
        (dict(ceiling_ft=3000, sky=80), "pass"),        # deck well above
        (dict(sky=20), "pass"),
        (dict(sky=None), "n/a"),
    ],
)
def test_clouds_vs_apogee(kwargs, status):
    apogee = ft_to_m(1038.0)   # Drago "Simulation 3"; needs clear air to 1,538 ft
    assert ck.check_clouds(cond(**kwargs), apogee, T).status == status


def test_visibility_and_precip():
    assert ck.check_visibility(cond(vis_mi=3), T).status == "fail"
    assert ck.check_visibility(cond(vis_mi=10), T).status == "pass"
    assert ck.check_precip(cond(precip=30), T).status == "warn"
    assert ck.check_precip(cond(precip=60), T).status == "fail"
    assert ck.check_precip(cond(precip=0, thunder=True), T).status == "fail"


def test_waiver(site, analyses):
    apogee = analyses["L2 Flight"].apogee_m        # 7,060 ft
    assert ck.check_waiver(apogee, site, T).status == "pass"
    low = copy.deepcopy(site)
    low.waiver_ceiling_m = ft_to_m(7500.0)
    assert ck.check_waiver(apogee, low, T).status == "warn"
    low.waiver_ceiling_m = ft_to_m(7000.0)
    assert ck.check_waiver(apogee, low, T).status == "fail"


# --- rocket checks (your Drago file) ---------------------------------------------------


def _predict(analysis, drago, wind_mph=10.0, rail_ft=8.0):
    c = cond(wind_mph=wind_mph)
    return predict(drago, analysis, c.wind_profile, Atmosphere(33.5), rail_length_m=ft_to_m(rail_ft),
                   surface_wind_ms=c.surface_wind_ms)


def test_rail_exit_and_angle_of_attack(drago, analyses):
    a = analyses["Simulation 3"]
    rail, aoa = ck.check_rail_exit(_predict(a, drago, 10.0), "8 ft rail", T)
    assert rail.status == "warn" and rail.value == "41 ft/s"   # below 52 ft/s
    assert aoa.status == "warn" and aoa.value == "19 deg"      # atan(14.7/41.5)
    _, windy = ck.check_rail_exit(_predict(a, drago, 12.0), "8 ft rail", T)
    assert windy.status == "fail"
    nothing = ck.check_rail_exit(None, None, T)
    assert [r.status for r in nothing] == ["n/a", "n/a"]


def test_stability(analyses):
    s3 = ck.check_stability(analyses["Simulation 3"], T)      # 2.72 cal, but only 9.98 % of length
    assert s3.status == "warn"
    assert s3.value == "2.72 cal / 9.98%"
    assert "9.98% of length is outside 10-20%" in s3.detail
    relaxed = {**T, "stab_low_pct": 6.0}
    assert ck.check_stability(analyses["Simulation 3"], relaxed).status == "pass"
    assert "overstable" in ck.check_stability(analyses["Simulation 7"], relaxed).detail   # 3.39 cal


def test_motor_delay(analyses):
    assert ck.check_motor_delay(analyses["L1 Flight"], T).status == "pass"      # +1.6 s backup
    assert ck.check_motor_delay(analyses["Simulation 3"], T).status == "warn"   # +7.9 s backup
    early = ck.check_motor_delay(analyses["L2 Flight"], T)
    assert early.status == "fail" and "before apogee" in early.detail           # -10 s at ~345 ft/s
    assert ck.check_motor_delay(analyses["Simulation 5"], T).status == "fail"   # 0 s delay
    primary = copy.copy(analyses["L1 Flight"])
    primary.motor_ejection_primary = True
    primary.ejection_after_apogee_s = 2.0
    assert ck.check_motor_delay(primary, T).status == "warn"
    primary.ejection_after_apogee_s = 4.0
    assert ck.check_motor_delay(primary, T).status == "fail"
    primary.motor_plugged = True
    assert ck.check_motor_delay(primary, T).status == "fail"


def test_ground_hit(drago, analyses):
    assert ck.check_ground_hit(_predict(analyses["L1 Flight"], drago), T).status == "fail"   # main never opens
    s3 = ck.check_ground_hit(_predict(analyses["Simulation 3"], drago), T)
    assert s3.status == "warn" and "Main Parachute" in s3.detail


def test_full_evaluation_on_example_rocket(dual, site):
    """Every check runs on OpenRocket's dual-deploy example; the CRMRC placeholders keep it off GO."""
    a = analyze_simulation(dual, dual.simulation("Simulation 2"))
    result = ck.evaluate(conditions=cond(wind_mph=8.0), prediction=_predict(a, dual, 8.0, rail_ft=10.0),
                         analysis=a, site=site, hazards=[], thresholds=T, rail_name="10 ft rail")
    statuses = by_status(result.results)
    assert {"wind", "gust", "clouds", "visibility", "precip", "waiver", "rail_exit", "rail_aoa", "stability",
            "delay", "ground"} <= set(statuses)
    assert statuses["wind"] == "pass" and statuses["pad"] == "warn"
    assert result.overall in ("CAUTION", "NO-GO")


def test_full_evaluation_lists_reasons(drago, analyses, site):
    a = analyses["L1 Flight"]
    p = _predict(a, drago, 8.0)
    result = ck.evaluate(conditions=cond(wind_mph=8.0), prediction=p, analysis=a, site=site, hazards=[],
                         thresholds=T, rail_name="8 ft rail")
    assert result.overall == "NO-GO"
    statuses = by_status(result.results)
    assert statuses["ground"] == "fail" and statuses["wind"] == "pass"
    assert statuses["deploy"] == "warn" and statuses["pad"] == "warn"
    assert result.reasons[0].startswith("Ground hit speed")     # failures listed first
