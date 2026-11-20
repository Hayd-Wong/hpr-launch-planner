"""Rocket library, manual entry and flight log, using OpenRocket's dual-deploy example rocket."""

import io
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from launchplanner.checks import default_thresholds
from launchplanner.flightlog import actual_from_inputs, compare, prediction_record, suggest_tuning
from launchplanner.library import RocketLibrary, compare_summaries
from launchplanner.manual import ManualDevice, ManualFlight, ManualRocket
from launchplanner.model.predict import predict
from launchplanner.planner import plan_hour
from launchplanner.sites import SiteStore
from launchplanner.units import ft_to_m, in_to_m, m_to_ft, mph_to_ms
from launchplanner.weather import manual_conditions
from tests.conftest import DUAL_PATH

ROOT = Path(__file__).resolve().parents[1]
DUAL = DUAL_PATH.read_bytes()
NAME = "Dual parachute deployment"
MAIN = 'Elliptical 12-Gore 42" Parachute'
MAIN_ID = "f8ac6967-22c4-433c-9548-c1ee9d28c0eb"
SIM = "Simulation 2"


def rezip(xml: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rocket.ork", xml)
    return buf.getvalue()


def dual_xml() -> bytes:
    with zipfile.ZipFile(DUAL_PATH) as zf:
        return zf.read("rocket.ork")


def bigger_main() -> bytes:
    """The same rocket with a 48 in main instead of 42 in."""
    return rezip(dual_xml().replace(b"<diameter>1.0668</diameter>", b"<diameter>1.2192</diameter>", 1))


def without_sims() -> bytes:
    return rezip(re.sub(rb"<simulations>.*</simulations>", b"", dual_xml(), flags=re.S))


@pytest.fixture
def lib(tmp_path):
    return RocketLibrary(tmp_path)


@pytest.fixture(scope="module")
def site():
    return SiteStore(ROOT / "config" / "sites").get("crmrc")


@pytest.fixture(scope="module")
def sim_config(dual):
    return dual.simulation(SIM).config_id


def calm(wind_mph=8.0, from_deg=300.0):
    return manual_conditions(datetime(2026, 11, 21, 15, tzinfo=timezone.utc), mph_to_ms(wind_mph), from_deg)


def test_import_new_rocket_keeps_original_file(lib, tmp_path):
    check = lib.check_import(DUAL, "Dual parachute deployment.ork")
    assert check.existing is None and check.duplicate is None
    v = lib.save_import(DUAL, "Dual parachute deployment.ork", check=check)
    assert v.version_no == 1 and v.source == "ork"
    assert (tmp_path / v.file_path).read_bytes() == DUAL
    [rocket] = lib.rockets()
    assert rocket.name == NAME and rocket.version_count == 1
    assert len(v.summary["simulations"]) == 6
    assert v.summary["recovery"][MAIN]["size (in)"] == 42.0
    assert v.summary["simulations"]["Simulation 1"]["apogee (ft)"] == round(m_to_ft(592.721))


def test_same_name_becomes_new_version_and_versions_compare(lib):
    v1 = lib.save_import(DUAL, "dual.ork")
    again = lib.check_import(DUAL, "dual.ork")
    assert again.duplicate.id == v1.id                         # identical file
    upgraded = lib.check_import(bigger_main(), "dual_48in_main.ork")
    assert upgraded.existing.id == v1.rocket_id and upgraded.duplicate is None
    v2 = lib.save_import(bigger_main(), "dual_48in_main.ork", rocket_id=upgraded.existing.id, check=upgraded)
    assert v2.version_no == 2 and len(lib.versions(v1.rocket_id)) == 2
    changed = {row[0]: row for row in compare_summaries(v1.summary, v2.summary) if row[3]}
    assert changed[f"recovery / {MAIN} / size (in)"][1:3] == (42.0, 48.0)


def test_separate_rocket_with_same_name_gets_suffix(lib):
    lib.save_import(DUAL, "a.ork")
    lib.save_import(bigger_main(), "b.ork", rocket_id=None)
    assert [r.name for r in lib.rockets()] == [NAME, f"{NAME} (2)"]


def test_hand_fills_apply_on_load(lib):
    v = lib.save_import(DUAL, "dual.ork")
    lib.set_fills(v.id, {f"recovery.{MAIN_ID}.cd": 1.2, "descent_mass_kg": 2.0, "length_m": ""})
    design = lib.load_design(v.id)
    assert design.device(MAIN_ID).cd == 1.2 and not design.device(MAIN_ID).cd_auto
    assert any("Filled in by hand" in i.message for i in design.issues)


def test_selection_plans_a_flight(lib, site, sim_config):
    v = lib.save_import(DUAL, "dual.ork")
    sel = lib.selection(v.id, sim_config, SIM)
    assert sel.weathercock is not None and sel.analysis.sim_name == SIM
    assert NAME in sel.label
    plan = plan_hour(sel, site, site.pad(), site.rails[1], calm(), default_thresholds())
    assert plan.prediction is not None


def test_manual_rocket(lib, site):
    spec = ManualRocket(
        name="Scratch 54", motor_label="Cesaroni J357", diameter_m=in_to_m(4.0), length_m=in_to_m(60.0),
        devices=[ManualDevice("Drogue", diameter_m=in_to_m(24.0)),
                 ManualDevice("Main", diameter_m=in_to_m(72.0), deploy_event="altitude", deploy_altitude_m=ft_to_m(700))],
        flight=ManualFlight(apogee_m=ft_to_m(3200.0), descent_mass_kg=3.2, time_to_apogee_s=14.0, burnout_time_s=2.0,
                            rail_length_m=ft_to_m(8.0), rail_exit_velocity_ms=20.0, stability_cal=1.6,
                            motor_delay_s=13.0, weathercock_m_per_ms=20.0))
    v = lib.save_manual(spec)
    assert v.source == "manual"
    sel = lib.selection(v.id, None, None)
    assert sel.analysis.ejection_after_apogee_s == pytest.approx(1.0)
    plan = plan_hour(sel, site, site.pad(), site.rails[1], calm(), default_thresholds())
    keys = {r.key: r.status for r in plan.gonogo.results}
    assert keys["estimates"] == "warn"                          # descent rates estimated, not simulated
    assert plan.prediction.apogee.upwind_offset_m == pytest.approx(20.0 * mph_to_ms(8.0), rel=1e-6)


def test_ork_without_sims_needs_hand_flight_values(lib, site, sim_config):
    v = lib.save_import(without_sims(), "no_sims.ork")
    with pytest.raises(ValueError, match="enter flight values"):
        lib.selection(v.id, sim_config, None)
    lib.set_manual_flight(v.id, {"apogee_m": 600.0, "descent_mass_kg": 2.0, "rail_length_m": 3.0,
                                 "rail_exit_velocity_ms": 25.0})
    sel = lib.selection(v.id, sim_config, None)
    plan = plan_hour(sel, site, site.pad(), site.rails[1], calm(), default_thresholds())
    assert plan.prediction is not None and plan.prediction.phases[0].source == "estimate"


def test_flight_log_and_tuning(lib, site, sim_config):
    v = lib.save_import(DUAL, "dual.ork")
    sel = lib.selection(v.id, sim_config, SIM)
    plan = plan_hour(sel, site, site.pad(), site.rails[1], calm(10.0, 270.0), default_thresholds())
    record = prediction_record(plan, sel, site, site.rails[1], sim_config)
    flight = lib.log_flight(v.rocket_id, v.id, site_id=site.id, planned_for=record["planned_for"],
                            config_label="test", sim_name=SIM, prediction=record)
    assert not flight.flown

    # Pretend the real descent was 20 % slower than simulated: generate where it would land.
    truth = predict(sel.design, sel.analysis, plan.conditions.wind_profile, plan.conditions.atmosphere(site.elevation_m),
                    weathercock=sel.weathercock, descent_rate_factor=0.8)
    lat, lon = site.frame().to_latlon(truth.landing_east_m, truth.landing_north_m)
    lib.record_actual(flight.id, actual_from_inputs(2250.0, lat, lon, wind_mph=10.0, wind_from_deg=270.0))
    [logged] = lib.flights(v.rocket_id)
    assert logged.flown

    cmp_ = compare(logged.prediction, logged.actual)
    assert cmp_.apogee_error_ft == pytest.approx(2250.0 - m_to_ft(sel.analysis.apogee_m))
    assert cmp_.landing_miss_ft > 20.0
    assert cmp_.downwind_ft == pytest.approx(cmp_.landing_miss_ft, rel=0.01)   # all of it downwind (east)
    assert abs(cmp_.crosswind_ft) < 1.0

    suggestion = suggest_tuning([(sel, logged.prediction, logged.actual)])
    assert suggestion.tuning.descent_rate_factor == pytest.approx(0.8, abs=0.03)
    assert suggestion.rms_miss_after_ft < 3.0 < suggestion.rms_miss_before_ft
    lib.set_tuning(v.rocket_id, suggestion.tuning)
    assert lib.rocket(v.rocket_id).tuning_factors.descent_rate_factor == pytest.approx(0.8, abs=0.03)
