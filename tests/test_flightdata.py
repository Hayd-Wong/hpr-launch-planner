import copy
import gzip
import math

import numpy as np
import pytest

from launchplanner import units as u
from launchplanner.ork import parse_ork_bytes, parse_ork_file
from launchplanner.ork.flightdata import analyze_simulation, estimate_descent_phases
from launchplanner.ork.models import Source
from tests.conftest import EXAMPLE_PATHS, LEGACY_XML

A_DROGUE = math.pi * 0.4572**2 / 4
A_MAIN = math.pi * 1.524**2 / 4


@pytest.fixture(scope="module")
def sim3(drago):
    return analyze_simulation(drago, drago.simulation("Simulation 3"))


def test_rail_exit_velocity_at_sim_rail(drago):
    """Interpolated at exactly the rail length, so at or just below OpenRocket's value,
    which is taken at the first saved sample past the rail end."""
    for sim in drago.simulations:
        a = analyze_simulation(drago, sim)
        reported = sim.summary.rail_exit_velocity_ms
        assert a.rail_exit_velocity_ms == pytest.approx(reported, rel=0.05)
        assert a.rail_exit_velocity_ms <= reported + 0.05


def test_measured_drag_matches_chute_design(sim3):
    drogue, both = sim3.descent_phases
    assert drogue.device_names == ["Drogue Parachute"] and drogue.trigger.event == "apogee"
    assert both.opened == ["Main Parachute"] and both.trigger.altitude_m == pytest.approx(182.88)
    assert drogue.beta_m2_kg == pytest.approx(0.8 * A_DROGUE / 6.610, rel=2e-3)
    assert both.beta_m2_kg == pytest.approx(0.8 * (A_DROGUE + A_MAIN) / 6.610, rel=2e-3)
    assert drogue.source == Source.SIM
    # Steady rates near the ground (sea-level ISA): about 94 ft/s under the drogue, 27 ft/s under both.
    assert u.ms_to_fps(drogue.descent_rate_ms(1.225)) == pytest.approx(93.4, abs=0.5)
    assert u.ms_to_fps(both.descent_rate_ms(1.225)) == pytest.approx(26.8, abs=0.3)


def test_wind_direction_confirmed(sim3):
    assert sim3.wind_check.agrees is True
    assert sim3.wind_check.used_from_deg == pytest.approx(90.0)


def test_weathercock_calibration(sim3):
    wc = sim3.weathercock
    assert wc.wind_speed_ms == pytest.approx(2.0)
    assert wc.upwind_offset_m == pytest.approx(42.65, abs=0.05)      # apogee 140 ft upwind (east)
    assert abs(wc.crosswind_offset_m) < 0.05
    assert wc.offset_per_ms == pytest.approx(21.33, abs=0.03)
    assert u.m_per_ms_to_ft_per_mph(wc.offset_per_ms) == pytest.approx(31.3, abs=0.1)
    assert wc.upwind_velocity_ms == pytest.approx(5.20, abs=0.02)     # still moving upwind at apogee


def test_stability_and_landing(sim3):
    assert sim3.stability_rail_exit_cal == pytest.approx(2.72, abs=0.01)
    assert sim3.stability_rail_exit_pct == pytest.approx(9.98, abs=0.05)
    assert sim3.stability_max_cal > sim3.stability_min_cal
    assert len(sim3.stability_time_s) == len(sim3.stability_cal) > 10
    assert (sim3.landing_east_m, sim3.landing_north_m) == pytest.approx((14.50, 0.02), abs=0.02)
    assert sim3.descent_mass_kg == pytest.approx(6.610, abs=1e-3)


def test_l1_flight_main_never_opens(drago):
    a = analyze_simulation(drago, drago.simulation("L1 Flight"))
    assert len(a.descent_phases) == 1
    assert u.ms_to_fps(a.ground_hit_velocity_ms) == pytest.approx(92.4, abs=0.5)
    assert any("never deployed" in i.message and "below its deploy altitude" in i.message for i in a.issues)
    assert a.ejection_after_apogee_s == pytest.approx(1.56, abs=0.01)   # 6 s delay: 1.6 s after apogee


def test_zero_delay_fires_at_burnout(drago):
    a = analyze_simulation(drago, drago.simulation("Simulation 5"))     # Loki K960, delay 0
    assert a.motor_delay_s == 0.0
    assert a.ejection_after_apogee_s == pytest.approx(-17.6, abs=0.05)
    assert a.ejection_velocity_ms > 200.0
    assert not a.motor_ejection_primary    # the chutes deploy electronically


def test_reversed_wind_convention_is_detected(dual):
    """A file whose wind direction means 'toward' instead of 'from' gets caught and corrected."""
    good = analyze_simulation(dual, dual.simulation("Simulation 2"))
    sim = copy.deepcopy(dual.simulation("Simulation 2"))
    sim.conditions.wind_from_deg = 270.0
    sim.main_branch.columns["wind_direction"] = sim.main_branch.columns["wind_direction"] + math.pi
    a = analyze_simulation(dual, sim)
    assert a.wind_check.agrees is False
    assert a.wind_check.used_from_deg == pytest.approx(90.0)
    assert a.descent_phases[0].beta_m2_kg == pytest.approx(good.descent_phases[0].beta_m2_kg, rel=1e-9)
    assert a.weathercock.upwind_offset_m == pytest.approx(good.weathercock.upwind_offset_m, abs=1e-9)


def test_example_dual_deploy_analysis(dual):
    """Every sim of OpenRocket's dual-deploy example: two descent phases, wind direction
    confirmed, weathercocking calibrated, rail exit consistent with OpenRocket's summary."""
    for sim in dual.simulations:
        a = analyze_simulation(dual, sim)
        drogue, both = a.descent_phases
        assert drogue.trigger.event == "apogee"
        assert both.trigger.event == "altitude" and both.trigger.altitude_m == pytest.approx(152.4)
        assert a.wind_check.agrees is True and a.wind_check.used_from_deg == pytest.approx(90.0)
        assert a.weathercock is not None and a.weathercock.upwind_offset_m > 0
        assert a.rail_exit_velocity_ms == pytest.approx(sim.summary.rail_exit_velocity_ms, rel=0.05)
        assert both.descent_rate_ms(1.225) < drogue.descent_rate_ms(1.225)   # the main slows it down
        assert a.landing_east_m is not None and a.stability_rail_exit_cal > 1.0


def test_drag_measured_for_every_example_rocket():
    """For every sim in the OpenRocket examples, measured beta matches sum(Cd*A)/m from the design.

    OpenRocket saves the mass column rounded to 0.001 kg, so the design value is only
    good to about 0.0005/m (1.3 % for the 39 g deployable payload). The tolerance
    allows for that rounding on top of 0.3 %.
    """
    checked = 0
    for path in EXAMPLE_PATHS:
        design = parse_ork_file(path)
        for sim in design.simulations:
            a = analyze_simulation(design, sim)
            for phase in a.descent_phases:
                if phase.beta_m2_kg is None or phase.beta_design_m2_kg is None:
                    continue
                cda = sum(design.device(i).cd_area_m2() for i in phase.device_ids)
                mass = cda / phase.beta_design_m2_kg
                tolerance = 0.003 + 0.0006 / mass
                assert phase.beta_m2_kg == pytest.approx(phase.beta_design_m2_kg, rel=tolerance), \
                    f"{path.stem} / {sim.name} / phase {phase.index}"
                checked += 1
    assert checked > 50


def test_estimates_without_sim_data(drago):
    phases, issues = estimate_descent_phases(drago, drago.simulation("Simulation 3").config_id, 6.61)
    assert [p.device_names for p in phases] == [["Drogue Parachute"], ["Drogue Parachute", "Main Parachute"]]
    assert phases[0].beta() == pytest.approx(0.8 * A_DROGUE / 6.61)
    assert phases[1].trigger.altitude_m == pytest.approx(182.88)
    assert all(p.source == Source.ESTIMATE for p in phases)
    assert any("ESTIMATES" in i.message for i in issues)


def test_estimates_skip_main_above_apogee_and_need_mass(drago):
    cfg = drago.simulation("L1 Flight").config_id
    phases, issues = estimate_descent_phases(drago, cfg, 6.6, apogee_m=137.0)
    assert len(phases) == 1 and any("above apogee" in i.message for i in issues)
    phases, issues = estimate_descent_phases(drago, cfg, None)
    assert phases == [] and issues[0].severity == "error"


def test_legacy_file_does_not_crash():
    design = parse_ork_bytes(gzip.compress(LEGACY_XML))
    a = analyze_simulation(design, design.simulations[0])
    assert a.apogee_m == pytest.approx(150.0)
    assert any("Out of date" in i.message for i in a.issues)


def test_summary_only_sim_returns_summary_values(drago):
    sim = copy.deepcopy(drago.simulation("Simulation 3"))
    sim.branches = []
    a = analyze_simulation(drago, sim)
    assert not a.has_time_series
    assert a.apogee_m == pytest.approx(316.434)
    assert a.descent_phases == []
    assert np.isclose(a.rail_exit_velocity_ms, 12.688)
