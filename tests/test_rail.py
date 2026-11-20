import copy
import math

import pytest

from launchplanner.model.rail import angle_of_attack_deg, rail_exit
from launchplanner.ork.flightdata import analyze_simulation
from launchplanner.units import fps_to_ms, ft_to_m, mph_to_ms


@pytest.fixture(scope="module")
def sim(dual):
    """OpenRocket's dual-deploy example, 'Simulation 2' (10 ft rail in the sim)."""
    return analyze_simulation(dual, dual.simulation("Simulation 2"))


def test_angle_of_attack_formula():
    # 10 mph crosswind (14.67 ft/s) at 60 ft/s off the rail: atan(14.67/60) = 13.7 deg
    assert angle_of_attack_deg(mph_to_ms(10.0), fps_to_ms(60.0)) == pytest.approx(13.74, abs=0.01)
    assert angle_of_attack_deg(0.0, 15.0) == 0.0


def test_sim_rail_reproduces_openrocket(sim, dual):
    """At the sim's own rail length we read the speed at exactly that travel, which is at or just
    below OpenRocket's value (taken at the first saved sample past the rail end)."""
    r = rail_exit(sim, sim.rail_length_m)
    reported = dual.simulation("Simulation 2").summary.rail_exit_velocity_ms
    assert r.velocity_ms == pytest.approx(reported, rel=0.05)
    assert r.velocity_ms <= reported
    assert r.method == "sim time series"


def test_longer_rail_is_faster(sim):
    v10 = rail_exit(sim, ft_to_m(10.0)).velocity_ms
    v12 = rail_exit(sim, ft_to_m(12.0))
    assert v12.velocity_ms > v10
    assert "past the sim's rail end" in v12.method


def test_wind_and_gust_angles(sim):
    r = rail_exit(sim, ft_to_m(8.0), wind_ms=mph_to_ms(10.0), gust_ms=mph_to_ms(20.0))
    assert r.aoa_deg == pytest.approx(math.degrees(math.atan(mph_to_ms(10.0) / r.velocity_ms)))
    assert r.aoa_gust_deg > r.aoa_deg


def test_rail_button_offset_shortens_travel(sim):
    full = rail_exit(sim, ft_to_m(8.0))
    offset = rail_exit(sim, ft_to_m(8.0), button_offset_m=0.3)
    assert offset.effective_length_m == pytest.approx(ft_to_m(8.0) - 0.3)
    assert offset.velocity_ms < full.velocity_ms


def test_sqrt_scaling_without_time_series(sim):
    """No time series: v^2 = 2*a*s with constant acceleration, so v scales as sqrt(L)."""
    bare = copy.copy(sim)
    bare.path_length_m = bare.path_length_m[:0]
    bare.path_velocity_ms = bare.path_velocity_ms[:0]
    r = rail_exit(bare, 2 * sim.rail_length_m)
    assert r.velocity_ms == pytest.approx(sim.rail_exit_velocity_ms * math.sqrt(2.0))
    assert "estimate" in r.method


def test_manual_and_missing():
    assert rail_exit(None, 2.4, manual_velocity_ms=17.0).velocity_ms == 17.0
    assert rail_exit(None, 2.4).velocity_ms is None
