import pytest

from launchplanner.model.weathercock import WeathercockModel, apogee_state, ascent_mean_wind
from launchplanner.ork.flightdata import WeathercockCalibration, analyze_simulation
from launchplanner.wind import WindProfile


@pytest.fixture(scope="module")
def sim3(drago):
    return analyze_simulation(drago, drago.simulation("Simulation 3"))


@pytest.fixture(scope="module")
def model(sim3):
    return WeathercockModel.from_calibrations([sim3.weathercock])


def test_reproduces_the_sim_at_its_own_wind(sim3, model):
    s = apogee_state(model, sim3, sim3.wind_profile)
    assert (s.east_m, s.north_m) == pytest.approx((sim3.apogee_east_m, sim3.apogee_north_m), abs=0.01)
    assert s.v_east_ms == pytest.approx(5.20, abs=0.02)
    assert s.altitude_m == pytest.approx(316.4, abs=0.1)
    assert not s.notes


def test_offset_scales_with_wind_speed(sim3, model):
    s = apogee_state(model, sim3, WindProfile.constant(4.0, 90.0))   # twice the sim's wind
    assert s.east_m == pytest.approx(2 * 42.65, abs=0.1)


def test_offset_points_into_the_wind(sim3, model):
    s = apogee_state(model, sim3, WindProfile.constant(2.0, 0.0))    # north wind -> apogee to the north
    assert s.north_m == pytest.approx(42.65, abs=0.05)
    assert abs(s.east_m) < 0.05
    assert s.v_north_ms == pytest.approx(5.20, abs=0.02)


def test_two_winds_fit_a_curve():
    calibs = [WeathercockCalibration(2.0, 90.0, 40.0, 0.0, 5.0, 0.0),
              WeathercockCalibration(6.0, 90.0, 150.0, 0.0, 14.0, 0.0)]
    m = WeathercockModel.from_calibrations(calibs)
    assert m.offset_m(2.0) == pytest.approx(40.0) and m.offset_m(6.0) == pytest.approx(150.0)
    assert m.k2 != 0.0
    assert m.velocity_ms(6.0) == pytest.approx(14.0)


def test_extrapolation_warning(sim3, model):
    s = apogee_state(model, sim3, WindProfile.constant(9.0, 90.0))   # 4.5x the sim's 2 m/s
    assert any("extrapolated" in n for n in s.notes)


def test_no_calibration_keeps_apogee_over_pad(sim3):
    s = apogee_state(None, sim3, WindProfile.constant(5.0, 0.0))
    assert (s.east_m, s.north_m) == (0.0, 0.0)
    assert s.notes


def test_mean_wind_over_ascent(sim3):
    const = WindProfile.constant(3.0, 180.0)
    assert ascent_mean_wind(const, sim3) == pytest.approx(const.at(0.0))
    sheared = WindProfile.from_speed_direction([0.0, 316.0], [0.0, 10.0], [90.0, 90.0])
    east, _ = ascent_mean_wind(sheared, sim3)
    assert -10.0 < east < 0.0      # between the ground and apogee values
