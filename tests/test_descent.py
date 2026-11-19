"""Descent models checked against hand calculations and exact solutions."""

import math

import numpy as np
import pytest

from launchplanner.atmosphere import G0, Atmosphere, ConstantDensity
from launchplanner.model.descent import RecoveryPhase, active_phases, full_descent, layer_descent
from launchplanner.units import fps_to_ms, ft_to_m, m_to_ft, mph_to_ms
from launchplanner.wind import WindProfile

RHO = 1.225
ATM = ConstantDensity(RHO)


def beta_for(rate_fps: float, rho: float = RHO) -> float:
    """beta that gives this steady descent rate: v = sqrt(2*g/(rho*beta)) => beta = 2*g/(rho*v^2)."""
    return 2.0 * G0 / (rho * fps_to_ms(rate_fps) ** 2)


# Hand-calculated case: apogee 2,000 ft; drogue at 75 ft/s down to 700 ft, then main at
# 20 ft/s; a 10 mph wind from the west everywhere; density held constant.
#   t_drogue = (2000 - 700) / 75 = 17.333 s
#   t_main   =  700 / 20         = 35.000 s
#   total    = 52.333 s
#   drift    = 14.667 ft/s * 52.333 s = 767.6 ft toward the east
PHASES = [
    RecoveryPhase("drogue", beta_for(75.0)),
    RecoveryPhase("drogue + main", beta_for(20.0), deploy_altitude_m=ft_to_m(700.0)),
]
WEST_10MPH = WindProfile.constant(mph_to_ms(10.0), 270.0)


def test_hand_calculation_constant_wind():
    r = layer_descent(ft_to_m(2000.0), PHASES, WEST_10MPH, ATM)
    assert r.descent_time_s == pytest.approx(52.3333, abs=1e-3)
    assert m_to_ft(r.landing_east_m) == pytest.approx(767.56, abs=0.05)
    assert r.landing_north_m == pytest.approx(0.0, abs=1e-9)
    t_drogue = sum(lay.time_s for lay in r.layers if lay.phase_index == 0)
    t_main = sum(lay.time_s for lay in r.layers if lay.phase_index == 1)
    assert (t_drogue, t_main) == pytest.approx((17.3333, 35.0), abs=1e-3)
    assert m_to_ft(r.ground_speed_ms) == pytest.approx(20.0, rel=1e-9)


@pytest.mark.parametrize("layer_ft", [5.0, 25.0, 33.3, 100.0, 1300.0])
def test_layer_thickness_does_not_matter_for_uniform_conditions(layer_ft):
    r = layer_descent(ft_to_m(2000.0), PHASES, WEST_10MPH, ATM, layer_m=ft_to_m(layer_ft))
    assert m_to_ft(r.landing_east_m) == pytest.approx(767.56, abs=0.05)


def test_hand_calculation_wind_shear():
    # 5 mph below the main deploy altitude, 15 mph above it:
    #   15 mph = 22 ft/s for 17.333 s -> 381.3 ft;  5 mph = 7.333 ft/s for 35 s -> 256.7 ft;  638.0 ft
    step = ft_to_m(700.0)
    wind = WindProfile.from_speed_direction([0.0, step - 0.01, step + 0.01, 5000.0],
                                            mph_to_ms(np.array([5.0, 5.0, 15.0, 15.0])), [270.0] * 4)
    r = layer_descent(ft_to_m(2000.0), PHASES, wind, ATM)
    assert m_to_ft(r.landing_east_m) == pytest.approx(638.0, abs=0.1)


def test_full_model_matches_hand_calc_plus_exact_transient():
    """Started at terminal speed and already drifting with the wind, the full model differs
    from the hand calculation only by the main-opening transient. Integrating
    dv/dt = g*(1 - v^2/v_t^2) from v0 down to v_t, the time saved versus steady descent is

        dt_saved = (v_t/g) * ln((1 + v0/v_t) / 2)

    0.538 s here (75 -> 20 ft/s), i.e. 7.9 ft less drift."""
    r = full_descent(ft_to_m(2000.0), PHASES, WEST_10MPH, ATM, start_v_east_ms=mph_to_ms(10.0),
                     start_v_up_ms=-fps_to_ms(75.0))
    vt, v0 = fps_to_ms(20.0), fps_to_ms(75.0)
    dt_saved = (vt / G0) * math.log((1.0 + v0 / vt) / 2.0)
    assert dt_saved == pytest.approx(0.538, abs=1e-3)
    expected_ft = m_to_ft(mph_to_ms(10.0) * (52.3333 - dt_saved))
    assert m_to_ft(r.landing_east_m) == pytest.approx(expected_ft, rel=1e-3)
    assert r.descent_time_s == pytest.approx(52.3333 - dt_saved, rel=1e-3)
    assert m_to_ft(r.ground_speed_ms) == pytest.approx(20.0, rel=1e-3)


def test_full_model_matches_exact_fall_from_rest():
    """Falling from rest under quadratic drag has an exact solution:
        h0 - h(t) = (v_t^2/g) * ln(cosh(g*t/v_t))  =>  t_ground = (v_t/g) * arccosh(exp(g*h0/v_t^2))"""
    vt, h0 = 20.0, 1000.0
    phase = RecoveryPhase("chute", 2.0 * G0 / (RHO * vt**2))
    r = full_descent(h0, [phase], WindProfile.constant(0.0, 0.0), ATM)
    t_exact = (vt / G0) * math.acosh(math.exp(G0 * h0 / vt**2))
    assert r.descent_time_s == pytest.approx(t_exact, rel=1e-6)
    assert r.ground_speed_ms == pytest.approx(vt, rel=1e-6)


def test_full_model_carries_the_apogee_velocity():
    """With no wind, a rocket moving sideways at apogee keeps going for a while: about
    1 to 1.6 x u0*v_t/g. The layer model ignores this."""
    vt, u0 = 28.0, 7.0
    phase = RecoveryPhase("drogue", 2.0 * G0 / (RHO * vt**2))
    calm = WindProfile.constant(0.0, 0.0)
    full = full_descent(500.0, [phase], calm, ATM, start_v_east_ms=u0)
    layer = layer_descent(500.0, [phase], calm, ATM)
    assert layer.landing_east_m == 0.0
    assert 1.0 * u0 * vt / G0 < full.landing_east_m < 1.6 * u0 * vt / G0
    assert abs(full.landing_north_m) < 1e-9


def test_main_above_apogee_never_opens():
    phases = [RecoveryPhase("drogue", beta_for(75.0)),
              RecoveryPhase("drogue + main", beta_for(20.0), deploy_altitude_m=300.0)]
    assert len(active_phases(phases, 200.0)) == 1
    r = layer_descent(200.0, phases, WEST_10MPH, ATM)
    assert r.descent_time_s == pytest.approx(200.0 / fps_to_ms(75.0))
    full = full_descent(200.0, phases, WEST_10MPH, ATM)
    assert full.ground_speed_ms == pytest.approx(fps_to_ms(75.0), rel=0.01)


def test_layer_breakdown_adds_up():
    for r in (layer_descent(ft_to_m(2000.0), PHASES, WEST_10MPH, ATM),
              full_descent(ft_to_m(2000.0), PHASES, WEST_10MPH, ATM)):
        assert sum(lay.time_s for lay in r.layers) == pytest.approx(r.descent_time_s, rel=1e-3)
        assert sum(lay.drift_east_m for lay in r.layers) == pytest.approx(r.drift_east_m, rel=1e-3)
        assert r.layers[0].top_m == pytest.approx(ft_to_m(2000.0))
        assert r.layers[-1].bottom_m == 0.0


def test_density_makes_descent_faster_aloft():
    """v_t is proportional to 1/sqrt(rho): 4.98 % faster at 1 km than at sea level (ISA)."""
    phase = RecoveryPhase("chute", beta_for(20.0))
    atm = Atmosphere()
    ratio = phase.terminal_velocity_ms(atm.density(1000.0)) / phase.terminal_velocity_ms(atm.density(0.0))
    assert ratio == pytest.approx(math.sqrt(1.2250 / 1.1116), rel=2e-4)
    # So with real air the descent takes a little less time than the constant-density hand calc.
    real = layer_descent(ft_to_m(2000.0), PHASES, WEST_10MPH, atm)
    assert real.descent_time_s < 52.3333


def test_free_fall_delay_before_deployment():
    phase = RecoveryPhase("chute", beta_for(20.0))
    calm = WindProfile.constant(0.0, 0.0)
    delayed = full_descent(500.0, [phase], calm, ATM, free_fall_s=2.0)
    on_time = full_descent(500.0, [phase], calm, ATM)
    # Falling 2 s without drag drops ~19.6 m, so the chute opens lower and the descent is shorter.
    assert delayed.phase_open_altitudes_m[0] == pytest.approx(500.0 - 0.5 * G0 * 4.0, abs=0.5)
    assert delayed.descent_time_s < on_time.descent_time_s
