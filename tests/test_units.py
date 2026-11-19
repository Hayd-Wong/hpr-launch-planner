import numpy as np
import pytest

from launchplanner import units as u


def test_exact_definitions():
    assert u.ft_to_m(1.0) == pytest.approx(0.3048)
    assert u.mph_to_ms(1.0) == pytest.approx(0.44704)
    assert u.in_to_m(36.0) == pytest.approx(0.9144)
    assert u.lb_to_kg(1.0) == pytest.approx(0.45359237)


def test_round_trips():
    for x in (0.0, 1.0, 52.0, 1664.0):
        assert u.m_to_ft(u.ft_to_m(x)) == pytest.approx(x)
        assert u.ms_to_mph(u.mph_to_ms(x)) == pytest.approx(x)
        assert u.ms_to_fps(u.fps_to_ms(x)) == pytest.approx(x)
        assert u.c_to_f(u.f_to_c(x)) == pytest.approx(x)


def test_familiar_values():
    assert u.mph_to_ms(20.0) == pytest.approx(8.9408)        # NAR HPR wind limit
    assert u.fps_to_ms(52.0) == pytest.approx(15.8496)       # rail-exit guideline
    assert u.ms_to_fps(u.mph_to_ms(10.0)) == pytest.approx(14.6667, abs=1e-4)
    assert u.kmh_to_ms(36.0) == pytest.approx(10.0)
    assert u.f_to_c(32.0) == pytest.approx(0.0)


def test_weathercock_gain_conversion():
    # 1 m of offset per 1 m/s of wind = 3.28084 ft per 2.23694 mph
    assert u.m_per_ms_to_ft_per_mph(1.0) == pytest.approx(1.466667, rel=1e-6)


def test_numpy_arrays():
    arr = np.array([0.0, 10.0, 20.0])
    np.testing.assert_allclose(u.mph_to_ms(arr), arr * 0.44704)
