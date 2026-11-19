import numpy as np
import pytest

from launchplanner.geo import angle_between_deg
from launchplanner.wind import WindProfile


def test_constant_profile_everywhere():
    wp = WindProfile.constant(5.0, 270.0)
    for h in (0.0, 100.0, 3000.0):
        assert wp.at(h) == pytest.approx((5.0, 0.0))     # west wind blows toward the east


def test_components_interpolated_and_ends_held():
    wp = WindProfile(np.array([0.0, 100.0]), np.array([0.0, 10.0]), np.array([4.0, 0.0]))
    assert wp.at(50.0) == pytest.approx((5.0, 2.0))
    assert wp.at(-5.0) == pytest.approx((0.0, 4.0))
    assert wp.at(500.0) == pytest.approx((10.0, 0.0))


def test_no_wraparound_problem():
    # 350 deg at the ground, 10 deg at 100 m: halfway up it's a north wind, not a south wind.
    wp = WindProfile.from_speed_direction([0.0, 100.0], [8.0, 8.0], [350.0, 10.0])
    speed, direction = wp.speed_direction_at(50.0)
    assert angle_between_deg(direction, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert speed == pytest.approx(8.0 * np.cos(np.radians(10.0)))


def test_rotate_and_scale():
    wp = WindProfile.constant(6.0, 0.0)
    speed, direction = wp.rotated(90.0).speed_direction_at(0.0)
    assert speed == pytest.approx(6.0) and direction == pytest.approx(90.0)
    assert wp.scaled(1.25).speed_direction_at(0.0)[0] == pytest.approx(7.5)


def test_time_weighted_mean():
    wp = WindProfile(np.array([0.0, 100.0]), np.array([0.0, 10.0]), np.array([0.0, 0.0]))
    # Climbing steadily from 0 to 100 m: the mean is the midpoint value.
    assert wp.mean_along([0.0, 50.0, 100.0], [0.0, 1.0, 2.0]) == pytest.approx((5.0, 0.0))
    # Lingering low (slow at the bottom) weights the low, light wind more.
    e_slow, _ = wp.mean_along([0.0, 10.0, 100.0], [0.0, 9.0, 10.0])
    assert e_slow < 5.0


def test_points_are_sorted_and_validated():
    wp = WindProfile(np.array([100.0, 0.0]), np.array([10.0, 0.0]), np.array([0.0, 0.0]))
    assert wp.height_agl_m.tolist() == [0.0, 100.0]
    with pytest.raises(ValueError):
        WindProfile(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError):
        WindProfile(np.array([0.0, 1.0]), np.array([1.0]), np.array([1.0, 2.0]))
