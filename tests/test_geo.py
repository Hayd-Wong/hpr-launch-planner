import numpy as np
import pytest

from launchplanner.geo import (
    LocalFrame,
    angle_between_deg,
    bearing_deg,
    compass_point,
    magnetic_to_true,
    radii_of_curvature,
    wind_from_vector,
    wind_vector,
)


def test_radii_of_curvature_at_45_deg():
    m, n = radii_of_curvature(45.0)
    assert m == pytest.approx(6_367_381.8, abs=1.0)
    assert n == pytest.approx(6_388_838.3, abs=1.0)


def test_local_frame_round_trip_and_scale():
    frame = LocalFrame(44.85, -73.15)
    east, north = frame.to_local(44.85 + 1 / 60, -73.15)
    assert east == pytest.approx(0.0, abs=1e-9)
    assert north == pytest.approx(1852.0, abs=5.0)   # one arc-minute of latitude ~ 1 nautical mile
    lat, lon = frame.to_latlon(250.0, -400.0)
    e2, n2 = frame.to_local(lat, lon)
    assert (e2, n2) == pytest.approx((250.0, -400.0), abs=1e-6)


def test_local_frame_arrays():
    frame = LocalFrame(44.85, -73.15)
    lat, lon = frame.to_latlon(np.array([0.0, 100.0]), np.array([0.0, 100.0]))
    e, n = frame.to_local(lat, lon)
    np.testing.assert_allclose(e, [0.0, 100.0], atol=1e-6)
    np.testing.assert_allclose(n, [0.0, 100.0], atol=1e-6)


@pytest.mark.parametrize(
    "from_deg, expected",
    [(0.0, (0.0, -10.0)), (90.0, (-10.0, 0.0)), (180.0, (0.0, 10.0)), (270.0, (10.0, 0.0))],
)
def test_wind_vector_points_downwind(from_deg, expected):
    assert wind_vector(10.0, from_deg) == pytest.approx(expected, abs=1e-12)


def test_wind_from_vector_inverts_wind_vector():
    for from_deg in (0.0, 45.0, 135.0, 225.0, 337.5):
        speed, back = wind_from_vector(*wind_vector(7.0, from_deg))
        assert speed == pytest.approx(7.0)
        assert angle_between_deg(back, from_deg) == pytest.approx(0.0, abs=1e-9)


def test_bearings_and_names():
    assert bearing_deg(1.0, 0.0) == pytest.approx(90.0)
    assert bearing_deg(0.0, -1.0) == pytest.approx(180.0)
    assert bearing_deg(-1.0, 1.0) == pytest.approx(315.0)
    assert compass_point(0.0) == "N"
    assert compass_point(337.5) == "NNW"
    assert compass_point(11.0) == "N" and compass_point(12.0) == "NNE"
    assert angle_between_deg(350.0, 10.0) == pytest.approx(20.0)


def test_magnetic_declination_vermont():
    # About 14 deg W declination: a compass reading of 300 deg is 286 deg true.
    assert magnetic_to_true(300.0, -14.0) == pytest.approx(286.0)
    assert magnetic_to_true(5.0, -14.0) == pytest.approx(351.0)
