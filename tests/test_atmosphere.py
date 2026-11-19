import numpy as np
import pytest

from launchplanner.atmosphere import Atmosphere, ConstantDensity, isa_at_elevation
from launchplanner.ork.flightdata import analyze_simulation  # noqa: F401  (import check)


def test_isa_sea_level():
    atm = Atmosphere()
    assert atm.temperature(0.0) == pytest.approx(288.15)
    assert atm.pressure(0.0) == pytest.approx(101325.0)
    assert atm.density(0.0) == pytest.approx(1.2250, abs=1e-4)


def test_isa_1000_m():
    atm = Atmosphere()
    assert atm.temperature(1000.0) == pytest.approx(281.65)
    assert atm.pressure(1000.0) == pytest.approx(89874.6, rel=1e-4)
    assert atm.density(1000.0) == pytest.approx(1.1116, abs=2e-4)


def test_site_elevation_shifts_the_surface():
    t, p = isa_at_elevation(100.0)
    atm = Atmosphere(site_elevation_m=100.0)
    assert atm.density(0.0) == pytest.approx(p / (287.05287 * t))
    assert atm.density(0.0) == pytest.approx(1.2133, abs=2e-4)
    # 0 m AGL at a 100 m site is the same air as 100 m AGL at a sea-level site
    assert atm.density(0.0) == pytest.approx(Atmosphere().density(100.0))


def test_hot_day_is_thinner():
    hot = Atmosphere(surface_temperature_k=303.15)        # 30 C
    assert hot.density(0.0) == pytest.approx(101325.0 / (287.05287 * 303.15))
    assert hot.density(0.0) < Atmosphere().density(0.0)


def test_vector_and_scalar_inputs():
    atm = Atmosphere()
    assert isinstance(atm.density(10.0), float)
    out = atm.density(np.array([0.0, 500.0, 1000.0]))
    assert out.shape == (3,) and np.all(np.diff(out) < 0)
    assert ConstantDensity(1.1).density(np.array([0.0, 3000.0])).tolist() == [1.1, 1.1]
    assert ConstantDensity(1.1).density(5.0) == 1.1


def test_matches_openrocket_air_density(drago):
    """Our ISA reproduces the density OpenRocket recorded during the Drago 'Simulation 4' flight."""
    branch = drago.simulation("Simulation 4").main_branch
    h, rho = branch.get("altitude"), branch.get("air_density")
    ok = h > 0
    np.testing.assert_allclose(Atmosphere().density(h[ok]), rho[ok], rtol=1e-3)
