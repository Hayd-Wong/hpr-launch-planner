"""Air density vs. height: the International Standard Atmosphere (ISA) troposphere,
anchored at the launch site's elevation and, optionally, the forecast surface
temperature and pressure.

Troposphere equations (valid to 11 km, far above any waiver we care about):

    T(h) = T_s - L*h                       temperature [K]
    p(h) = p_s * (T(h)/T_s)^(g0/(R*L))     pressure [Pa]: hydrostatic balance + ideal gas
    rho(h) = p(h) / (R*T(h))               density [kg/m^3]: ideal-gas law

    h   height above the site (AGL) [m]
    L   lapse rate = 0.0065 K/m
    R   specific gas constant of dry air = 287.05287 J/(kg*K)
    g0  standard gravity = 9.80665 m/s^2, so g0/(R*L) = 5.2559

T_s and p_s are the surface values. When they aren't given we use ISA at the
site elevation z (MSL):  T_s = 288.15 - L*z,  p_s = 101325 * (T_s/288.15)^5.2559.

Density matters for descent: a parachute's terminal speed v = sqrt(2*m*g/(rho*Cd*A))
is about 5 % faster at 1 km up than at the ground.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G0 = 9.80665          # standard gravity [m/s^2]
R_AIR = 287.05287     # specific gas constant of dry air [J/(kg*K)]
LAPSE = 0.0065        # ISA tropospheric lapse rate [K/m]
T0_ISA = 288.15       # ISA sea-level temperature [K]
P0_ISA = 101325.0     # ISA sea-level pressure [Pa]
EXPONENT = G0 / (R_AIR * LAPSE)  # = 5.2559


def _out(value: np.ndarray, like) -> float | np.ndarray:
    return float(value) if np.ndim(like) == 0 else value


def isa_at_elevation(z_msl_m: float) -> tuple[float, float]:
    """(T, p) of the standard atmosphere at a given elevation above mean sea level."""
    t = T0_ISA - LAPSE * z_msl_m
    p = P0_ISA * (t / T0_ISA) ** EXPONENT
    return t, p


@dataclass(frozen=True)
class Atmosphere:
    """ISA troposphere anchored at the site. Heights passed in are AGL."""

    site_elevation_m: float = 0.0
    surface_temperature_k: float | None = None
    surface_pressure_pa: float | None = None

    @property
    def t_surface(self) -> float:
        if self.surface_temperature_k is not None:
            return self.surface_temperature_k
        return isa_at_elevation(self.site_elevation_m)[0]

    @property
    def p_surface(self) -> float:
        if self.surface_pressure_pa is not None:
            return self.surface_pressure_pa
        return isa_at_elevation(self.site_elevation_m)[1]

    def temperature(self, h_agl):
        h = np.asarray(h_agl, dtype=float)
        return _out(self.t_surface - LAPSE * h, h_agl)

    def pressure(self, h_agl):
        h = np.asarray(h_agl, dtype=float)
        t = self.t_surface - LAPSE * h
        return _out(self.p_surface * (t / self.t_surface) ** EXPONENT, h_agl)

    def density(self, h_agl):
        h = np.asarray(h_agl, dtype=float)
        t = self.t_surface - LAPSE * h
        p = self.p_surface * (t / self.t_surface) ** EXPONENT
        return _out(p / (R_AIR * t), h_agl)


@dataclass(frozen=True)
class ConstantDensity:
    """The same density at every height. Used to check the model against hand calculations."""

    rho: float = 1.225

    def density(self, h_agl):
        h = np.asarray(h_agl, dtype=float)
        return _out(np.full(h.shape, self.rho), h_agl)
