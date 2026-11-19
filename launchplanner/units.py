"""Unit conversions.

Rule for the whole code base: everything inside the model is SI (m, s, kg, m/s,
Pa, K). Imperial units (ft, mph, ft/s, lb, degF) appear only at the edges: the
Streamlit UI and the report. Variable names carry their unit as a suffix
(``apogee_m``, ``wind_ms``, ``delay_s``) so a mix-up is visible in the code.

Every function works on plain floats and on numpy arrays.
"""

from __future__ import annotations

M_PER_FT = 0.3048            # exact (international foot)
FT_PER_M = 1.0 / M_PER_FT
MS_PER_MPH = 0.44704         # exact: 1 mi = 1609.344 m, 1 h = 3600 s
MPH_PER_MS = 1.0 / MS_PER_MPH
MS_PER_KMH = 1.0 / 3.6
MS_PER_KNOT = 1852.0 / 3600.0  # exact: 1 nmi = 1852 m
M_PER_IN = 0.0254            # exact
M_PER_MILE = 1609.344        # exact
KG_PER_LB = 0.45359237       # exact


def ft_to_m(x):
    return x * M_PER_FT


def m_to_ft(x):
    return x * FT_PER_M


def mph_to_ms(x):
    return x * MS_PER_MPH


def ms_to_mph(x):
    return x * MPH_PER_MS


def fps_to_ms(x):
    return x * M_PER_FT


def ms_to_fps(x):
    return x * FT_PER_M


def kmh_to_ms(x):
    return x * MS_PER_KMH


def knots_to_ms(x):
    return x * MS_PER_KNOT


def in_to_m(x):
    return x * M_PER_IN


def m_to_in(x):
    return x / M_PER_IN


def miles_to_m(x):
    return x * M_PER_MILE


def m_to_miles(x):
    return x / M_PER_MILE


def lb_to_kg(x):
    return x * KG_PER_LB


def kg_to_lb(x):
    return x / KG_PER_LB


def c_to_k(x):
    return x + 273.15


def k_to_c(x):
    return x - 273.15


def f_to_c(x):
    return (x - 32.0) * 5.0 / 9.0


def c_to_f(x):
    return x * 9.0 / 5.0 + 32.0


def m_per_ms_to_ft_per_mph(k):
    """Convert a sensitivity in metres per (m/s) of wind into feet per mph of wind.

    Used for the weathercocking gain: 1 m/(m/s) = 3.2808 ft / 2.2369 mph = 1.4667 ft/mph.
    """
    return k * FT_PER_M / MPH_PER_MS
