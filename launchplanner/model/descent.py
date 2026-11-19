"""Descent from apogee to the ground: how far the rocket drifts and where it lands.

Recovery phases
---------------
A phase is the set of devices that are out, with ballistic parameter

    beta = sum(Cd*A) / m      [m^2/kg]

measured from the OpenRocket sim (see ork/flightdata.py), or estimated from chute
size, Cd and mass. Phase 0 opens at apogee (or on motor ejection). A later phase
opens when the rocket descends through its deploy altitude. Devices stay out once
deployed, so after the main opens the drogue's drag still counts, as in OpenRocket.
A deploy altitude above apogee never fires (OpenRocket deploys on the way DOWN
through it).

Setting drag equal to weight gives the steady descent rate at height h:

    m*g = 1/2 * rho(h) * v^2 * sum(Cd*A)   =>   v_t(h) = sqrt(2*g / (rho(h)*beta))

1) Layer model (the model from your spec)
-----------------------------------------
Step down from apogee in layers of thickness dh. In layer i, with mid-height h_i:

    t_i     = dh / v_t(h_i)            time to fall through the layer
    drift_i = W(h_i) * t_i             wind vector at that height x time
    landing = apogee position + sum of drift_i

Layer edges are placed exactly at every deploy altitude, so a phase change never
falls inside a layer and the result doesn't depend on the layer thickness when the
wind and density are uniform.

2) Full model (point mass, drag relative to the moving air)
-----------------------------------------------------------
Newton's second law with gravity and quadratic drag on the AIR-RELATIVE velocity,
the same equations OpenRocket uses once a recovery device is out:

    dv/dt = -g*z_hat - (rho(h)*beta/2) * |v - W(h)| * (v - W(h))
    dx/dt = v

Integrated with 4th-order Runge-Kutta from the apogee state: position, plus the
horizontal velocity the rocket still has there. In steady descent v -> W - v_t*z_hat,
which is exactly the layer model. The full model also captures:

  (a) speed changes take time. Integrating dv/dt = g*(1 - v^2/v_t^2) from a speed
      v0 to the new steady speed v_t changes the descent time by

          dt = (v_t/g) * ln(2 / (1 + v0/v_t))

      After apogee (v0 = 0) that's a lag of (v_t/g)*ln(2). When the main opens
      (v0 > v_t) it's a small saving, e.g. -0.54 s for 75 -> 20 ft/s.
  (b) the carry: a weathercocked rocket is still moving upwind at apogee (relative
      air speed u0) and keeps going until drag bleeds that off. The time constant is
      about v_t/g. Integrating gives an extra upwind travel of 1 to 1.6 times u0*v_t/g,
      the larger factor at small u0 because drag is weak while the rocket is still
      slow. For the Drago's fast drogue (v_t ~ 28 m/s, u0 ~ 7 m/s) that's about 30 m
      (100 ft), the main reason the layer model alone misses OpenRocket's landing
      point by more than 50 ft.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..atmosphere import G0
from ..wind import WindProfile

DEFAULT_LAYER_M = 7.62   # 25 ft


@dataclass
class RecoveryPhase:
    name: str
    beta_m2_kg: float                     # sum(Cd*A)/m with this phase's devices out
    deploy_altitude_m: float | None = None  # None: opens at the start of the descent
    source: str = "sim"                    # "sim" (measured) or "estimate"

    def terminal_velocity_ms(self, density: float, gravity: float = G0) -> float:
        """v_t = sqrt(2*g / (rho*beta))."""
        return math.sqrt(2.0 * gravity / (density * self.beta_m2_kg))


@dataclass
class DescentLayer:
    top_m: float
    bottom_m: float
    phase_index: int        # -1 = free fall before the first device opens
    time_s: float
    drift_east_m: float
    drift_north_m: float

    @property
    def descent_rate_ms(self) -> float:
        return (self.top_m - self.bottom_m) / self.time_s if self.time_s > 0 else float("nan")


@dataclass
class DescentResult:
    method: str                 # "layer" | "full"
    start_east_m: float
    start_north_m: float
    start_altitude_m: float
    landing_east_m: float
    landing_north_m: float
    descent_time_s: float
    ground_speed_ms: float      # vertical speed at touchdown
    layers: list[DescentLayer] = field(default_factory=list)
    track_t_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    track_east_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    track_north_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    track_alt_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    phase_open_altitudes_m: list[float] = field(default_factory=list)

    @property
    def drift_east_m(self) -> float:
        return self.landing_east_m - self.start_east_m

    @property
    def drift_north_m(self) -> float:
        return self.landing_north_m - self.start_north_m


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def active_phases(phases: list[RecoveryPhase], start_altitude_m: float) -> list[tuple[RecoveryPhase, float]]:
    """Phases that actually open on this descent, with the altitude they open at.

    Phase 0 opens at the start. A later phase opens only if its deploy altitude is
    below the start and below the previous phase's opening altitude.
    """
    if not phases:
        raise ValueError("At least one recovery phase is needed.")
    out = [(phases[0], start_altitude_m)]
    for p in phases[1:]:
        alt = p.deploy_altitude_m
        if alt is not None and 0.0 < alt < out[-1][1]:
            out.append((p, alt))
    return out


def layer_edges(start_altitude_m: float, deploy_altitudes: list[float], layer_m: float) -> np.ndarray:
    """Descending layer boundaries from the start altitude to 0, with an edge at every deploy altitude."""
    regular = np.arange(start_altitude_m, 0.0, -layer_m)
    extra = [a for a in deploy_altitudes if 0.0 < a < start_altitude_m]
    edges = np.unique(np.concatenate([regular, extra, [0.0, start_altitude_m]]))
    return edges[::-1]


def _phase_at(top: float, open_alts: list[float]) -> int:
    """Index of the phase in force for a layer whose top is `top` (open_alts descending)."""
    idx = 0
    for i, a in enumerate(open_alts):
        if a >= top - 1e-9:
            idx = i
    return idx


# ---------------------------------------------------------------------------
# 1) Layer model
# ---------------------------------------------------------------------------


def layer_descent(start_altitude_m: float, phases: list[RecoveryPhase], wind: WindProfile, atmosphere, *,
                  start_east_m: float = 0.0, start_north_m: float = 0.0, layer_m: float = DEFAULT_LAYER_M,
                  gravity: float = G0) -> DescentResult:
    """Layer integration: t_i = dh / v_t(h_i), drift_i = W(h_i)*t_i."""
    active = active_phases(phases, start_altitude_m)
    open_alts = [a for _, a in active]
    edges = layer_edges(start_altitude_m, open_alts[1:], layer_m)
    east, north, t = start_east_m, start_north_m, 0.0
    track = [(0.0, east, north, start_altitude_m)]
    layers, v = [], 0.0
    for top, bottom in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (top + bottom)
        idx = _phase_at(top, open_alts)
        beta = active[idx][0].beta_m2_kg
        v = math.sqrt(2.0 * gravity / (atmosphere.density(mid) * beta))   # v_t(h_i)
        dt = (top - bottom) / v                                            # t_i
        w_e, w_n = wind.at(mid)
        de, dn = w_e * dt, w_n * dt                                        # drift_i = W(h_i)*t_i
        east, north, t = east + de, north + dn, t + dt
        layers.append(DescentLayer(top, bottom, idx, dt, de, dn))
        track.append((t, east, north, bottom))
    arr = np.array(track)
    return DescentResult("layer", start_east_m, start_north_m, start_altitude_m, east, north, t, v, layers,
                         arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], open_alts)


# ---------------------------------------------------------------------------
# 2) Full model (vectorised, so several descents can run at once)
# ---------------------------------------------------------------------------


def integrate_descent(alt0, east0, north0, v_east0, v_north0, v_up0, betas, open_alts, wind: WindProfile,
                      atmosphere, *, wind_scale=None, wind_rotation_deg=None, free_fall_s: float = 0.0,
                      free_fall_beta: float = 0.0, dt_max: float = 0.05, gravity: float = G0,
                      record: bool = False, max_time_s: float = 7200.0):
    """RK4 integration of N descents at once.

    alt0..v_up0 : arrays (N,), the starting state of each run
    betas       : array (P, N), beta of phase p for run n
    open_alts   : array (P,), opening altitude of each phase (phase 0 opens at the start)
    wind_scale, wind_rotation_deg : optional per-run adjustments of the wind profile
    free_fall_s : seconds before phase 0 opens (a deployment delay after apogee)
    free_fall_beta : the bare rocket's beta during that delay (0 = no drag)

    Returns a dict of landing arrays and, if `record` (N=1), the trajectory.
    """
    e = np.array(east0, dtype=float)
    n = np.array(north0, dtype=float)
    h = np.array(alt0, dtype=float)
    ve, vn, vz = (np.array(x, dtype=float) for x in (v_east0, v_north0, v_up0))
    count = len(h)
    betas = np.asarray(betas, dtype=float).reshape(len(open_alts), count)
    scale = np.ones(count) if wind_scale is None else np.asarray(wind_scale, dtype=float)
    rot = np.zeros(count) if wind_rotation_deg is None else np.radians(np.asarray(wind_rotation_deg, dtype=float))
    cos_r, sin_r = np.cos(rot), np.sin(rot)
    n_phases = len(open_alts)

    t = np.zeros(count)
    phase = np.full(count, -1 if free_fall_s > 0 else 0)
    done = np.zeros(count, dtype=bool)
    land = {k: np.full(count, np.nan) for k in ("east", "north", "time", "v_up")}
    opened_at: list[float] = [float(h[0])] if free_fall_s <= 0 else []
    track = [(0.0, e[0], n[0], h[0])] if record else []

    def deriv(idx, hh, vve, vvn, vvz, beta):
        hh = np.maximum(hh, 0.0)
        w_e, w_n = wind.at(hh)
        # Optional per-run adjustment: rotate by d (compass sense) and scale.
        c, s, k = cos_r[idx], sin_r[idx], scale[idx]
        w_e, w_n = k * (w_e * c + w_n * s), k * (-w_e * s + w_n * c)
        u_e, u_n = vve - w_e, vvn - w_n                     # velocity relative to the air
        vrel = np.sqrt(u_e**2 + u_n**2 + vvz**2)
        drag = 0.5 * atmosphere.density(hh) * beta * vrel   # (rho*beta/2)*|v_rel|
        return -drag * u_e, -drag * u_n, -gravity - drag * vvz, 2.0 * drag

    steps = 0
    while not done.all():
        idx = np.nonzero(~done)[0]
        ph = phase[idx]
        beta = np.where(ph >= 0, betas[np.clip(ph, 0, n_phases - 1), idx], free_fall_beta)
        s0 = (e[idx], n[idx], h[idx], ve[idx], vn[idx], vz[idx])

        # Step size: small enough to resolve the drag time constant 1/(rho*beta*|v_rel|).
        _, _, _, rate = deriv(idx, s0[2], s0[3], s0[4], s0[5], beta)
        dt = np.minimum(dt_max, 0.5 / np.maximum(rate, 1e-9))
        if free_fall_s > 0:
            left = free_fall_s - t[idx]
            dt = np.where((ph < 0) & (left > 1e-9), np.minimum(dt, left), dt)

        def f(state):
            _, _, hh, vve, vvn, vvz = state
            ae, an, az, _ = deriv(idx, hh, vve, vvn, vvz, beta)
            return (vve, vvn, vvz, ae, an, az)

        k1 = f(s0)
        k2 = f(tuple(x + 0.5 * dt * d for x, d in zip(s0, k1)))
        k3 = f(tuple(x + 0.5 * dt * d for x, d in zip(s0, k2)))
        k4 = f(tuple(x + dt * d for x, d in zip(s0, k3)))
        s1 = tuple(x + dt / 6.0 * (a + 2 * b + 2 * c + d) for x, a, b, c, d in zip(s0, k1, k2, k3, k4))

        # Touchdown: interpolate within the step to h = 0.
        hit = s1[2] <= 0.0
        if hit.any():
            frac = s0[2][hit] / (s0[2][hit] - s1[2][hit])
            j = idx[hit]
            land["east"][j] = s0[0][hit] + frac * (s1[0][hit] - s0[0][hit])
            land["north"][j] = s0[1][hit] + frac * (s1[1][hit] - s0[1][hit])
            land["time"][j] = t[j] + frac * dt[hit]
            land["v_up"][j] = s0[5][hit] + frac * (s1[5][hit] - s0[5][hit])
            done[j] = True
            if record:
                track.append((land["time"][0], land["east"][0], land["north"][0], 0.0))

        e[idx], n[idx], h[idx], ve[idx], vn[idx], vz[idx] = s1
        t[idx] += dt

        # Phase changes: the first device after the free-fall delay, later ones by altitude.
        live = idx[~hit]
        if free_fall_s > 0:
            go = live[(phase[live] < 0) & (t[live] >= free_fall_s - 1e-9)]
            phase[go] = 0
            if record and len(go):
                opened_at.append(float(h[0]))
        for _ in range(n_phases):
            nxt = np.clip(phase[live] + 1, 0, n_phases - 1)
            move = (phase[live] >= 0) & (phase[live] + 1 < n_phases) & (h[live] < np.asarray(open_alts)[nxt])
            if not move.any():
                break
            if record and move[0]:
                opened_at.append(float(h[live][0]))
            phase[live[move]] += 1

        if record and not hit.any():
            track.append((t[0], e[0], n[0], h[0]))
        steps += 1
        if (t[~done] > max_time_s).any():
            raise RuntimeError("Descent integration did not reach the ground.")

    result = dict(land)
    result["steps"] = steps
    if record:
        arr = np.array(track)
        result["track"] = arr
        result["opened_at"] = opened_at
    return result


def full_descent(start_altitude_m: float, phases: list[RecoveryPhase], wind: WindProfile, atmosphere, *,
                 start_east_m: float = 0.0, start_north_m: float = 0.0, start_v_east_ms: float = 0.0,
                 start_v_north_ms: float = 0.0, start_v_up_ms: float = 0.0, free_fall_s: float = 0.0,
                 free_fall_beta: float = 0.0, dt_max: float = 0.05, gravity: float = G0,
                 layer_m: float = DEFAULT_LAYER_M) -> DescentResult:
    """One descent with the full model, plus a per-layer breakdown of time and drift."""
    active = active_phases(phases, start_altitude_m)
    open_alts = np.array([np.inf] + [a for _, a in active[1:]])
    betas = np.array([[p.beta_m2_kg] for p, _ in active])
    res = integrate_descent([start_altitude_m], [start_east_m], [start_north_m], [start_v_east_ms],
                            [start_v_north_ms], [start_v_up_ms], betas, open_alts, wind, atmosphere,
                            free_fall_s=free_fall_s, free_fall_beta=free_fall_beta, dt_max=dt_max,
                            gravity=gravity, record=True)
    track = res["track"]
    t, e, n, h = track[:, 0], track[:, 1], track[:, 2], track[:, 3]
    opened = res["opened_at"]

    # Per-layer breakdown: interpolate the time and position where the track crosses each edge.
    h_mono = np.minimum.accumulate(h)          # altitude only decreases after apogee
    edges = layer_edges(start_altitude_m, [a for a in opened[1:]], layer_m)
    order = np.argsort(-h_mono, kind="stable")
    neg_h = -h_mono[order]
    t_at = np.interp(-edges, neg_h, t[order])
    e_at = np.interp(-edges, neg_h, e[order])
    n_at = np.interp(-edges, neg_h, n[order])
    first_open = opened[0] if opened else start_altitude_m
    layers = []
    for i, (top, bottom) in enumerate(zip(edges[:-1], edges[1:])):
        idx = -1 if top > first_open + 1e-6 else _phase_at(top, opened)
        layers.append(DescentLayer(top, bottom, idx, t_at[i + 1] - t_at[i], e_at[i + 1] - e_at[i],
                                   n_at[i + 1] - n_at[i]))
    return DescentResult("full", start_east_m, start_north_m, start_altitude_m, float(res["east"][0]),
                         float(res["north"][0]), float(res["time"][0]), float(abs(res["v_up"][0])), layers,
                         t, e, n, h, opened)
