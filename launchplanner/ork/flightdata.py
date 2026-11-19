"""Values measured from a saved OpenRocket simulation (all tagged Source.SIM).

From the time series this module extracts: rail-exit speed (and speed vs. distance
travelled, so it can be re-estimated for a different rail), stability over time,
motor-ejection timing, the weathercocking calibration, the landing point, and the
descent phases with each phase's measured drag.

Descent drag, the key quantity for drift
----------------------------------------
After the first recovery device deploys, OpenRocket treats the rocket as a point
mass under gravity plus the deployed devices' drag, which acts on the velocity
RELATIVE TO THE AIR:

    dv/dt = -g z_hat - (rho*beta/2) * |v_rel| * v_rel,   v_rel = v - W,   beta = sum(Cd*A)/m

beta [m^2/kg] is the ballistic parameter of whatever is deployed (drogue alone, or
drogue + main after the main opens). The vertical component gives, at every saved
sample (v_z < 0 while descending):

    a_z = -g + (rho*beta/2) * |v_rel| * |v_z|   =>   beta = 2*(a_z + g) / (rho * |v_rel| * |v_z|)

So each phase's beta is measured straight from the sim's vertical velocity and
acceleration (median over the phase). Samples still accelerating toward terminal
speed count too. The steady descent rate at any height follows from a_z = 0:

    v_t(h) = sqrt(2*g / (rho(h)*beta))

On the Drago 3 XL sims this recovers sum(Cd*A)/m from the chute sizes (Cd 0.8) to
0.05 %, so it is OpenRocket's own drag model, measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..atmosphere import G0, Atmosphere
from ..geo import wind_from_vector, wind_vector
from ..wind import WindProfile
from .models import DeploySettings, Issue, RecoveryDevice, RocketDesign, Simulation, Source

#: Deployments closer together than this count as one event.
DEPLOY_GROUP_WINDOW_S = 0.01
#: Below this wind speed, direction and weathercocking can't be measured.
MIN_WIND_MS = 0.1


@dataclass
class DescentPhase:
    index: int
    device_ids: list[str]               # everything deployed during this phase (cumulative)
    device_names: list[str]
    opened: list[str]                   # devices that opened at the start of this phase
    trigger: DeploySettings | None      # deploy setting that opened it (for the sim's motor config)
    beta_m2_kg: float | None = None     # sum(Cd*A)/m measured from the sim
    beta_design_m2_kg: float | None = None  # sum(Cd*A)/m from chute sizes, Cd and the sim's mass
    start_time_s: float | None = None
    end_time_s: float | None = None
    start_altitude_m: float | None = None
    end_altitude_m: float | None = None
    reference_altitude_m: float | None = None   # median altitude of the samples used
    reference_density: float | None = None
    samples: int = 0
    source: Source = Source.SIM

    def beta(self) -> float | None:
        """Best available ballistic parameter: measured if possible, else from the design."""
        return self.beta_m2_kg if self.beta_m2_kg is not None else self.beta_design_m2_kg

    def descent_rate_ms(self, density: float) -> float | None:
        """Steady descent rate v_t = sqrt(2*g / (rho*beta)) at air density `density`."""
        b = self.beta()
        return math.sqrt(2.0 * G0 / (density * b)) if b else None


@dataclass
class WindCheck:
    stored_from_deg: float | None
    used_from_deg: float | None
    agrees: bool | None   # None = couldn't tell (no wind, or no descent data)
    note: str


@dataclass
class WeathercockCalibration:
    """How far upwind apogee lands, and how fast the rocket is still moving, per unit of wind."""

    wind_speed_ms: float
    wind_from_deg: float
    upwind_offset_m: float          # apogee displacement toward the wind (+ = upwind)
    crosswind_offset_m: float       # + = to the right when facing into the wind
    upwind_velocity_ms: float       # horizontal ground velocity at apogee, upwind component
    crosswind_velocity_ms: float

    @property
    def offset_per_ms(self) -> float:
        """k = upwind apogee offset / wind speed  [m per (m/s)]."""
        return self.upwind_offset_m / self.wind_speed_ms

    @property
    def crosswind_per_ms(self) -> float:
        return self.crosswind_offset_m / self.wind_speed_ms

    @property
    def velocity_per_ms(self) -> float:
        return self.upwind_velocity_ms / self.wind_speed_ms

    @property
    def crossvelocity_per_ms(self) -> float:
        return self.crosswind_velocity_ms / self.wind_speed_ms


@dataclass
class SimAnalysis:
    sim_name: str
    config_id: str | None
    has_time_series: bool = False
    apogee_m: float | None = None
    apogee_time_s: float | None = None
    max_velocity_ms: float | None = None
    max_acceleration_ms2: float | None = None
    max_mach: float | None = None
    rail_length_m: float | None = None
    rail_exit_velocity_ms: float | None = None
    rail_exit_time_s: float | None = None
    burnout_time_s: float | None = None
    optimum_delay_s: float | None = None
    motor_delay_s: float | None = None
    motor_plugged: bool = False
    motor_ejection_primary: bool = False    # True if a chute deploys "on motor ejection"
    ejection_time_s: float | None = None
    ejection_after_apogee_s: float | None = None  # + = after apogee
    ejection_velocity_ms: float | None = None
    ground_hit_velocity_ms: float | None = None
    stability_rail_exit_cal: float | None = None
    stability_min_cal: float | None = None
    stability_max_cal: float | None = None
    stability_rail_exit_pct: float | None = None
    stability_min_pct: float | None = None
    apogee_east_m: float = 0.0
    apogee_north_m: float = 0.0
    landing_east_m: float | None = None
    landing_north_m: float | None = None
    descent_mass_kg: float | None = None
    launch_altitude_m: float = 0.0
    #: Drag of the bare rocket between apogee and the first deployment (e.g. waiting for a
    #: motor-ejection delay), measured the same way as the chutes. None if deployment is at apogee.
    predeploy_beta_m2_kg: float | None = None
    descent_phases: list[DescentPhase] = field(default_factory=list)
    wind_check: WindCheck | None = None
    wind_profile: WindProfile | None = None
    weathercock: WeathercockCalibration | None = None
    # Arrays kept for the planning model:
    ascent_time_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    ascent_altitude_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    path_length_m: np.ndarray = field(default_factory=lambda: np.empty(0))
    path_velocity_ms: np.ndarray = field(default_factory=lambda: np.empty(0))
    stability_time_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    stability_cal: np.ndarray = field(default_factory=lambda: np.empty(0))
    issues: list[Issue] = field(default_factory=list)


# ---------------------------------------------------------------------------


def simulation_wind_profile(sim: Simulation, from_deg_override: float | None = None) -> WindProfile | None:
    """The wind the simulation itself used, as a WindProfile (mean wind, no turbulence)."""
    c = sim.conditions
    if c.wind_model == "multilevel" and c.wind_levels:
        base = (c.launch_altitude_m or 0.0) if c.wind_levels_ref == "msl" else 0.0
        heights = [lv.altitude_m - base for lv in c.wind_levels]
        dirs = [lv.from_deg for lv in c.wind_levels]
        if from_deg_override is not None and c.wind_from_deg is not None:
            shift = from_deg_override - c.wind_from_deg
            dirs = [d + shift for d in dirs]
        return WindProfile.from_speed_direction(heights, [lv.speed_ms for lv in c.wind_levels], dirs,
                                                source=f"OpenRocket sim '{sim.name}' (multi-level)")
    if c.wind_speed_ms is None:
        return None
    direction = from_deg_override if from_deg_override is not None else c.wind_from_deg
    if direction is None:
        return None
    return WindProfile.constant(c.wind_speed_ms, direction, source=f"OpenRocket sim '{sim.name}'")


def analyze_simulation(design: RocketDesign, sim: Simulation) -> SimAnalysis:
    where = f"simulation[{sim.name}]"
    s = sim.summary
    a = SimAnalysis(sim_name=sim.name, config_id=sim.config_id)
    a.rail_length_m = sim.conditions.rail_length_m
    a.launch_altitude_m = sim.conditions.launch_altitude_m or 0.0
    if s is not None:
        a.apogee_m, a.apogee_time_s = s.max_altitude_m, s.time_to_apogee_s
        a.max_velocity_ms, a.max_acceleration_ms2, a.max_mach = s.max_velocity_ms, s.max_acceleration_ms2, s.max_mach
        a.rail_exit_velocity_ms = s.rail_exit_velocity_ms
        a.ground_hit_velocity_ms = s.ground_hit_velocity_ms
        a.optimum_delay_s = s.optimum_delay_s
    if sim.is_outdated:
        a.issues.append(Issue("warning", where, "Out of date in OpenRocket. Re-run and save before trusting it."))
    _motor_info(design, sim, a)

    b = sim.main_branch
    if b is None or len(b) < 3 or not all(b.has(k) for k in ("time", "altitude", "vz")):
        a.issues.append(Issue("warning", where, "No usable time series; only summary values are available. "
                                                 "Descent rates will be estimated from chute size."))
        a.wind_profile = simulation_wind_profile(sim)
        return a
    a.has_time_series = True

    # Drop repeated time stamps so gradients are well defined.
    t_raw = b.get("time")
    keep = np.concatenate([[True], np.diff(t_raw) > 0])
    col = {k: v[keep] for k, v in b.columns.items()}
    t, h, vz = col["time"], col["altitude"], col["vz"]
    n = len(t)
    east = col.get("east", np.zeros(n))
    north = col.get("north", np.zeros(n))
    east, north = np.nan_to_num(east), np.nan_to_num(north)
    v_e, v_n = np.gradient(east, t), np.gradient(north, t)

    def at(tq: float, y: np.ndarray) -> float:
        ok = np.isfinite(y)
        return float(np.interp(tq, t[ok], y[ok])) if ok.any() else float("nan")

    # --- key times -----------------------------------------------------------
    t_apogee = b.first_event_time("apogee")
    if t_apogee is None:
        t_apogee = float(t[int(np.nanargmax(h))])
    t_ground = b.first_event_time("groundhit") or float(t[-1])
    a.apogee_time_s = t_apogee
    a.apogee_m = at(t_apogee, h)
    a.rail_exit_time_s = b.first_event_time("launchrod")
    a.burnout_time_s = b.first_event_time("burnout")
    a.apogee_east_m, a.apogee_north_m = at(t_apogee, east), at(t_apogee, north)
    a.landing_east_m, a.landing_north_m = at(t_ground, east), at(t_ground, north)

    # --- ascent arrays: distance travelled and speed (rail exit), time/altitude (wind weighting)
    v_tot = col.get("v_total", np.abs(vz))
    path = np.concatenate([[0.0], np.cumsum(0.5 * (v_tot[1:] + v_tot[:-1]) * np.diff(t))])
    up = t <= t_apogee
    a.ascent_time_s, a.ascent_altitude_m = t[up], np.maximum(h[up], 0.0)
    a.path_length_m, a.path_velocity_ms = path[up], v_tot[up]
    if a.rail_length_m:
        a.rail_exit_velocity_ms = float(np.interp(a.rail_length_m, path[up], v_tot[up]))

    _stability(design, col, t, t_apogee, a)
    _ejection(col, t, v_tot, a)

    # --- descent: phases, measured drag, wind-direction check ----------------
    rho = col.get("air_density")
    if rho is None:
        rho = Atmosphere(site_elevation_m=a.launch_altitude_m).density(np.maximum(h, 0.0))
    g = col.get("gravity", np.full(n, G0))
    az = col.get("az")
    if az is None:  # no recorded acceleration: differentiate the vertical velocity
        az = np.gradient(vz, t)
    wind_e, wind_n, stored = _sim_wind_series(sim, col, n)

    groups = _deployment_groups(b.events_of("recoverydevicedeployment"), t_ground)
    windows = [(t0, t1) for t0, t1, _ in groups]
    a.wind_check, used_sign = _check_wind_direction(stored, windows, t, vz, az, rho, g, v_e, v_n,
                                                    wind_e, wind_n)
    if a.wind_check.agrees is False:
        a.issues.append(Issue("warning", where, a.wind_check.note))
    used_from = a.wind_check.used_from_deg
    a.wind_profile = simulation_wind_profile(sim, from_deg_override=used_from)
    wind_e, wind_n = used_sign * wind_e, used_sign * wind_n

    mass = col.get("mass")
    a.descent_phases = _descent_phases(design, sim, groups, t, h, vz, az, rho, g, v_e, v_n,
                                       wind_e, wind_n, mass, a, where)
    if groups and groups[0][0] > t_apogee + 0.1:
        gap = (t > t_apogee + 1e-6) & (t < groups[0][0] - 1e-6)
        beta_body, _ = _beta_samples(gap, vz, az, rho, g, v_e, v_n, wind_e, wind_n)
        if len(beta_body) >= 3:
            a.predeploy_beta_m2_kg = float(np.median(beta_body))
    if groups and mass is not None:
        a.descent_mass_kg = at(groups[0][0], mass)
    if a.ground_hit_velocity_ms is None:
        a.ground_hit_velocity_ms = float(abs(at(t_ground, v_tot)))

    # --- weathercocking calibration (needs wind) ------------------------------
    a.weathercock = _calibrate(a, t, v_e, v_n, t_apogee, sim, where)
    return a


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def _motor_info(design: RocketDesign, sim: Simulation, a: SimAnalysis) -> None:
    cfg = design.config(sim.config_id)
    if cfg is None or not cfg.motors:
        return
    motor = next((m for m in cfg.motors if m.stage_index == 0), cfg.motors[0])
    a.motor_delay_s, a.motor_plugged = motor.delay_s, motor.plugged
    for dev in design.recovery_devices:
        if dev.deploy_for(sim.config_id).event == "ejection":
            a.motor_ejection_primary = True


def _stability(design: RocketDesign, col: dict, t: np.ndarray, t_apogee: float, a: SimAnalysis) -> None:
    st = col.get("stability_cal")
    if st is None:
        return
    window_end = a.burnout_time_s if a.burnout_time_s is not None else t_apogee
    up = (t <= t_apogee) & np.isfinite(st)
    a.stability_time_s, a.stability_cal = t[up], st[up]
    if a.rail_exit_time_s is None:
        return
    powered = (t >= a.rail_exit_time_s) & (t <= window_end) & np.isfinite(st)
    if not powered.any():
        return
    a.stability_rail_exit_cal = float(np.interp(a.rail_exit_time_s, t[up], st[up]))
    a.stability_min_cal = float(st[powered].min())
    a.stability_max_cal = float(st[powered].max())
    cp, cg, length = col.get("cp"), col.get("cg"), design.overall_length_m
    if cp is not None and cg is not None and length:
        # Stability as a percentage of overall length: (x_CP - x_CG) / L * 100
        pct = (cp - cg) / length * 100.0
        ok = up & np.isfinite(pct)
        if ok.any():
            a.stability_rail_exit_pct = float(np.interp(a.rail_exit_time_s, t[ok], pct[ok]))
            a.stability_min_pct = float(np.nanmin(pct[powered]))


def _ejection(col: dict, t: np.ndarray, v_tot: np.ndarray, a: SimAnalysis) -> None:
    """Motor ejection time = burnout + delay. Compared with apogee for the delay check."""
    if a.motor_plugged or a.motor_delay_s is None or a.burnout_time_s is None:
        return
    a.ejection_time_s = a.burnout_time_s + a.motor_delay_s
    if a.apogee_time_s is not None:
        a.ejection_after_apogee_s = a.ejection_time_s - a.apogee_time_s
    if t[0] <= a.ejection_time_s <= t[-1]:
        a.ejection_velocity_ms = float(np.interp(a.ejection_time_s, t, v_tot))


def _sim_wind_series(sim: Simulation, col: dict, n: int) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Air velocity at each sample, as the sim stored it (FROM convention), plus the stored direction."""
    c = sim.conditions
    stored = c.wind_from_deg
    speed = col.get("wind_speed")
    direction_rad = col.get("wind_direction")
    if speed is None:
        speed = np.full(n, c.wind_speed_ms or 0.0)
    if direction_rad is not None and np.isfinite(direction_rad).any():
        from_deg = np.degrees(np.nan_to_num(direction_rad))
    else:
        # Old files store no direction; their position axes are wind-relative, with
        # "Position upwind" (mapped to east) pointing into the wind, i.e. wind FROM 90 deg.
        from_deg = np.full(n, stored if stored is not None else 90.0)
    we, wn = wind_vector(np.nan_to_num(speed), from_deg)
    return np.asarray(we), np.asarray(wn), stored


def _deployment_groups(events, t_ground: float) -> list[tuple[float, float, list]]:
    """[(t_start, t_end, [events])] with simultaneous deployments merged."""
    groups: list[list] = []
    for ev in events:
        if ev.time_s >= t_ground:
            continue
        if groups and ev.time_s - groups[-1][0].time_s <= DEPLOY_GROUP_WINDOW_S:
            groups[-1].append(ev)
        else:
            groups.append([ev])
    out = []
    for i, grp in enumerate(groups):
        t0 = grp[0].time_s
        t1 = groups[i + 1][0].time_s if i + 1 < len(groups) else t_ground
        out.append((t0, t1, grp))
    return out


def _beta_samples(mask, vz, az, rho, g, v_e, v_n, wind_e, wind_n):
    """Per-sample beta = 2*(a_z + g) / (rho*|v_rel|*|v_z|), plus which samples were usable."""
    w = -vz[mask]
    u_e, u_n = v_e[mask] - wind_e[mask], v_n[mask] - wind_n[mask]
    vrel = np.sqrt(w**2 + u_e**2 + u_n**2)
    a_up = az[mask] + g[mask]
    r = rho[mask]
    ok = (w > 1.0) & (a_up > 0) & np.isfinite(vrel) & np.isfinite(a_up) & (r > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = 2.0 * a_up / (r * vrel * w)
    return beta[ok], ok


def _check_wind_direction(stored, windows, t, vz, az, rho, g, v_e, v_n, wind_e, wind_n):
    """Confirm which way the sim's wind blew.

    The drag law is fitted twice, once with the wind as stored (FROM convention) and
    once reversed. With the right direction the fitted beta is the same at every
    sample, because a chute's Cd*A/m doesn't change. With the wrong one it scatters.
    Returns the check and the sign (+1 or -1) to apply to the stored wind vector.
    """
    if not windows or float(np.nanmax(np.hypot(wind_e, wind_n))) < MIN_WIND_MS:
        return WindCheck(stored, stored, None, "Not checked: no wind or no descent data."), 1.0
    spreads = {}
    for sign in (1.0, -1.0):
        rel = []
        for t0, t1 in windows:
            mask = (t > t0 + 1e-6) & (t < t1 - 1e-6)
            beta, _ = _beta_samples(mask, vz, az, rho, g, v_e, v_n, sign * wind_e, sign * wind_n)
            if len(beta) >= 5:
                q1, q3 = np.percentile(beta, [25, 75])
                rel.append((q3 - q1) / np.median(beta))
        spreads[sign] = float(np.mean(rel)) if rel else float("nan")
    s_fwd, s_rev = spreads[1.0], spreads[-1.0]
    if not (np.isfinite(s_fwd) and np.isfinite(s_rev)):
        return WindCheck(stored, stored, None, "Not checked: too few descent samples."), 1.0
    base = stored if stored is not None else 90.0
    if s_fwd <= s_rev:
        note = ("Wind direction confirmed from the descent drag fit." if stored is not None else
                "No wind direction stored; the drag fit says the wind blew FROM 90 deg in the file's axes.")
        return WindCheck(stored, base, True, note), 1.0
    if s_rev < s_fwd / 3.0:
        flipped = (base + 180.0) % 360.0
        note = (f"The descent only fits OpenRocket's drag law with the wind reversed; using FROM "
                f"{flipped:.0f} deg instead of the stored {base:.0f} deg.")
        return WindCheck(stored, flipped, False, note), -1.0
    return WindCheck(stored, base, None, "Wind direction check inconclusive; using the stored value."), 1.0


def _resolve_devices(design: RocketDesign, sim: Simulation, groups) -> list[list[RecoveryDevice]]:
    """Map each deployment group to devices: by component ID (24.12 files), else by expected order."""
    def order_key(d: RecoveryDevice):
        ds = d.deploy_for(sim.config_id)
        return (1, -(ds.altitude_m or 0.0)) if ds.event == "altitude" else (0, 0.0)

    expected = sorted((d for d in design.recovery_devices if d.stage_index == 0
                       and d.deploy_for(sim.config_id).event != "never"), key=order_key)
    used: set[str] = set()
    out = []
    for _, _, events in groups:
        devs = []
        for ev in events:
            dev = design.device(ev.source_id)
            if dev is None:
                dev = next((d for d in expected if d.component_id not in used), None)
            if dev is not None and dev.component_id not in used:
                used.add(dev.component_id)
                devs.append(dev)
        out.append(devs)
    return out


def _descent_phases(design, sim, groups, t, h, vz, az, rho, g, v_e, v_n, wind_e, wind_n, mass,
                    a: SimAnalysis, where: str) -> list[DescentPhase]:
    phases: list[DescentPhase] = []
    deployed: list[RecoveryDevice] = []
    for i, ((t0, t1, _), new) in enumerate(zip(groups, _resolve_devices(design, sim, groups))):
        deployed = deployed + new
        mask = (t > t0 + 1e-6) & (t < t1 - 1e-6)
        beta, ok = _beta_samples(mask, vz, az, rho, g, v_e, v_n, wind_e, wind_n)
        m0 = float(np.interp(t0, t, mass)) if mass is not None else None
        cda = [d.cd_area_m2() for d in deployed]
        phase = DescentPhase(
            index=i,
            device_ids=[d.component_id for d in deployed],
            device_names=[d.name for d in deployed],
            opened=[d.name for d in new],
            trigger=new[0].deploy_for(sim.config_id) if new else None,
            beta_m2_kg=float(np.median(beta)) if len(beta) >= 3 else None,
            beta_design_m2_kg=(sum(cda) / m0) if m0 and all(x is not None for x in cda) else None,
            start_time_s=t0,
            end_time_s=t1,
            start_altitude_m=float(np.interp(t0, t, h)),
            end_altitude_m=float(np.interp(t1, t, h)),
            samples=int(len(beta)),
        )
        if ok.any():
            phase.reference_altitude_m = float(np.median(h[mask][ok]))
            phase.reference_density = float(np.median(rho[mask][ok]))
        if phase.beta_m2_kg is None:
            a.issues.append(Issue("info", where, f"Too few samples to measure drag in descent phase {i + 1}; "
                                                 "using the chute size and Cd instead."))
        phases.append(phase)

    # Devices that should have opened on this flight but never did.
    out_ids = {d.component_id for d in deployed}
    for dev in design.recovery_devices:
        ds = dev.deploy_for(sim.config_id)
        if dev.stage_index != 0 or ds.event == "never" or dev.component_id in out_ids:
            continue
        msg = f"'{dev.name}' never deployed in this simulation."
        if ds.event == "altitude" and ds.altitude_m and a.apogee_m is not None and ds.altitude_m >= a.apogee_m:
            msg += (f" Apogee ({a.apogee_m:.0f} m) is below its deploy altitude ({ds.altitude_m:.0f} m), and "
                    "OpenRocket only deploys on the way down through that altitude. Check what your "
                    "altimeter does when apogee is below the main altitude.")
        a.issues.append(Issue("warning", where, msg))
    return phases


def _calibrate(a: SimAnalysis, t, v_e, v_n, t_apogee: float, sim: Simulation, where: str):
    """Weathercocking calibration: apogee offset and apogee velocity, measured along the wind axis.

    With the sim's mean wind blowing FROM theta, the upwind unit vector is
    u = (sin(theta), cos(theta)), and c = (cos(theta), -sin(theta)) points to the
    right when facing into the wind. Then

        upwind offset    d = P_apogee . u      k = d / V_wind   [m per m/s]
        crosswind offset   = P_apogee . c

    and the same projections give the horizontal velocity at apogee, which carries
    the rocket further upwind for a few seconds after deployment.
    """
    profile = a.wind_profile
    if profile is None:
        a.issues.append(Issue("warning", where, "No wind information in the simulation; can't calibrate "
                                                 "weathercocking."))
        return None
    w_e, w_n = profile.mean_along(a.ascent_altitude_m, a.ascent_time_s)
    speed, from_deg = wind_from_vector(w_e, w_n)
    if speed < MIN_WIND_MS:
        a.issues.append(Issue("warning", where, "This simulation has no wind, so weathercocking can't be "
                                                 "calibrated from it. Save a sim with wind (e.g. 10 mph)."))
        return None
    th = math.radians(from_deg)
    up = (math.sin(th), math.cos(th))
    right = (math.cos(th), -math.sin(th))
    ve, vn = float(np.interp(t_apogee, t, v_e)), float(np.interp(t_apogee, t, v_n))
    pe, pn = a.apogee_east_m, a.apogee_north_m
    return WeathercockCalibration(
        wind_speed_ms=float(speed),
        wind_from_deg=float(from_deg),
        upwind_offset_m=pe * up[0] + pn * up[1],
        crosswind_offset_m=pe * right[0] + pn * right[1],
        upwind_velocity_ms=ve * up[0] + vn * up[1],
        crosswind_velocity_ms=ve * right[0] + vn * right[1],
    )


# ---------------------------------------------------------------------------
# Fallback when there's no usable simulation
# ---------------------------------------------------------------------------


def estimate_descent_phases(design: RocketDesign, config_id: str | None, descent_mass_kg: float | None,
                            apogee_m: float | None = None) -> tuple[list[DescentPhase], list[Issue]]:
    """Descent phases from chute size, Cd and mass alone (Source.ESTIMATE).

    beta = sum(Cd*A)/m for the devices out in each phase. Devices deploying at apogee
    or on motor ejection open first, then altitude-triggered ones from highest to lowest.
    """
    issues: list[Issue] = []
    if not descent_mass_kg or descent_mass_kg <= 0:
        issues.append(Issue("error", "rocket.descent_mass",
                            "Descent mass is needed to estimate descent rates; enter it by hand."))
        return [], issues
    devices = [d for d in design.recovery_devices
               if d.stage_index == 0 and d.deploy_for(config_id).event != "never"]
    first = [d for d in devices if d.deploy_for(config_id).event != "altitude"]
    later = sorted((d for d in devices if d.deploy_for(config_id).event == "altitude"),
                   key=lambda d: -(d.deploy_for(config_id).altitude_m or 0.0))
    if apogee_m is not None:
        skipped = [d for d in later if (d.deploy_for(config_id).altitude_m or 0.0) >= apogee_m]
        for d in skipped:
            issues.append(Issue("warning", f"recovery[{d.name}]", "Deploy altitude is above apogee, so "
                                "OpenRocket would never open it."))
        later = [d for d in later if d not in skipped]
    groups = ([first] if first else []) + [[d] for d in later]
    if not groups:
        issues.append(Issue("error", "rocket.recovery", "No recovery device deploys on this flight."))
        return [], issues
    phases, deployed = [], []
    for i, new in enumerate(groups):
        deployed = deployed + new
        cda = [d.cd_area_m2() for d in deployed]
        if any(x is None for x in cda):
            missing = [d.name for d, x in zip(deployed, cda) if x is None]
            issues.append(Issue("error", "rocket.recovery",
                                f"Can't estimate drag for {', '.join(missing)}: size or Cd missing."))
            return [], issues
        phases.append(DescentPhase(
            index=i,
            device_ids=[d.component_id for d in deployed],
            device_names=[d.name for d in deployed],
            opened=[d.name for d in new],
            trigger=new[0].deploy_for(config_id),
            beta_design_m2_kg=sum(cda) / descent_mass_kg,
            source=Source.ESTIMATE,
        ))
    issues.append(Issue("info", "descent", "Descent rates are ESTIMATES from chute size, Cd and mass. "
                                           "Re-run and save the sim in OpenRocket for measured rates."))
    return phases, issues
