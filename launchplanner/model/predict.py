"""One deterministic prediction: rail exit -> apogee (weathercocking) -> descent -> landing.

This module ties the pieces together for a chosen rocket, simulation, wind profile
and atmosphere. Monte Carlo (next step) calls the same pieces with perturbed inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..atmosphere import G0
from ..ork.flightdata import SimAnalysis, estimate_descent_phases
from ..ork.models import RocketDesign
from ..wind import WindProfile
from .descent import DEFAULT_LAYER_M, DescentResult, RecoveryPhase, full_descent, layer_descent
from .rail import RailExit, rail_exit
from .weathercock import ApogeeState, WeathercockModel, apogee_state

SURFACE_WIND_HEIGHT_M = 10.0   # standard anemometer height; NWS surface winds are at 10 m


@dataclass
class Prediction:
    phases: list[RecoveryPhase]
    apogee: ApogeeState
    full: DescentResult
    layer: DescentResult
    rail: RailExit | None
    free_fall_s: float
    notes: list[str] = field(default_factory=list)

    @property
    def landing_east_m(self) -> float:
        return self.full.landing_east_m

    @property
    def landing_north_m(self) -> float:
        return self.full.landing_north_m


def plan_phases(analysis: SimAnalysis, design: RocketDesign | None = None,
                descent_mass_kg: float | None = None) -> tuple[list[RecoveryPhase], list[str]]:
    """Recovery phases for planning: measured from the sim if possible, else estimated."""
    notes: list[str] = []
    phases: list[RecoveryPhase] = []
    for p in analysis.descent_phases:
        beta = p.beta()
        if beta is None:
            notes.append(f"Descent phase {p.index + 1} has no drag value and was skipped.")
            continue
        if not phases:
            deploy_alt = None
        elif p.trigger is not None and p.trigger.event == "altitude" and p.trigger.altitude_m is not None:
            deploy_alt = p.trigger.altitude_m
        else:
            deploy_alt = p.start_altitude_m
            event = p.trigger.event if p.trigger else "an event"
            notes.append(f"'{', '.join(p.opened)}' opens on {event}; using the altitude where it opened in "
                         f"the sim ({deploy_alt:.0f} m).")
        phases.append(RecoveryPhase(" + ".join(p.device_names), beta, deploy_alt, p.source.value))
    if phases or design is None:
        return phases, notes
    estimated, issues = estimate_descent_phases(design, analysis.config_id, descent_mass_kg or
                                                analysis.descent_mass_kg, analysis.apogee_m)
    notes += [i.message for i in issues]
    for i, p in enumerate(estimated):
        alt = None if i == 0 else (p.trigger.altitude_m if p.trigger else None)
        phases.append(RecoveryPhase(" + ".join(p.device_names), p.beta(), alt, "estimate"))
    return phases, notes


def deployment_delay_s(analysis: SimAnalysis) -> float:
    """Seconds between apogee and the first deployment (free fall with no drag in the model)."""
    if not analysis.descent_phases:
        return 0.0
    first = analysis.descent_phases[0]
    if first.start_time_s is not None and analysis.apogee_time_s is not None:
        return max(0.0, first.start_time_s - analysis.apogee_time_s)
    trigger = first.trigger
    if trigger is None:
        return 0.0
    if trigger.event == "ejection" and analysis.ejection_after_apogee_s is not None:
        return max(0.0, analysis.ejection_after_apogee_s + trigger.delay_s)
    return max(0.0, trigger.delay_s)


def predict(design: RocketDesign | None, analysis: SimAnalysis, wind: WindProfile, atmosphere, *,
            weathercock: WeathercockModel | None = None, rail_length_m: float | None = None,
            surface_wind_ms: float | None = None, gust_ms: float | None = None, button_offset_m: float = 0.0,
            layer_m: float = DEFAULT_LAYER_M, gravity: float = G0, dt_max: float = 0.05,
            descent_mass_kg: float | None = None) -> Prediction:
    phases, notes = plan_phases(analysis, design, descent_mass_kg)
    if not phases:
        raise ValueError("No recovery phases: this rocket needs descent rates (a saved sim, or chute "
                         "sizes plus descent mass).")
    model = weathercock
    if model is None and analysis.weathercock is not None:
        model = WeathercockModel.from_calibrations([analysis.weathercock])
    apogee = apogee_state(model, analysis, wind)
    notes += apogee.notes
    free_fall = deployment_delay_s(analysis)

    full = full_descent(apogee.altitude_m, phases, wind, atmosphere, start_east_m=apogee.east_m,
                        start_north_m=apogee.north_m, start_v_east_ms=apogee.v_east_ms,
                        start_v_north_ms=apogee.v_north_ms, free_fall_s=free_fall,
                        free_fall_beta=analysis.predeploy_beta_m2_kg or 0.0, dt_max=dt_max,
                        gravity=gravity, layer_m=layer_m)
    layer = layer_descent(apogee.altitude_m, phases, wind, atmosphere, start_east_m=apogee.east_m,
                          start_north_m=apogee.north_m, layer_m=layer_m, gravity=gravity)
    rail = None
    if rail_length_m:
        if surface_wind_ms is None:
            surface_wind_ms = wind.speed_direction_at(SURFACE_WIND_HEIGHT_M)[0]
        rail = rail_exit(analysis, rail_length_m, wind_ms=surface_wind_ms, gust_ms=gust_ms,
                         button_offset_m=button_offset_m)
    return Prediction(phases, apogee, full, layer, rail, free_fall, notes)
