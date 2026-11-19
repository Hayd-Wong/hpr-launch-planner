"""Rockets without an .ork file, and .ork files without saved simulations.

You type in what OpenRocket (or your own testing) would have told you: apogee,
rail-exit speed, stability, motor delay, chute sizes and descent mass. That becomes
the same RocketDesign + SimAnalysis pair a simulated rocket produces, so the planner,
checks and report work the same way. Everything typed in is tagged as manual or
estimated, never as simulated.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

from .ork.flightdata import SimAnalysis, WeathercockCalibration, estimate_descent_phases
from .ork.models import DeploySettings, Issue, Motor, MotorConfig, RecoveryDevice, RocketDesign
from .units import m_per_ms_to_ft_per_mph

MANUAL_CONFIG_ID = "manual"


@dataclass
class ManualDevice:
    name: str
    kind: str = "parachute"                   # parachute | streamer
    diameter_m: float | None = None
    strip_length_m: float | None = None
    strip_width_m: float | None = None
    cd: float | None = None                   # None = OpenRocket's auto value (0.8 for chutes)
    deploy_event: str = "apogee"              # apogee | altitude | ejection
    deploy_altitude_m: float | None = None


@dataclass
class ManualFlight:
    """Flight values typed in by hand (from OpenRocket's summary, RockSim, or experience)."""

    apogee_m: float
    descent_mass_kg: float
    time_to_apogee_s: float | None = None
    burnout_time_s: float | None = None
    rail_length_m: float | None = None        # the rail the exit speed below was for
    rail_exit_velocity_ms: float | None = None
    stability_cal: float | None = None
    motor_delay_s: float | None = None        # None = plugged
    #: Weathercocking gain: apogee offset upwind per unit of wind. 0 = apogee over the pad.
    weathercock_m_per_ms: float = 0.0


@dataclass
class ManualRocket:
    name: str
    flight: ManualFlight
    devices: list[ManualDevice] = field(default_factory=list)
    diameter_m: float | None = None
    length_m: float | None = None
    motor_label: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ManualRocket":
        return cls(name=d["name"], flight=ManualFlight(**d["flight"]),
                   devices=[ManualDevice(**x) for x in d.get("devices", [])],
                   diameter_m=d.get("diameter_m"), length_m=d.get("length_m"),
                   motor_label=d.get("motor_label", ""))


def _device(i: int, d: ManualDevice) -> RecoveryDevice:
    return RecoveryDevice(component_id=f"manual-{i + 1}", name=d.name, kind=d.kind, cd=d.cd,
                          cd_auto=d.cd is None, diameter_m=d.diameter_m, strip_length_m=d.strip_length_m,
                          strip_width_m=d.strip_width_m, material_density_kg_m2=0.067 if d.kind == "streamer" else None,
                          deploy=DeploySettings(d.deploy_event, d.deploy_altitude_m, 0.0))


def manual_design(rocket: ManualRocket) -> RocketDesign:
    manufacturer, _, designation = rocket.motor_label.partition(" ")
    motor = Motor(config_id=MANUAL_CONFIG_ID, mount_id=None, mount_name="motor mount", stage_index=0,
                  manufacturer=manufacturer or None, designation=designation or rocket.motor_label or None,
                  delay_s=rocket.flight.motor_delay_s, plugged=rocket.flight.motor_delay_s is None)
    return RocketDesign(
        name=rocket.name, file_format="manual",
        reference_diameter_m=rocket.diameter_m, overall_length_m=rocket.length_m,
        motor_configs=[MotorConfig(MANUAL_CONFIG_ID, rocket.motor_label or "Manual entry", True, [motor])],
        recovery_devices=[_device(i, d) for i, d in enumerate(rocket.devices)],
        issues=[Issue("info", "rocket", "Entered by hand (no .ork file).")],
    )


def manual_analysis(design: RocketDesign, flight: ManualFlight, config_id: str = MANUAL_CONFIG_ID,
                    label: str = "Manual flight values") -> SimAnalysis:
    a = SimAnalysis(sim_name=label, config_id=config_id)
    a.apogee_m, a.apogee_time_s = flight.apogee_m, flight.time_to_apogee_s
    a.rail_length_m, a.rail_exit_velocity_ms = flight.rail_length_m, flight.rail_exit_velocity_ms
    a.stability_rail_exit_cal = a.stability_min_cal = flight.stability_cal
    a.descent_mass_kg = flight.descent_mass_kg
    a.burnout_time_s = flight.burnout_time_s
    a.motor_delay_s, a.motor_plugged = flight.motor_delay_s, flight.motor_delay_s is None
    a.motor_ejection_primary = any(d.deploy_for(config_id).event == "ejection" for d in design.recovery_devices)
    if flight.time_to_apogee_s is not None and flight.burnout_time_s is not None:
        a.optimum_delay_s = flight.time_to_apogee_s - flight.burnout_time_s
        if flight.motor_delay_s is not None:
            a.ejection_time_s = flight.burnout_time_s + flight.motor_delay_s
            a.ejection_after_apogee_s = a.ejection_time_s - flight.time_to_apogee_s
    phases, issues = estimate_descent_phases(design, config_id, flight.descent_mass_kg, flight.apogee_m)
    a.descent_phases, a.issues = phases, list(issues)
    if flight.weathercock_m_per_ms:
        # A calibration "measured" at 1 m/s reproduces the typed-in gain exactly.
        a.weathercock = WeathercockCalibration(1.0, 0.0, flight.weathercock_m_per_ms, 0.0, 0.0, 0.0)
        a.issues.append(Issue("info", "weathercock", f"Weathercocking gain entered by hand: "
                              f"{m_per_ms_to_ft_per_mph(flight.weathercock_m_per_ms):.1f} ft/mph."))
    else:
        a.issues.append(Issue("warning", "weathercock", "No weathercocking gain: apogee is assumed to be "
                              "straight above the pad."))
    return a


# ---------------------------------------------------------------------------
# Hand fill-ins for fields an .ork file was missing
# ---------------------------------------------------------------------------

#: Supported keys: "diameter_m", "length_m", "descent_mass_kg", and per recovery device
#: "recovery.<component_id>.<diameter_m|cd|strip_length_m|strip_width_m>".
def apply_fills(design: RocketDesign, fills: dict) -> RocketDesign:
    if not fills:
        return design
    d = copy.deepcopy(design)
    if fills.get("diameter_m"):
        d.reference_diameter_m = float(fills["diameter_m"])
    if fills.get("length_m"):
        d.overall_length_m = float(fills["length_m"])
    for key, value in fills.items():
        if not key.startswith("recovery.") or value in (None, ""):
            continue
        _, cid, attr = key.split(".", 2)
        dev = d.device(cid)
        if dev is not None and attr in ("diameter_m", "cd", "strip_length_m", "strip_width_m"):
            setattr(dev, attr, float(value))
            if attr == "cd":
                dev.cd_auto = False
    filled = sorted(k for k, v in fills.items() if v not in (None, "") and not isinstance(v, dict))
    if filled:
        d.issues.append(Issue("info", "manual", "Filled in by hand: " + ", ".join(filled)))
        d.issues = [i for i in d.issues if not _resolved(i, d)]
    return d


def _resolved(issue: Issue, d: RocketDesign) -> bool:
    if issue.field == "rocket.diameter" and d.reference_diameter_m:
        return True
    if issue.field == "rocket.length" and d.overall_length_m:
        return True
    if issue.field.startswith("recovery[") and issue.field.endswith("].diameter"):
        name = issue.field[len("recovery["):-len("].diameter")]
        dev = next((x for x in d.recovery_devices if x.name == name), None)
        return bool(dev and dev.diameter_m)
    return False
