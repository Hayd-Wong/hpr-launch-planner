"""Data model for an imported OpenRocket design.

Everything is SI. A field is ``None`` when the file doesn't contain it, and the
parser records an :class:`Issue` for anything a later step needs. The UI can then
flag that field and let the user fill it in by hand instead of crashing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Source(str, Enum):
    """Where a number came from. The UI shows this tag next to every value."""

    ORK = "ork"            # read directly from the design file
    SIM = "sim"            # measured from a saved OpenRocket simulation
    DERIVED = "derived"    # computed by this tool from ork/sim values
    ESTIMATE = "estimate"  # fallback estimate because no usable sim data exists
    MANUAL = "manual"      # typed in by the user


@dataclass
class Issue:
    severity: str  # "info" | "warning" | "error"
    field: str     # what it's about, e.g. "recovery[Main Parachute].diameter"
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.field}: {self.message}"


# ---------------------------------------------------------------------------
# Recovery devices
# ---------------------------------------------------------------------------

#: Cd that OpenRocket uses for a parachute whose Cd is "auto" (Parachute.DEFAULT_CD
#: in OpenRocket 24.12). Fitting the Drago 3 XL sims recovers CdA/m with this value
#: to within 0.05 %.
PARACHUTE_AUTO_CD = 0.8

#: OpenRocket caps its computed streamer Cd at this value (Streamer.MAX_COMPUTED_CD).
STREAMER_MAX_AUTO_CD = 0.4


def streamer_auto_cd(strip_length_m: float, material_density_kg_m2: float) -> float:
    """OpenRocket's empirical streamer drag coefficient (Streamer.getComponentCD):

        Cd = 0.034 * (rho_s + 0.025) / 0.105 * (L + 1) / L,   capped at 0.4

    rho_s is the streamer material's surface density in kg/m^2 and L the strip
    length in m. The matching reference area is the strip area L * W.
    """
    cd = 0.034 * ((material_density_kg_m2 + 0.025) / 0.105) * (strip_length_m + 1.0) / strip_length_m
    return min(cd, STREAMER_MAX_AUTO_CD)


@dataclass
class DeploySettings:
    #: apogee | altitude | ejection | launch | never | lowerstageseparation | currentstageseparation
    event: str
    altitude_m: float | None = None
    delay_s: float = 0.0

    def describe(self) -> str:
        """Plain-language deploy setting, in feet (the UI is imperial)."""
        if self.event == "altitude" and self.altitude_m is not None:
            text = f"at {self.altitude_m / 0.3048:.0f} ft AGL"
        elif self.event == "ejection":
            text = "on motor ejection"
        else:
            text = f"at {self.event}"
        if self.delay_s:
            text += f" + {self.delay_s:g} s"
        return text


@dataclass
class RecoveryDevice:
    component_id: str
    name: str
    kind: str                      # "parachute" | "streamer"
    stage_index: int = 0
    cd: float | None = None        # None when the file says plain "auto"
    cd_auto: bool = False
    diameter_m: float | None = None          # parachutes
    strip_length_m: float | None = None      # streamers
    strip_width_m: float | None = None
    material_density_kg_m2: float | None = None
    deploy: DeploySettings = field(default_factory=lambda: DeploySettings("apogee"))
    #: Per-motor-configuration overrides (OpenRocket 15.03+ "deployment configuration").
    deploy_overrides: dict[str, DeploySettings] = field(default_factory=dict)

    def deploy_for(self, config_id: str | None) -> DeploySettings:
        if config_id and config_id in self.deploy_overrides:
            return self.deploy_overrides[config_id]
        return self.deploy

    def area_m2(self) -> float | None:
        """Drag reference area: canopy disc pi*D^2/4 for a parachute, L*W for a streamer."""
        if self.kind == "parachute":
            return math.pi * self.diameter_m**2 / 4.0 if self.diameter_m else None
        if self.strip_length_m and self.strip_width_m:
            return self.strip_length_m * self.strip_width_m
        return None

    def effective_cd(self) -> float | None:
        if self.cd is not None:
            return self.cd
        if self.kind == "parachute":
            return PARACHUTE_AUTO_CD
        if self.strip_length_m and self.material_density_kg_m2 is not None:
            return streamer_auto_cd(self.strip_length_m, self.material_density_kg_m2)
        return None

    def cd_area_m2(self) -> float | None:
        area, cd = self.area_m2(), self.effective_cd()
        return area * cd if area is not None and cd is not None else None


# ---------------------------------------------------------------------------
# Motors and structure
# ---------------------------------------------------------------------------


@dataclass
class Motor:
    config_id: str
    mount_id: str | None
    mount_name: str
    stage_index: int
    manufacturer: str | None = None
    designation: str | None = None
    diameter_m: float | None = None
    length_m: float | None = None
    delay_s: float | None = None   # None when plugged or missing
    plugged: bool = False          # True means no ejection charge
    motor_type: str | None = None  # single | reload | hybrid
    ignition_event: str | None = None
    ignition_delay_s: float | None = None

    @property
    def delay_label(self) -> str:
        if self.plugged:
            return "P"
        return "?" if self.delay_s is None else f"{self.delay_s:g}"

    @property
    def label(self) -> str:
        return f"{self.designation or '?'}-{self.delay_label}"

    @property
    def full_label(self) -> str:
        return f"{self.manufacturer} {self.label}" if self.manufacturer else self.label


@dataclass
class MotorConfig:
    config_id: str
    name: str | None = None        # OpenRocket name template, e.g. "L1 cert flight: [{motors}]"
    is_default: bool = False
    motors: list[Motor] = field(default_factory=list)

    @property
    def motors_text(self) -> str:
        return ", ".join(m.label for m in self.motors) or "no motor"

    @property
    def label(self) -> str:
        if not self.name:
            return self.motors_text
        manufacturers = ", ".join(sorted({m.manufacturer for m in self.motors if m.manufacturer}))
        return self.name.replace("{motors}", self.motors_text).replace("{manufacturers}", manufacturers)


@dataclass
class Stage:
    index: int
    name: str
    component_id: str | None = None
    separation_event: str | None = None
    separation_delay_s: float | None = None


@dataclass
class MassOverride:
    component_id: str | None
    component_name: str
    component_type: str
    mass_kg: float | None
    cg_m: float | None
    includes_subcomponents: bool


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------


@dataclass
class WindLevel:
    altitude_m: float
    speed_ms: float
    from_deg: float
    stddev_ms: float | None = None


@dataclass
class LaunchConditions:
    config_id: str | None = None
    rail_length_m: float | None = None
    rail_angle_deg: float | None = None        # from vertical
    rail_direction_deg: float | None = None
    launch_into_wind: bool | None = None
    wind_model: str = "average"                # "average" | "multilevel"
    wind_speed_ms: float | None = None
    #: Meteorological convention: the direction the wind blows FROM, degrees from true north.
    wind_from_deg: float | None = None
    wind_direction_raw: float | None = None    # value as stored in the file (radians in 24.12)
    wind_turbulence: float | None = None
    wind_levels: list[WindLevel] = field(default_factory=list)
    wind_levels_ref: str = "msl"
    launch_altitude_m: float | None = None
    latitude_deg: float | None = None
    longitude_deg: float | None = None
    atmosphere_model: str = "isa"
    base_temperature_k: float | None = None
    base_pressure_pa: float | None = None
    time_step_s: float | None = None


@dataclass
class FlightEvent:
    time_s: float
    kind: str                       # launch, liftoff, launchrod, burnout, apogee, ...
    source_id: str | None = None    # component that caused it (24.12 writes component IDs)


@dataclass
class FlightSummary:
    max_altitude_m: float | None = None
    max_velocity_ms: float | None = None
    max_acceleration_ms2: float | None = None
    max_mach: float | None = None
    time_to_apogee_s: float | None = None
    flight_time_s: float | None = None
    ground_hit_velocity_ms: float | None = None
    rail_exit_velocity_ms: float | None = None
    deployment_velocity_ms: float | None = None
    optimum_delay_s: float | None = None


#: Canonical column keys -> OpenRocket display names (several where versions differ).
#: OpenRocket stores time-series columns by their English display name, not a key,
#: so this table is how the parser finds them.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "time": ("Time",),
    "altitude": ("Altitude",),
    "altitude_asl": ("Altitude above sea level",),
    "vz": ("Vertical velocity",),
    "v_total": ("Total velocity",),
    "az": ("Vertical acceleration",),
    "a_total": ("Total acceleration",),
    # Before OpenRocket 15.03 the horizontal axes were wind-relative ("upwind").
    "east": ("Position East of launch", "Position upwind"),
    "north": ("Position North of launch", "Position parallel to wind"),
    "lateral_distance": ("Lateral distance",),
    "lateral_direction": ("Lateral direction",),
    "lateral_velocity": ("Lateral velocity",),
    "latitude": ("Latitude",),
    "longitude": ("Longitude",),
    "aoa": ("Angle of attack",),
    "zenith": ("Vertical orientation (zenith)",),
    "azimuth": ("Lateral orientation (azimuth)",),
    "mass": ("Mass",),
    "motor_mass": ("Motor mass", "Propellant mass"),
    "gravity": ("Gravitational acceleration",),
    "cp": ("CP location",),
    "cg": ("CG location",),
    "stability_cal": ("Stability margin calibers", "Stability margin"),
    "thrust": ("Thrust",),
    "drag_force": ("Drag force",),
    "drag_coefficient": ("Drag coefficient",),
    "wind_speed": ("Wind velocity", "Wind speed"),
    "wind_direction": ("Wind direction",),
    "air_temperature": ("Air temperature",),
    "air_pressure": ("Air pressure",),
    "air_density": ("Air density",),
    "speed_of_sound": ("Speed of sound",),
    "mach": ("Mach number",),
    "ref_length": ("Reference length",),
    "ref_area": ("Reference area",),
}


@dataclass(eq=False)
class DataBranch:
    """One stage's time series from a saved simulation."""

    name: str
    columns: dict[str, np.ndarray]
    raw_names: list[str]
    events: list[FlightEvent]
    unmapped: list[str] = field(default_factory=list)
    attrs: dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        time = self.columns.get("time")
        return 0 if time is None else len(time)

    def has(self, key: str) -> bool:
        return key in self.columns

    def get(self, key: str) -> np.ndarray | None:
        return self.columns.get(key)

    def events_of(self, kind: str) -> list[FlightEvent]:
        return [e for e in self.events if e.kind == kind]

    def first_event_time(self, kind: str) -> float | None:
        evs = self.events_of(kind)
        return evs[0].time_s if evs else None


@dataclass
class Simulation:
    name: str
    status: str | None
    conditions: LaunchConditions
    summary: FlightSummary | None = None
    branches: list[DataBranch] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def config_id(self) -> str | None:
        return self.conditions.config_id

    @property
    def has_flight_data(self) -> bool:
        return self.summary is not None or bool(self.branches)

    @property
    def has_time_series(self) -> bool:
        return bool(self.branches) and len(self.branches[0]) > 1

    @property
    def is_outdated(self) -> bool:
        return (self.status or "").lower() == "outdated"

    @property
    def main_branch(self) -> DataBranch | None:
        return self.branches[0] if self.branches else None


@dataclass
class RocketDesign:
    name: str
    file_format: str
    openrocket_version: str | None = None   # "creator" attribute, e.g. "OpenRocket 24.12"
    file_version: str | None = None         # .ork schema version, e.g. "1.10"
    designer: str | None = None
    stages: list[Stage] = field(default_factory=list)
    reference_diameter_m: float | None = None
    overall_length_m: float | None = None
    motor_configs: list[MotorConfig] = field(default_factory=list)
    recovery_devices: list[RecoveryDevice] = field(default_factory=list)
    mass_overrides: list[MassOverride] = field(default_factory=list)
    simulations: list[Simulation] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    def config(self, config_id: str | None) -> MotorConfig | None:
        return next((c for c in self.motor_configs if c.config_id == config_id), None)

    def default_config(self) -> MotorConfig | None:
        return next((c for c in self.motor_configs if c.is_default), None) or (
            self.motor_configs[0] if self.motor_configs else None
        )

    def device(self, component_id: str | None) -> RecoveryDevice | None:
        return next((d for d in self.recovery_devices if d.component_id == component_id), None)

    def simulation(self, name: str) -> Simulation | None:
        return next((s for s in self.simulations if s.name == name), None)

    def simulations_for(self, config_id: str) -> list[Simulation]:
        return [s for s in self.simulations if s.config_id == config_id]
