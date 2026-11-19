"""Parse OpenRocket design XML into a :class:`RocketDesign`.

Design rules:
  * Never crash on a missing or unexpected element. Unknown elements are ignored,
    and anything a later step needs is recorded as an :class:`Issue` so the UI can
    flag it and the user can fill it in by hand.
  * Keep values in SI exactly as OpenRocket stores them, with one exception: the
    wind direction, which OpenRocket stores in radians (while launch-rod angles
    are in degrees). It is converted to compass degrees here.

Format notes, checked against OpenRocket 24.12 files:
  * Numbers can be written ``auto`` or ``auto 0.0381`` (the value OpenRocket
    computed). The number is used when present.
  * A motor delay of ``none`` means plugged: no ejection charge.
  * Per-motor-configuration overrides live in ``<deploymentconfiguration
    configid=...>`` (recovery) and ``<ignitionconfiguration configid=...>`` (motors).
  * 24.12 stores both an average wind (``<wind model="average">``) and a
    multi-level wind (``<wind model="multilevel">``). ``<windmodeltype>`` says which
    one the simulation used.
  * Time-series columns are named by English display name. See ``COLUMN_ALIASES``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .loader import OrkFormatError, load_ork_bytes
from .models import (
    COLUMN_ALIASES,
    DataBranch,
    DeploySettings,
    FlightEvent,
    FlightSummary,
    Issue,
    LaunchConditions,
    MassOverride,
    Motor,
    MotorConfig,
    RecoveryDevice,
    RocketDesign,
    Simulation,
    Stage,
    WindLevel,
)

EXTERNAL_BODY_TAGS = {"nosecone", "bodytube", "transition"}
RECOVERY_TAGS = {"parachute", "streamer"}
POD_TAGS = {"podset", "parallelstage", "boosterset"}  # radially attached; don't add length
PLUGGED_DELAY_WORDS = {"none", "plugged", "inf", "infinity"}

_ALIAS_TO_KEY = {alias: key for key, aliases in COLUMN_ALIASES.items() for alias in aliases}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def parse_ork_file(path: str | Path) -> RocketDesign:
    path = Path(path)
    return parse_ork_bytes(path.read_bytes(), filename=path.name)


def parse_ork_bytes(data: bytes, filename: str | None = None) -> RocketDesign:
    loaded = load_ork_bytes(data)
    design = parse_ork_xml(loaded.xml, file_format=loaded.file_format)
    if not design.name:
        design.name = Path(filename).stem if filename else "Unnamed rocket"
    return design


def parse_ork_xml(xml: bytes, file_format: str = "xml") -> RocketDesign:
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise OrkFormatError(f"The design XML is damaged and can't be read: {exc}") from exc
    if _local(root.tag) != "openrocket":
        raise OrkFormatError("The XML isn't an OpenRocket design (no <openrocket> root element).")
    rocket_el = root.find("rocket")
    if rocket_el is None:
        raise OrkFormatError("The design file has no <rocket> element.")

    issues: list[Issue] = []
    name = _text(rocket_el, "name")
    if not name:
        issues.append(Issue("warning", "rocket.name", "No rocket name in the file; using the file name."))

    walker = _ComponentWalker(issues)
    walker.run(rocket_el)

    configs = _merge_motor_configs(_motor_config_decls(rocket_el), walker.motors)
    simulations = [_parse_simulation(el, issues) for el in _children(root.find("simulations"), "simulation")]

    design = RocketDesign(
        name=name or "",
        file_format=file_format,
        openrocket_version=root.get("creator"),
        file_version=root.get("version"),
        designer=_text(rocket_el, "designer"),
        stages=walker.stages,
        reference_diameter_m=(2.0 * max(walker.radii)) if walker.radii else None,
        overall_length_m=walker.length_m if walker.length_ok and walker.length_m > 0 else None,
        motor_configs=configs,
        recovery_devices=walker.devices,
        mass_overrides=walker.overrides,
        simulations=simulations,
        issues=issues,
    )
    _design_level_issues(design, walker)
    return design


# ---------------------------------------------------------------------------
# Small XML helpers
# ---------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _children(el: ET.Element | None, tag: str) -> list[ET.Element]:
    return [] if el is None else el.findall(tag)


def _subcomponents(el: ET.Element) -> list[ET.Element]:
    sub = el.find("subcomponents")
    return [] if sub is None else list(sub)


def _text(el: ET.Element | None, tag: str) -> str | None:
    if el is None:
        return None
    child = el.find(tag)
    if child is None or child.text is None:
        return None
    text = child.text.strip()
    return text or None


def parse_number(text: str | None) -> tuple[float | None, bool]:
    """Parse an OpenRocket number. Returns (value, is_auto).

    Handles '0.5', 'auto', 'auto 0.0381', 'NaN', 'none' and ''. Anything
    non-numeric gives None.
    """
    if text is None:
        return None, False
    s = text.strip()
    auto = False
    if s.lower().startswith("auto"):
        auto, s = True, s[4:].strip()
    if not s:
        return None, auto
    try:
        value = float(s)
    except ValueError:
        return None, auto
    if math.isnan(value) or math.isinf(value):
        return None, auto
    return value, auto


def _num(el: ET.Element | None, tag: str) -> float | None:
    return parse_number(_text(el, tag))[0]


def _num_auto(el: ET.Element | None, tag: str) -> tuple[float | None, bool]:
    return parse_number(_text(el, tag))


def _attr_num(el: ET.Element | None, name: str) -> float | None:
    return None if el is None else parse_number(el.get(name))[0]


def _bool(text: str | None) -> bool | None:
    return None if text is None else text.strip().lower() == "true"


def _norm_event(text: str | None) -> str | None:
    if not text:
        return None
    return text.strip().lower().replace(" ", "").replace("_", "").replace("-", "")


def _wind_dir_to_deg(raw: float) -> float:
    """OpenRocket stores wind direction in radians (verified on 24.12 files).

    A value above 2*pi can only be degrees, so it's taken as degrees. The result is a
    meteorological FROM direction in compass degrees. flightdata.py double-checks this
    against which way the simulated rocket actually drifted.
    """
    deg = raw if raw > 2.0 * math.pi + 1e-6 else math.degrees(raw)
    return deg % 360.0


# ---------------------------------------------------------------------------
# Component tree
# ---------------------------------------------------------------------------


class _ComponentWalker:
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        self.stages: list[Stage] = []
        self.motors: list[Motor] = []
        self.devices: list[RecoveryDevice] = []
        self.overrides: list[MassOverride] = []
        self.radii: list[float] = []
        self.length_m = 0.0
        self.length_ok = True
        self.nonstacked: list[str] = []

    def run(self, rocket_el: ET.Element) -> None:
        stage_index = 0
        for child in _subcomponents(rocket_el):
            if _local(child.tag) == "stage":
                self._stage(child, stage_index)
                stage_index += 1
            else:  # very old files could hang components straight off the rocket
                self._component(child, stage_index, top_level=True, in_pod=False)

    def _stage(self, el: ET.Element, index: int) -> None:
        self.stages.append(
            Stage(
                index=index,
                name=_text(el, "name") or f"Stage {index + 1}",
                component_id=_text(el, "id"),
                separation_event=_norm_event(_text(el, "separationevent")),
                separation_delay_s=_num(el, "separationdelay"),
            )
        )
        self._mass_override(el, "stage")
        for child in _subcomponents(el):
            self._component(child, index, top_level=True, in_pod=False)

    def _component(self, el: ET.Element, stage: int, top_level: bool, in_pod: bool) -> None:
        tag = _local(el.tag)
        name = _text(el, "name") or tag
        self._mass_override(el, tag)

        if tag in EXTERNAL_BODY_TAGS and not in_pod:
            self._collect_radii(el, tag)
            if top_level:
                length = _num(el, "length")
                if length is None:
                    self.length_ok = False
                    self.issues.append(Issue("warning", f"component[{name}].length", "Missing length."))
                else:
                    self.length_m += length
                offset = el.find("axialoffset")
                method = (offset.get("method") if offset is not None else None) or ""
                if method and method.lower() != "after":
                    self.nonstacked.append(name)

        if tag in RECOVERY_TAGS:
            self._recovery(el, tag, stage)
        for mount in el.findall("motormount"):
            self._motor_mount(el, mount, stage)

        for child in _subcomponents(el):
            self._component(child, stage, top_level=False, in_pod=in_pod or tag in POD_TAGS)

    def _collect_radii(self, el: ET.Element, tag: str) -> None:
        names = {"nosecone": ("aftradius",), "bodytube": ("radius", "outerradius"),
                 "transition": ("foreradius", "aftradius")}[tag]
        for n in names:
            value = _num(el, n)
            if value is not None and value > 0:
                self.radii.append(value)

    def _mass_override(self, el: ET.Element, tag: str) -> None:
        mass, cg = _num(el, "overridemass"), _num(el, "overridecg")
        if mass is None and cg is None:
            return
        sub = _text(el, "overridesubcomponentsmass") or _text(el, "overridesubcomponents")
        self.overrides.append(
            MassOverride(
                component_id=_text(el, "id"),
                component_name=_text(el, "name") or tag,
                component_type=tag,
                mass_kg=mass,
                cg_m=cg,
                includes_subcomponents=bool(_bool(sub)),
            )
        )

    def _recovery(self, el: ET.Element, tag: str, stage: int) -> None:
        name = _text(el, "name") or tag
        cd, cd_auto = _num_auto(el, "cd")
        material = el.find("material")
        deploy = _deploy_settings(el)
        if deploy is None:
            self.issues.append(Issue("warning", f"recovery[{name}].deployevent",
                                     "No deployment event in the file; assuming apogee."))
            deploy = DeploySettings("apogee")
        overrides = {}
        for dc in el.findall("deploymentconfiguration"):
            cfg = dc.get("configid")
            if cfg:
                overrides[cfg] = _deploy_settings(dc, default=deploy) or deploy
        device = RecoveryDevice(
            component_id=_text(el, "id") or f"{tag}-{len(self.devices) + 1}",
            name=name,
            kind=tag,
            stage_index=stage,
            cd=cd,
            cd_auto=cd_auto or cd is None,
            material_density_kg_m2=_attr_num(material, "density"),
            deploy=deploy,
            deploy_overrides=overrides,
        )
        if tag == "parachute":
            device.diameter_m = _num(el, "diameter")
            if not device.diameter_m:
                self.issues.append(Issue("warning", f"recovery[{name}].diameter",
                                         "Parachute diameter missing; enter it by hand."))
        else:
            device.strip_length_m = _num(el, "striplength")
            device.strip_width_m = _num(el, "stripwidth")
            if not (device.strip_length_m and device.strip_width_m):
                self.issues.append(Issue("warning", f"recovery[{name}].size",
                                         "Streamer length/width missing; enter them by hand."))
        if device.cd is None:
            auto = device.effective_cd()
            msg = (f"Cd is 'auto'; OpenRocket uses {auto:.3g}." if auto is not None
                   else "Cd is 'auto' and can't be computed (material density missing).")
            self.issues.append(Issue("info", f"recovery[{name}].cd", msg))
        self.devices.append(device)

    def _motor_mount(self, comp_el: ET.Element, mount: ET.Element, stage: int) -> None:
        mount_name = _text(comp_el, "name") or _local(comp_el.tag)
        mount_id = _text(comp_el, "id")
        default_ignition = (_text(mount, "ignitionevent"), _num(mount, "ignitiondelay"))
        ignition = {
            ic.get("configid"): (_text(ic, "ignitionevent"), _num(ic, "ignitiondelay"))
            for ic in mount.findall("ignitionconfiguration")
            if ic.get("configid")
        }
        for m in mount.findall("motor"):
            cfg = m.get("configid")
            if not cfg:
                self.issues.append(Issue("warning", f"motor[{mount_name}]",
                                         "Motor without a configuration ID was skipped."))
                continue
            delay_text = (_text(m, "delay") or "").lower()
            plugged = delay_text in PLUGGED_DELAY_WORDS
            event, delay = ignition.get(cfg, default_ignition)
            self.motors.append(
                Motor(
                    config_id=cfg,
                    mount_id=mount_id,
                    mount_name=mount_name,
                    stage_index=stage,
                    manufacturer=_text(m, "manufacturer"),
                    designation=_text(m, "designation"),
                    diameter_m=_num(m, "diameter"),
                    length_m=_num(m, "length"),
                    delay_s=None if plugged else _num(m, "delay"),
                    plugged=plugged,
                    motor_type=_text(m, "type"),
                    ignition_event=event,
                    ignition_delay_s=delay,
                )
            )


def _deploy_settings(el: ET.Element, default: DeploySettings | None = None) -> DeploySettings | None:
    event = _norm_event(_text(el, "deployevent"))
    altitude = _num(el, "deployaltitude")
    delay = _num(el, "deploydelay")
    if default is None and event is None:
        return None
    base = default or DeploySettings("apogee")
    return DeploySettings(
        event=event or base.event,
        altitude_m=altitude if altitude is not None else base.altitude_m,
        delay_s=delay if delay is not None else base.delay_s,
    )


def _motor_config_decls(rocket_el: ET.Element) -> dict[str, MotorConfig]:
    decls: dict[str, MotorConfig] = {}
    for mc in rocket_el.findall("motorconfiguration"):
        cfg = mc.get("configid")
        if cfg:
            decls[cfg] = MotorConfig(
                config_id=cfg,
                name=_text(mc, "name") or mc.get("name") or None,
                is_default=(mc.get("default") or "").lower() == "true",
            )
    return decls


def _merge_motor_configs(decls: dict[str, MotorConfig], motors: list[Motor]) -> list[MotorConfig]:
    for motor in motors:
        decls.setdefault(motor.config_id, MotorConfig(config_id=motor.config_id)).motors.append(motor)
    return list(decls.values())


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------


def _parse_simulation(el: ET.Element, issues: list[Issue]) -> Simulation:
    name = _text(el, "name") or "(unnamed simulation)"
    sim = Simulation(name=name, status=el.get("status"), conditions=_parse_conditions(el.find("conditions")))
    flight = el.find("flightdata")
    if flight is not None:
        sim.summary = FlightSummary(
            max_altitude_m=_attr_num(flight, "maxaltitude"),
            max_velocity_ms=_attr_num(flight, "maxvelocity"),
            max_acceleration_ms2=_attr_num(flight, "maxacceleration"),
            max_mach=_attr_num(flight, "maxmach"),
            time_to_apogee_s=_attr_num(flight, "timetoapogee"),
            flight_time_s=_attr_num(flight, "flighttime"),
            ground_hit_velocity_ms=_attr_num(flight, "groundhitvelocity"),
            rail_exit_velocity_ms=_attr_num(flight, "launchrodvelocity"),
            deployment_velocity_ms=_attr_num(flight, "deploymentvelocity"),
            optimum_delay_s=_attr_num(flight, "optimumdelay"),
        )
        sim.warnings = [w.get("type") or (w.text or "").strip() for w in flight.findall("warning")]
        sim.branches = [_parse_branch(b) for b in flight.findall("databranch")]

    where = f"simulation[{name}]"
    if sim.is_outdated:
        issues.append(Issue("warning", where, "OpenRocket marked this simulation out of date (the design "
                                               "changed after it ran). Re-run it in OpenRocket and save."))
    if flight is None:
        issues.append(Issue("warning", where, "No saved flight data. Run the simulation in OpenRocket and "
                                               "save the file with simulation data included."))
    elif not sim.has_time_series:
        issues.append(Issue("warning", where, "Only summary values were saved (no time series), so descent "
                                               "rates will be estimated. Save with all simulation data."))
    else:
        missing = [k for k in ("time", "altitude", "vz") if not sim.main_branch.has(k)]
        if missing:
            issues.append(Issue("warning", where, f"Time series is missing columns: {', '.join(missing)}."))
    if sim.conditions.wind_from_deg is None and sim.conditions.wind_speed_ms:
        issues.append(Issue("info", where, "No wind direction stored (older OpenRocket); it will be "
                                            "inferred from which way the simulated rocket drifted."))
    return sim


def _parse_conditions(el: ET.Element | None) -> LaunchConditions:
    c = LaunchConditions()
    if el is None:
        return c
    c.config_id = _text(el, "configid") or el.get("configid")
    c.rail_length_m = _num(el, "launchrodlength")
    c.rail_angle_deg = _num(el, "launchrodangle")
    c.rail_direction_deg = _num(el, "launchroddirection")
    c.launch_into_wind = _bool(_text(el, "launchintowind"))
    c.wind_turbulence = _num(el, "windturbulence")
    c.launch_altitude_m = _num(el, "launchaltitude")
    c.latitude_deg = _num(el, "launchlatitude")
    c.longitude_deg = _num(el, "launchlongitude")
    c.time_step_s = _num(el, "timestep")

    speed, direction = _num(el, "windaverage"), _num(el, "winddirection")
    for wind in el.findall("wind"):
        model = (wind.get("model") or "").lower().replace("-", "")
        if model == "average":
            s, d = _num(wind, "speed"), _num(wind, "direction")
            speed = s if s is not None else speed
            direction = d if d is not None else direction
        elif model == "multilevel":
            c.wind_levels_ref = (wind.get("altituderef") or "msl").lower()
            for lv in wind.findall("windlevel"):
                alt, spd = _attr_num(lv, "altitude"), _attr_num(lv, "speed")
                if alt is None or spd is None:
                    continue
                d = _attr_num(lv, "direction")
                c.wind_levels.append(WindLevel(alt, spd, _wind_dir_to_deg(d) if d is not None else 0.0,
                                               _attr_num(lv, "standarddeviation")))
    c.wind_levels.sort(key=lambda lv: lv.altitude_m)
    model_type = (_text(el, "windmodeltype") or "average").lower().replace("-", "").replace(" ", "")
    c.wind_model = "multilevel" if model_type.startswith("multi") and c.wind_levels else "average"
    c.wind_speed_ms = speed
    c.wind_direction_raw = direction
    c.wind_from_deg = _wind_dir_to_deg(direction) if direction is not None else None

    atmosphere = el.find("atmosphere")
    if atmosphere is not None:
        c.atmosphere_model = (atmosphere.get("model") or "isa").lower()
        c.base_temperature_k = _num(atmosphere, "basetemperature")
        c.base_pressure_pa = _num(atmosphere, "basepressure")
    return c


def _parse_branch(el: ET.Element) -> DataBranch:
    raw_names = [n.strip() for n in (el.get("types") or "").split(",")]
    ncol = len(raw_names) if el.get("types") else 0
    rows = []
    for dp in el.findall("datapoint"):
        if not dp.text:
            continue
        parts = dp.text.strip().split(",")
        if len(parts) < ncol:
            parts += ["nan"] * (ncol - len(parts))
        rows.append(parts[:ncol])
    try:
        data = np.array(rows, dtype=float) if rows and ncol else np.empty((0, ncol))
    except ValueError:  # a non-numeric cell somewhere: fall back to cell-by-cell parsing
        data = np.array([[parse_number(v)[0] if parse_number(v)[0] is not None else np.nan
                          for v in r] for r in rows], dtype=float)

    columns: dict[str, np.ndarray] = {}
    unmapped: list[str] = []
    for i, name in enumerate(raw_names[:ncol]):
        key = _ALIAS_TO_KEY.get(name)
        if key and key not in columns:
            columns[key] = data[:, i]
        else:
            unmapped.append(name)

    events = []
    for ev in el.findall("event"):
        t = parse_number(ev.get("time"))[0]
        if t is not None:
            events.append(FlightEvent(t, (ev.get("type") or "").lower(), ev.get("source")))
    events.sort(key=lambda e: e.time_s)
    attrs = {k: v for k, v in el.attrib.items() if k not in ("types", "name")}
    return DataBranch(name=el.get("name") or "Sustainer", columns=columns, raw_names=raw_names[:ncol],
                      events=events, unmapped=unmapped, attrs=attrs)


# ---------------------------------------------------------------------------
# Whole-design checks
# ---------------------------------------------------------------------------


def _design_level_issues(design: RocketDesign, walker: _ComponentWalker) -> None:
    add = design.issues.append
    if design.reference_diameter_m is None:
        add(Issue("warning", "rocket.diameter", "Couldn't determine the body diameter; enter it by hand."))
    if design.overall_length_m is None:
        add(Issue("warning", "rocket.length", "Couldn't determine the overall length; enter it by hand."))
    elif walker.nonstacked:
        add(Issue("info", "rocket.length", "Length assumes body parts are stacked end to end, but these "
                                            f"use custom positions: {', '.join(walker.nonstacked)}."))
    if not design.motor_configs:
        add(Issue("warning", "rocket.motors", "No motor configurations in the file."))
    for cfg in design.motor_configs:
        if not cfg.motors:
            add(Issue("info", f"motorconfig[{cfg.label}]", "Configuration has no motors loaded."))
        for m in cfg.motors:
            if not m.plugged and m.delay_s is None:
                add(Issue("warning", f"motor[{m.designation}]", "Motor delay missing."))
    if not design.recovery_devices:
        add(Issue("warning", "rocket.recovery", "No parachutes or streamers in the design."))
    if not design.simulations:
        add(Issue("warning", "rocket.simulations",
                  "No saved simulations. Run one in OpenRocket and save, or enter apogee and rail-exit "
                  "speed by hand. Descent rates will be estimated from chute size, Cd and mass."))
    known = {c.config_id for c in design.motor_configs}
    for sim in design.simulations:
        if sim.config_id and known and sim.config_id not in known:
            design.issues.append(Issue("warning", f"simulation[{sim.name}]",
                                       "Uses a motor configuration that isn't in the design."))
