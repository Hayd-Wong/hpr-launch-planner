"""Go / no-go checks. Each check is PASS, WARN, FAIL or N/A, with a plain-language reason.

Thresholds live in config/checks.json and can be edited on the Settings page. Each
default below names where it comes from. Those marked "planning default" or "rule of
thumb" are judgment calls: set them to your own and your club's standards.

Overall result:
    any FAIL                                       -> NO-GO
    any WARN, or a required check with no data     -> CAUTION
    otherwise                                      -> GO

This is a planning aid. The RSO makes the call at the field.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .geo import compass_point
from .model.descent import active_phases
from .model.predict import Prediction
from .ork.flightdata import SimAnalysis
from .ork.models import Source
from .sites import HazardDistance, Site
from .units import m_to_ft, m_to_miles, ms_to_fps, ms_to_mph
from .weather.conditions import HourlyConditions

PASS, WARN, FAIL, NA = "pass", "warn", "fail", "n/a"
GO, CAUTION, NO_GO = "GO", "CAUTION", "NO-GO"


@dataclass(frozen=True)
class Threshold:
    key: str
    label: str
    default: float
    unit: str
    source: str


THRESHOLDS: list[Threshold] = [
    Threshold("wind_warn_mph", "Surface wind: caution above", 15, "mph", "Planning default"),
    Threshold("wind_fail_mph", "Surface wind: no-go above", 20, "mph", "NAR High Power Rocketry Safety Code"),
    Threshold("gust_warn_mph", "Gusts: caution above", 20, "mph", "Shown separately; the RSO's call"),
    Threshold("cloud_margin_ft", "Required gap between apogee and cloud base", 500, "ft", "Planning default"),
    Threshold("ceiling_cover_pct", "Sky cover above which a cloud layer is a ceiling", 50, "%",
              "FAR 101.25(a): no launch where clouds cover more than 5/10 of the sky"),
    Threshold("visibility_fail_mi", "Visibility: no-go below", 5, "mi", "FAR 101.25(b)"),
    Threshold("precip_warn_pct", "Precipitation chance: caution above", 20, "%", "Planning default"),
    Threshold("precip_fail_pct", "Precipitation chance: no-go above", 50, "%", "Planning default"),
    Threshold("waiver_warn_pct", "Apogee: caution above this % of the waiver", 90, "%", "Planning default"),
    Threshold("rail_exit_warn_fps", "Rail exit speed: caution below", 52, "ft/s", "Common HPR guideline"),
    Threshold("aoa_warn_deg", "Rail-exit angle of attack: caution above", 15, "deg",
              "Rule of thumb (exit speed at least ~4x the wind)"),
    Threshold("aoa_fail_deg", "Rail-exit angle of attack: no-go above", 20, "deg", "Rule of thumb"),
    Threshold("stab_fail_cal", "Stability: no-go below", 0.5, "cal", "Rule of thumb"),
    Threshold("stab_low_cal", "Stability: caution below", 1.0, "cal", "Classic 1-caliber minimum"),
    Threshold("stab_high_cal", "Stability: caution above (overstable, weathercocks hard)", 3.0, "cal",
              "Rule of thumb"),
    Threshold("stab_low_pct", "Stability: caution below this % of length", 10, "%", "Rule of thumb"),
    Threshold("stab_high_pct", "Stability: caution above this % of length", 20, "%", "Rule of thumb"),
    Threshold("delay_primary_warn_s", "Motor ejection deploying a chute: caution if this far from apogee", 1, "s",
              "Planning default"),
    Threshold("delay_primary_fail_s", "Motor ejection deploying a chute: no-go if this far from apogee", 3, "s",
              "Planning default"),
    Threshold("delay_backup_late_s", "Backup motor ejection: caution if later than apogee +", 3, "s",
              "Planning default"),
    Threshold("delay_backup_early_s", "Backup motor ejection: no-go if earlier than apogee -", 1, "s",
              "Firing on the way up deploys at speed"),
    Threshold("ground_warn_fps", "Ground hit speed: caution above", 20, "ft/s", "Planning default"),
    Threshold("ground_fail_fps", "Ground hit speed: no-go above", 30, "ft/s", "Planning default"),
]


def default_thresholds() -> dict[str, float]:
    return {t.key: float(t.default) for t in THRESHOLDS}


def load_thresholds(path: Path | str | None) -> dict[str, float]:
    values = default_thresholds()
    if path is not None and Path(path).exists():
        try:
            stored = json.loads(Path(path).read_text(encoding="utf-8"))
        except ValueError:
            stored = {}
        for key, value in stored.items():
            if key in values and isinstance(value, (int, float)):
                values[key] = float(value)
    return values


def save_thresholds(path: Path | str, values: dict[str, float]) -> None:
    keep = {k: float(v) for k, v in values.items() if k in default_thresholds()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(keep, indent=2) + "\n", encoding="utf-8")


@dataclass
class CheckResult:
    key: str
    name: str
    status: str          # pass | warn | fail | n/a
    value: str
    detail: str
    source: str = ""
    required: bool = True


@dataclass
class GoNoGo:
    overall: str
    results: list[CheckResult] = field(default_factory=list)

    @property
    def reasons(self) -> list[str]:
        order = {FAIL: 0, WARN: 1, NA: 2}
        flagged = [r for r in self.results if r.status in (FAIL, WARN) or (r.status == NA and r.required)]
        flagged.sort(key=lambda r: order[r.status])
        return [f"{r.name}: {r.detail}" for r in flagged]


def overall_status(results: list[CheckResult]) -> str:
    if any(r.status == FAIL for r in results):
        return NO_GO
    if any(r.status == WARN or (r.status == NA and r.required) for r in results):
        return CAUTION
    return GO


def _higher_is_worse(value: float, warn: float | None, fail: float | None) -> str:
    if fail is not None and value > fail:
        return FAIL
    if warn is not None and value > warn:
        return WARN
    return PASS


def _ft(m: float) -> str:
    return f"{m_to_ft(m):,.0f} ft"


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def check_surface_wind(c: HourlyConditions | None, t: dict) -> CheckResult:
    src = "NAR HPR Safety Code: no launch above 20 mph"
    if c is None or c.surface_wind_ms is None:
        return CheckResult("wind", "Surface wind", NA, "-", "No surface wind data.", src)
    mph = ms_to_mph(c.surface_wind_ms)
    direction = (f" from {compass_point(c.surface_wind_from_deg)} ({c.surface_wind_from_deg:.0f} deg)"
                 if c.surface_wind_from_deg is not None else "")
    status = _higher_is_worse(mph, t["wind_warn_mph"], t["wind_fail_mph"])
    return CheckResult("wind", "Surface wind", status, f"{mph:.0f} mph{direction}",
                       f"{mph:.0f} mph sustained{direction}; limit {t['wind_fail_mph']:.0f} mph.", src)


def check_gusts(c: HourlyConditions | None, t: dict) -> CheckResult:
    if c is None or c.gust_ms is None:
        return CheckResult("gust", "Gusts", NA, "-", "No gust forecast.", required=False)
    mph = ms_to_mph(c.gust_ms)
    status = WARN if mph > t["gust_warn_mph"] else PASS
    return CheckResult("gust", "Gusts", status, f"{mph:.0f} mph",
                       f"Gusts to {mph:.0f} mph (caution above {t['gust_warn_mph']:.0f} mph).",
                       "Shown separately from sustained wind")


def check_clouds(c: HourlyConditions | None, apogee_m: float | None, t: dict) -> CheckResult:
    src = "FAR 101.25: not into clouds, nor where clouds cover more than 5/10 of the sky"
    if c is None or apogee_m is None:
        return CheckResult("clouds", "Clouds vs. apogee", NA, "-", "No cloud data or no apogee.", src)
    need = apogee_m + t["cloud_margin_ft"] * 0.3048
    sky = c.sky_cover_pct
    sky_txt = f"{sky:.0f}% sky cover" if sky is not None else "sky cover unknown"
    if c.ceiling_m is not None and c.ceiling_m < need:
        return CheckResult("clouds", "Clouds vs. apogee", FAIL, f"ceiling {_ft(c.ceiling_m)}",
                           f"Ceiling {_ft(c.ceiling_m)} AGL ({c.ceiling_source}) is below apogee + margin "
                           f"({_ft(need)}).", src)
    if c.cloud_base_m is not None and c.cloud_base_m < need:
        if sky is not None and sky > t["ceiling_cover_pct"]:
            return CheckResult("clouds", "Clouds vs. apogee", FAIL, f"clouds {_ft(c.cloud_base_m)}",
                               f"Clouds at ~{_ft(c.cloud_base_m)} AGL ({c.cloud_source}) with {sky_txt}, below "
                               f"apogee + margin ({_ft(need)}).", src)
        return CheckResult("clouds", "Clouds vs. apogee", WARN, f"clouds {_ft(c.cloud_base_m)}",
                           f"Scattered cloud at ~{_ft(c.cloud_base_m)} AGL ({c.cloud_source}) is below apogee + "
                           f"margin ({_ft(need)}). Launch only through a clear gap.", src)
    if sky is not None and sky > t["ceiling_cover_pct"] and c.ceiling_m is None and c.cloud_base_m is None:
        return CheckResult("clouds", "Clouds vs. apogee", WARN, sky_txt,
                           f"{sky_txt} but no cloud height; confirm the base is above {_ft(need)}.", src)
    if sky is None and c.ceiling_m is None and c.cloud_base_m is None:
        return CheckResult("clouds", "Clouds vs. apogee", NA, "-", "No cloud information.", src)
    return CheckResult("clouds", "Clouds vs. apogee", PASS, sky_txt,
                       f"No cloud forecast below apogee + margin ({_ft(need)}); {sky_txt}.", src)


def check_visibility(c: HourlyConditions | None, t: dict) -> CheckResult:
    src = "FAR 101.25(b): at least 5 statute miles"
    if c is None or c.visibility_m is None:
        return CheckResult("visibility", "Visibility", NA, "-", "No visibility forecast.", src, required=False)
    mi = m_to_miles(c.visibility_m)
    status = FAIL if mi < t["visibility_fail_mi"] else PASS
    return CheckResult("visibility", "Visibility", status, f"{mi:.0f} mi",
                       f"{mi:.1f} mi (minimum {t['visibility_fail_mi']:.0f} mi).", src)


def check_precip(c: HourlyConditions | None, t: dict) -> CheckResult:
    if c is not None and c.thunder:
        return CheckResult("precip", "Precipitation / thunder", FAIL, "thunder",
                           f"Thunder in the forecast ({c.weather_text}).", "No launching near thunderstorms")
    if c is None or c.precip_pct is None:
        return CheckResult("precip", "Precipitation / thunder", NA, "-", "No precipitation forecast.",
                           required=False)
    status = _higher_is_worse(c.precip_pct, t["precip_warn_pct"], t["precip_fail_pct"])
    extra = f" ({c.weather_text})" if c.weather_text else ""
    return CheckResult("precip", "Precipitation / thunder", status, f"{c.precip_pct:.0f}%",
                       f"{c.precip_pct:.0f}% chance of precipitation{extra}.", "Planning default")


def check_waiver(apogee_m: float | None, site: Site, t: dict) -> CheckResult:
    ceiling = site.waiver_ceiling_agl_m()
    src = f"Site waiver: {_ft(site.waiver_ceiling_m)} {site.waiver_reference}"
    if apogee_m is None or ceiling <= 0:
        return CheckResult("waiver", "Apogee vs. waiver", NA, "-", "No apogee or no waiver set.", src)
    pct = 100.0 * apogee_m / ceiling
    status = FAIL if pct >= 100.0 else WARN if pct > t["waiver_warn_pct"] else PASS
    return CheckResult("waiver", "Apogee vs. waiver", status, f"{_ft(apogee_m)} ({pct:.0f}%)",
                       f"Apogee {_ft(apogee_m)} AGL is {pct:.0f}% of the {_ft(ceiling)} AGL waiver.", src)


def check_rail_exit(p: Prediction | None, rail_name: str | None, t: dict) -> list[CheckResult]:
    src = "Common HPR guideline"
    if p is None or p.rail is None or p.rail.velocity_ms is None:
        why = "No rail selected." if p is None or p.rail is None else f"Rail-exit speed unknown ({p.rail.method})."
        return [CheckResult("rail_exit", "Rail exit speed", NA, "-", why, src),
                CheckResult("rail_aoa", "Rail-exit angle of attack", NA, "-", why)]
    r = p.rail
    fps = ms_to_fps(r.velocity_ms)
    rail = rail_name if rail_name and "ft" in rail_name else f"{m_to_ft(r.rail_length_m):.0f} ft rail"
    how = {"sim time series": "",
           "sim time series (past the sim's rail end, free-flight speed)":
               " Read from the sim past the end of its shorter rail."}.get(r.method, f" ({r.method}).")
    out = [CheckResult("rail_exit", "Rail exit speed", WARN if fps < t["rail_exit_warn_fps"] else PASS,
                       f"{fps:.0f} ft/s",
                       f"{fps:.0f} ft/s off the {rail} (guideline {t['rail_exit_warn_fps']:.0f} ft/s).{how}",
                       src)]
    if r.aoa_deg is None:
        out.append(CheckResult("rail_aoa", "Rail-exit angle of attack", NA, "-", "No surface wind."))
    else:
        status = _higher_is_worse(r.aoa_deg, t["aoa_warn_deg"], t["aoa_fail_deg"])
        gust = f"; {r.aoa_gust_deg:.0f} deg in gusts" if r.aoa_gust_deg is not None else ""
        out.append(CheckResult("rail_aoa", "Rail-exit angle of attack", status, f"{r.aoa_deg:.0f} deg",
                               f"atan(wind / exit speed) = {r.aoa_deg:.0f} deg sustained{gust}.",
                               "Rule of thumb (exit speed at least ~4x the wind)"))
    return out


def check_stability(a: SimAnalysis | None, t: dict) -> CheckResult:
    src = "Rule of thumb"
    if a is None or a.stability_rail_exit_cal is None:
        return CheckResult("stability", "Stability margin", NA, "-", "No stability data in the sim.", src)
    low = a.stability_min_cal if a.stability_min_cal is not None else a.stability_rail_exit_cal
    status, why = PASS, []
    if low < t["stab_fail_cal"]:
        status = FAIL
        why.append(f"minimum {low:.2f} cal is below {t['stab_fail_cal']:.1f} cal")
    elif low < t["stab_low_cal"]:
        status = WARN
        why.append(f"minimum {low:.2f} cal is below {t['stab_low_cal']:.1f} cal")
    if a.stability_rail_exit_cal > t["stab_high_cal"]:
        status = WARN if status == PASS else status
        why.append(f"{a.stability_rail_exit_cal:.2f} cal at rail exit is overstable (above "
                   f"{t['stab_high_cal']:.1f} cal; it will weathercock hard)")
    pct = a.stability_min_pct if a.stability_min_pct is not None else a.stability_rail_exit_pct
    if pct is not None and not (t["stab_low_pct"] <= pct <= t["stab_high_pct"]):
        status = WARN if status == PASS else status
        why.append(f"{pct:.2f}% of length is outside {t['stab_low_pct']:.0f}-{t['stab_high_pct']:.0f}%")
    value = f"{a.stability_rail_exit_cal:.2f} cal" + (f" / {a.stability_rail_exit_pct:.2f}%"
                                                      if a.stability_rail_exit_pct is not None else "")
    detail = f"At rail exit {value}; minimum in powered flight {low:.2f} cal."
    if why:
        detail += " " + "; ".join(why).capitalize() + "."
    return CheckResult("stability", "Stability margin", status, value, detail, src)


def check_motor_delay(a: SimAnalysis | None, t: dict) -> CheckResult:
    name = "Motor delay vs. apogee"
    if a is None:
        return CheckResult("delay", name, NA, "-", "No simulation.")
    if a.motor_plugged:
        if a.motor_ejection_primary:
            return CheckResult("delay", name, FAIL, "plugged",
                               "Motor is plugged but a chute is set to deploy on motor ejection.")
        return CheckResult("delay", name, PASS, "plugged", "Plugged motor; deployment is electronic.")
    dt = a.ejection_after_apogee_s
    if dt is None:
        return CheckResult("delay", name, NA, "-", "Ejection timing unknown (no burnout time or delay).")
    v = f", at {ms_to_fps(a.ejection_velocity_ms):.0f} ft/s" if a.ejection_velocity_ms is not None else ""
    when = f"{abs(dt):.1f} s {'after' if dt >= 0 else 'before'} apogee"
    base = (f"Ejection fires {when}{v} (delay {a.motor_delay_s:g} s, optimum "
            f"{a.optimum_delay_s:.1f} s)" if a.optimum_delay_s is not None else f"Ejection fires {when}{v}")
    if a.motor_ejection_primary:
        status = _higher_is_worse(abs(dt), t["delay_primary_warn_s"], t["delay_primary_fail_s"])
        return CheckResult("delay", name, status, f"{dt:+.1f} s", base + "; it deploys the recovery.")
    if dt < -t["delay_backup_early_s"]:
        status = FAIL
    elif dt < 0 or dt > t["delay_backup_late_s"]:
        status = WARN
    else:
        status = PASS
    return CheckResult("delay", name, status, f"{dt:+.1f} s",
                       base + "; it's the backup to electronic deployment.")


def check_ground_hit(p: Prediction | None, t: dict) -> CheckResult:
    if p is None:
        return CheckResult("ground", "Ground hit speed", NA, "-", "No prediction.")
    fps = ms_to_fps(p.full.ground_speed_ms)
    status = _higher_is_worse(fps, t["ground_warn_fps"], t["ground_fail_fps"])
    # Every phase that opens during the descent is still open at touchdown; the last one lands.
    under = active_phases(p.phases, p.apogee.altitude_m)[-1][0].name
    return CheckResult("ground", "Ground hit speed", status, f"{fps:.0f} ft/s",
                       f"{fps:.0f} ft/s under {under}.", "Planning default")


def check_hazards(hazards: list[HazardDistance]) -> list[CheckResult]:
    out = []
    for h in hazards:
        name = f"Hazard: {h.hazard.name}"
        limits = f"caution < {_ft(h.hazard.warn_m)}, no-go < {_ft(h.hazard.fail_m)}"
        if h.distance_m is None:
            out.append(CheckResult(f"hazard:{h.hazard.id}", name, NA, "not drawn",
                                   "Not drawn yet; add it on the Sites page.", limits))
            continue
        where = "inside it" if h.inside else f"{_ft(h.distance_m)} away"
        out.append(CheckResult(f"hazard:{h.hazard.id}", name, h.status,
                               "inside" if h.inside else _ft(h.distance_m),
                               f"Predicted landing is {where} ({limits}).", limits))
    return out


def check_inputs(a: SimAnalysis | None, p: Prediction | None, site: Site) -> list[CheckResult]:
    out = []
    if a is not None and any(i.message.startswith("Out of date") for i in a.issues):
        out.append(CheckResult("sim_outdated", "Simulation data", WARN, "out of date",
                               "OpenRocket marked this sim out of date; re-run and save it."))
    if p is not None and any(ph.source == Source.ESTIMATE.value for ph in p.phases):
        out.append(CheckResult("estimates", "Descent rates", WARN, "estimated",
                               "Estimated from chute size, Cd and mass (no usable sim)."))
    if p is not None:
        for note in p.apogee.notes:
            out.append(CheckResult("weathercock", "Weathercocking", WARN, "check", note))
    if a is not None:
        for issue in a.issues:
            if "never deployed" in issue.message:
                out.append(CheckResult("deploy", "Recovery deployment", WARN, "check", issue.message))
    for pad in site.pads:
        if pad.placeholder:
            out.append(CheckResult("pad", "Pad location", WARN, "placeholder",
                                   f"'{pad.name}' coordinates are placeholders; landing positions on the map "
                                   "aren't real until you set them."))
    return out


def evaluate(*, conditions: HourlyConditions | None, prediction: Prediction | None, analysis: SimAnalysis | None,
             site: Site, hazards: list[HazardDistance], thresholds: dict[str, float],
             rail_name: str | None = None, prediction_error: str | None = None) -> GoNoGo:
    t = {**default_thresholds(), **thresholds}
    apogee = prediction.apogee.altitude_m if prediction is not None else (analysis.apogee_m if analysis else None)
    results = []
    if prediction_error:
        results.append(CheckResult("prediction", "Flight prediction", FAIL, "failed",
                                   f"Can't predict the flight: {prediction_error}"))
    results += [
        check_surface_wind(conditions, t),
        check_gusts(conditions, t),
        check_clouds(conditions, apogee, t),
        check_visibility(conditions, t),
        check_precip(conditions, t),
        check_waiver(apogee, site, t),
        *check_rail_exit(prediction, rail_name, t),
        check_stability(analysis, t),
        check_motor_delay(analysis, t),
        check_ground_hit(prediction, t),
        *check_hazards(hazards),
        *check_inputs(analysis, prediction, site),
    ]
    return GoNoGo(overall_status(results), results)
