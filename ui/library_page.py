"""Rocket library: import .ork files, browse and compare versions, fill in missing values, enter rockets by hand."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from launchplanner.library import compare_summaries
from launchplanner.manual import ManualDevice, ManualFlight, ManualRocket
from launchplanner.ork import OrkFormatError
from launchplanner.ork.flightdata import analyze_simulation
from launchplanner.units import (fps_to_ms, ft_to_m, in_to_m, kg_to_lb, lb_to_kg, m_per_ms_to_ft_per_mph, m_to_ft,
                                 m_to_in, ms_to_fps)

from . import common

FT_PER_MPH_PER_M_PER_MS = m_per_ms_to_ft_per_mph(1.0)   # 1 m per (m/s) = 1.4667 ft per mph


def _issues(design) -> None:
    for i in design.issues:
        if i.severity in ("warning", "error"):
            st.warning(f"**{i.field}**: {i.message}")
    notes = [i for i in design.issues if i.severity == "info"]
    if notes:
        with st.expander(f"{len(notes)} notes from the parser"):
            st.markdown("\n".join(f"- `{i.field}`: {i.message}" for i in notes))


def _summary_tables(summary: dict) -> None:
    st.markdown("**Motor configurations**")
    st.dataframe(pd.DataFrame([{"Configuration": k, "Motors": v} for k, v in summary["motor configs"].items()]),
                 hide_index=True)
    st.markdown("**Recovery devices**")
    st.dataframe(pd.DataFrame([{"Device": k, **v} for k, v in summary["recovery"].items()]), hide_index=True)
    sims = summary.get("simulations") or {}
    if sims:
        st.markdown("**Saved simulations**")
        rows = [{"Simulation": name, **{k: (", ".join(map(str, v)) if isinstance(v, list) else v)
                                        for k, v in values.items()}} for name, values in sims.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("No saved simulations in this file. Run them in OpenRocket and save, or enter flight values "
                "under **Fill in missing values**.")


# --- import ------------------------------------------------------------------------------


def _import_tab(lib) -> None:
    up = st.file_uploader("OpenRocket design (.ork)", type=["ork"], key="ork_upload")
    if up is None:
        st.caption("New (zip) and old (gzip) .ork files both work. Run your sims in OpenRocket and save the file "
                   "first, so the planner can use the measured descent rates.")
        return
    data = up.getvalue()
    try:
        check = lib.check_import(data, up.name)
    except OrkFormatError as exc:
        st.error(str(exc))
        return
    d = check.design
    st.subheader(d.name)
    size = []
    if d.reference_diameter_m:
        size.append(f"{m_to_in(d.reference_diameter_m):.2f} in diameter")
    if d.overall_length_m:
        size.append(f"{m_to_in(d.overall_length_m):.1f} in long")
    st.caption(" · ".join([d.openrocket_version or "OpenRocket", f"{d.file_format} file",
                           f"schema {d.file_version or '?'}"] + size))
    _issues(d)
    _summary_tables(check.summary)
    if check.duplicate is not None:
        st.info(f"This exact file is already in the library as {lib.rocket(check.duplicate.rocket_id).name} "
                f"{check.duplicate.label}.")
    target = None
    if check.existing is not None:
        nxt = check.existing.version_count + 1
        how = st.radio("A rocket with this name is already in the library. Save as:",
                       [f"New version of '{check.existing.name}' (v{nxt})", "A separate rocket"], key="import_how")
        target = check.existing.id if how.startswith("New version") else None
    notes = st.text_input("What changed? (optional)", key="import_notes", placeholder="e.g. 72 in main, new motor")
    if st.button("Save to library", type="primary"):
        v = lib.save_import(data, up.name, rocket_id=target, notes=notes, check=check)
        common.bump()
        st.success(f"Saved {lib.rocket(v.rocket_id).name} {v.label}. Plan with it on the Plan launch page.")


# --- browse ---------------------------------------------------------------------------------


def _sim_details(design) -> None:
    sims = [s for s in design.simulations if s.has_flight_data]
    if not sims:
        st.info("No saved simulation data in this version.")
        return
    sim = design.simulation(st.selectbox("Simulation", [s.name for s in sims], key=f"libsim_{id(design)}"))
    a = analyze_simulation(design, sim)
    cfg = design.config(sim.config_id)
    st.caption(f"Motor configuration: {cfg.label if cfg else '?'} · status: {sim.status}")
    c = st.columns(4)
    c[0].metric("Apogee", f"{m_to_ft(a.apogee_m):,.0f} ft" if a.apogee_m else "—")
    c[1].metric("Max speed", common.fps(a.max_velocity_ms))
    c[2].metric("Max accel", f"{a.max_acceleration_ms2 / 9.80665:.1f} g" if a.max_acceleration_ms2 else "—")
    c[3].metric("Rail exit (sim rail)", common.fps(a.rail_exit_velocity_ms))
    c = st.columns(4)
    c[0].metric("Stability at rail exit", f"{a.stability_rail_exit_cal:.2f} cal" if a.stability_rail_exit_cal else "—",
                f"{a.stability_rail_exit_pct:.2f}% of length" if a.stability_rail_exit_pct else None,
                delta_color="off")
    c[1].metric("Ground hit", common.fps(a.ground_hit_velocity_ms))
    c[2].metric("Optimum delay", f"{a.optimum_delay_s:.1f} s" if a.optimum_delay_s is not None else "—",
                f"motor delay {a.motor_delay_s:g} s" if a.motor_delay_s is not None else
                ("plugged" if a.motor_plugged else None), delta_color="off")
    wc = a.weathercock
    c[3].metric("Weathercocking", f"{m_per_ms_to_ft_per_mph(wc.offset_per_ms):.1f} ft/mph" if wc else "—",
                f"calibrated at {wc.wind_speed_ms * 2.23694:.1f} mph" if wc else None, delta_color="off")
    if a.wind_check is not None:
        st.caption(f"Wind direction check: {a.wind_check.note}")
    if a.descent_phases:
        st.markdown("**Descent phases measured from the sim**")
        st.dataframe(pd.DataFrame([{
            "Devices out": " + ".join(p.device_names),
            "Opens": p.trigger.describe() if p.trigger else "—",
            "CdA/m measured (m²/kg)": round(p.beta_m2_kg, 5) if p.beta_m2_kg else None,
            "CdA/m from chute sizes (m²/kg)": round(p.beta_design_m2_kg, 5) if p.beta_design_m2_kg else None,
            "Descent rate near ground (ft/s)": round(ms_to_fps(p.descent_rate_ms(1.225)), 1) if p.beta() else None,
            "Samples": p.samples} for p in a.descent_phases]), hide_index=True)
    for issue in a.issues:
        st.warning(issue.message)
    if len(a.stability_time_s):
        st.markdown("**Stability margin over the ascent (calibers)**")
        st.line_chart(pd.DataFrame({"time (s)": a.stability_time_s, "stability (cal)": a.stability_cal})
                      .set_index("time (s)"), height=220)


def _fills(lib, v, design) -> None:
    if v.source == "manual":
        st.info("This version was entered by hand. To change it, add a new version on the Manual entry tab.")
        st.json(v.manual.get("rocket", {}))
        return
    fills = dict(v.manual.get("fills", {}))
    st.caption("Values typed here override or complete the .ork file and are marked as filled in by hand.")
    with st.form(f"fills_{v.id}"):
        c = st.columns(3)
        dia = c[0].number_input("Body diameter (in)", value=m_to_in(fills["diameter_m"]) if fills.get("diameter_m")
                                else None, min_value=0.0, step=0.1, placeholder=f"{m_to_in(design.reference_diameter_m):.2f}"
                                if design.reference_diameter_m else "missing")
        length = c[1].number_input("Overall length (in)", value=m_to_in(fills["length_m"]) if fills.get("length_m")
                                   else None, min_value=0.0, step=0.5, placeholder=f"{m_to_in(design.overall_length_m):.1f}"
                                   if design.overall_length_m else "missing")
        mass = c[2].number_input("Descent mass (lb)", value=kg_to_lb(fills["descent_mass_kg"])
                                 if fills.get("descent_mass_kg") else None, min_value=0.0, step=0.1,
                                 help="Used only when descent rates have to be estimated (no usable sim).")
        new = {"diameter_m": in_to_m(dia) if dia else None, "length_m": in_to_m(length) if length else None,
               "descent_mass_kg": lb_to_kg(mass) if mass else None}

        def changed(key, value, current):
            """Store a device value only if it was filled in before or differs from the file."""
            if value is None:
                return fills.get(key)
            if key in fills or current is None or abs(value - current) > 1e-9:
                return value
            return None

        for dev in design.recovery_devices:
            st.markdown(f"**{dev.name}** ({dev.kind}, {dev.deploy.describe()})")
            c = st.columns(3)
            key = f"recovery.{dev.component_id}"
            if dev.kind == "parachute":
                val = c[0].number_input("Diameter (in)", value=m_to_in(dev.diameter_m) if dev.diameter_m else None,
                                        min_value=0.0, step=1.0, key=f"{key}.d.{v.id}")
                new[f"{key}.diameter_m"] = changed(f"{key}.diameter_m", in_to_m(val) if val else None, dev.diameter_m)
            else:
                ln = c[0].number_input("Strip length (in)", value=m_to_in(dev.strip_length_m) if dev.strip_length_m
                                       else None, min_value=0.0, step=1.0, key=f"{key}.l.{v.id}")
                wd = c[1].number_input("Strip width (in)", value=m_to_in(dev.strip_width_m) if dev.strip_width_m
                                       else None, min_value=0.0, step=0.5, key=f"{key}.w.{v.id}")
                new[f"{key}.strip_length_m"] = changed(f"{key}.strip_length_m", in_to_m(ln) if ln else None,
                                                       dev.strip_length_m)
                new[f"{key}.strip_width_m"] = changed(f"{key}.strip_width_m", in_to_m(wd) if wd else None,
                                                      dev.strip_width_m)
            cd = c[2].number_input("Cd (blank = OpenRocket's auto value)", value=dev.cd, min_value=0.0, step=0.05,
                                   key=f"{key}.cd.{v.id}")
            new[f"{key}.cd"] = changed(f"{key}.cd", cd, dev.cd)
        if st.form_submit_button("Save fill-ins", type="primary"):
            lib.set_fills(v.id, {k: val for k, val in new.items() if val not in (None, "")})
            common.bump()
            st.success("Saved.")

    flight = v.manual.get("flight") or {}
    with st.expander("Flight values by hand (for motor configurations without a saved sim)", expanded=bool(flight)):
        with st.form(f"flight_{v.id}"):
            c = st.columns(3)
            apo = c[0].number_input("Apogee (ft AGL)", value=m_to_ft(flight["apogee_m"]) if flight else None,
                                    min_value=0.0, step=50.0)
            mass = c[1].number_input("Descent mass (lb)", value=kg_to_lb(flight["descent_mass_kg"]) if flight else None,
                                     min_value=0.0, step=0.1)
            tta = c[2].number_input("Time to apogee (s)", value=flight.get("time_to_apogee_s"), min_value=0.0)
            c = st.columns(3)
            burn = c[0].number_input("Burnout time (s)", value=flight.get("burnout_time_s"), min_value=0.0)
            rail = c[1].number_input("Rail length for the exit speed (ft)", value=m_to_ft(flight["rail_length_m"])
                                     if flight.get("rail_length_m") else None, min_value=0.0)
            vexit = c[2].number_input("Rail exit speed (ft/s)", value=ms_to_fps(flight["rail_exit_velocity_ms"])
                                      if flight.get("rail_exit_velocity_ms") else None, min_value=0.0)
            c = st.columns(3)
            stab = c[0].number_input("Stability (cal)", value=flight.get("stability_cal"), min_value=-5.0)
            delay = c[1].number_input("Motor delay (s, blank = plugged)", value=flight.get("motor_delay_s"),
                                      min_value=0.0)
            gain = c[2].number_input("Weathercocking (ft upwind per mph)",
                                     value=flight.get("weathercock_m_per_ms", 0.0) * FT_PER_MPH_PER_M_PER_MS,
                                     min_value=0.0)
            cols = st.columns(2)
            save = cols[0].form_submit_button("Save flight values", type="primary")
            clear = cols[1].form_submit_button("Remove flight values")
        if save:
            if not apo or not mass:
                st.error("Apogee and descent mass are required.")
            else:
                lib.set_manual_flight(v.id, {
                    "apogee_m": ft_to_m(apo), "descent_mass_kg": lb_to_kg(mass), "time_to_apogee_s": tta,
                    "burnout_time_s": burn, "rail_length_m": ft_to_m(rail) if rail else None,
                    "rail_exit_velocity_ms": fps_to_ms(vexit) if vexit else None, "stability_cal": stab,
                    "motor_delay_s": delay, "weathercock_m_per_ms": (gain or 0.0) / FT_PER_MPH_PER_M_PER_MS})
                common.bump()
                st.success("Saved. 'Manual flight values' now appears as a simulation choice on the Plan page.")
        if clear:
            lib.set_manual_flight(v.id, None)
            common.bump()
            st.success("Removed.")


def _rockets_tab(lib) -> None:
    rockets = lib.rockets()
    if not rockets:
        st.info("No rockets yet. Import an .ork file or enter one by hand.")
        return
    by_id = {r.id: r for r in rockets}
    rocket = by_id[st.selectbox("Rocket", list(by_id), key="lib_rocket",
                                format_func=lambda i: f"{by_id[i].name} ({by_id[i].version_count} versions)")]
    versions = lib.versions(rocket.id)
    st.dataframe(pd.DataFrame([{"Version": f"v{v.version_no}", "Saved": v.uploaded_at[:16].replace("T", " "),
                                "From": v.filename or "manual entry", "Notes": v.notes} for v in versions]),
                 hide_index=True)
    t = rocket.tuning_factors
    if (t.descent_rate_factor, t.weathercock_factor) != (1.0, 1.0):
        st.info(f"Tuned from the flight log: descent rate x{t.descent_rate_factor:.2f}, weathercocking "
                f"x{t.weathercock_factor:.2f}. Change it on the Flight log page.")
    vmap = {v.id: v for v in reversed(versions)}
    v = vmap[st.selectbox("Version", list(vmap), format_func=lambda i: vmap[i].label, key=f"lib_version_{rocket.id}")]
    design = common.design_cached(v.id, common.revision())
    summary_tab, compare_tab, sim_tab, fill_tab = st.tabs(
        ["Summary", "Compare versions", "Simulation details", "Fill in missing values"])
    with summary_tab:
        _issues(design)
        _summary_tables(v.summary)
        data = lib.file_bytes(v.id)
        if data:
            st.download_button("Download the original .ork", data, file_name=v.filename or "rocket.ork")
    with compare_tab:
        if len(versions) < 2:
            st.info("Only one version so far. Upload a changed .ork with the same rocket name to compare.")
        else:
            labels = {x.id: x.label for x in versions}
            ids = [x.id for x in versions]
            c = st.columns(2)
            a = c[0].selectbox("Compare", ids, index=len(ids) - 2, format_func=labels.get, key=f"cmp_a_{rocket.id}")
            b = c[1].selectbox("with", ids, index=len(ids) - 1, format_func=labels.get, key=f"cmp_b_{rocket.id}")
            rows = compare_summaries(lib.version(a).summary, lib.version(b).summary)
            only = st.toggle("Only show what changed", value=True, key=f"cmp_only_{rocket.id}")
            table = pd.DataFrame([{"Field": f, labels[a]: str(x), labels[b]: str(y), "Changed": "✱" if ch else ""}
                                  for f, x, y, ch in rows if ch or not only])
            st.dataframe(table, hide_index=True) if len(table) else st.success("No differences.")
    with sim_tab:
        _sim_details(design)
    with fill_tab:
        _fills(lib, v, design)


# --- manual entry ------------------------------------------------------------------------------


def _manual_tab(lib) -> None:
    st.caption("For a rocket without an .ork file. Descent rates are estimated from chute size, Cd and mass, "
               "and everything is marked as entered by hand.")
    rockets = lib.rockets()
    with st.form("manual_rocket"):
        c = st.columns(3)
        name = c[0].text_input("Rocket name")
        motor = c[1].text_input("Motor", placeholder="e.g. AeroTech I229T")
        attach = c[2].selectbox("Save as", [None] + [r.id for r in rockets],
                                format_func=lambda i: "A new rocket" if i is None else
                                f"New version of {next(r.name for r in rockets if r.id == i)}")
        c = st.columns(4)
        dia = c[0].number_input("Diameter (in)", min_value=0.0, value=None, step=0.1)
        length = c[1].number_input("Length (in)", min_value=0.0, value=None, step=1.0)
        mass = c[2].number_input("Descent mass (lb)", min_value=0.0, value=None, step=0.1)
        apo = c[3].number_input("Apogee (ft AGL)", min_value=0.0, value=None, step=50.0)
        c = st.columns(4)
        tta = c[0].number_input("Time to apogee (s)", min_value=0.0, value=None)
        burn = c[1].number_input("Burnout time (s)", min_value=0.0, value=None)
        rail = c[2].number_input("Rail length for exit speed (ft)", min_value=0.0, value=None)
        vexit = c[3].number_input("Rail exit speed (ft/s)", min_value=0.0, value=None)
        c = st.columns(3)
        stab = c[0].number_input("Stability (cal)", value=None)
        delay = c[1].number_input("Motor delay (s, blank = plugged)", min_value=0.0, value=None)
        gain = c[2].number_input("Weathercocking (ft upwind per mph)", min_value=0.0, value=0.0)
        st.markdown("**Recovery devices** (Cd blank = 0.8 for a parachute)")
        devices = st.data_editor(pd.DataFrame([
            {"Name": "Drogue", "Type": "parachute", "Diameter (in)": 18.0, "Cd": None, "Deploys at": "apogee",
             "Altitude (ft)": None},
            {"Name": "Main", "Type": "parachute", "Diameter (in)": 60.0, "Cd": None, "Deploys at": "altitude",
             "Altitude (ft)": 600.0}]), num_rows="dynamic", hide_index=True, key="manual_devices",
            column_config={"Type": st.column_config.SelectboxColumn(options=["parachute", "streamer"]),
                           "Deploys at": st.column_config.SelectboxColumn(options=["apogee", "altitude", "ejection"])})
        submitted = st.form_submit_button("Save rocket", type="primary")
    if not submitted:
        return
    if not name or not mass or not apo:
        st.error("Name, descent mass and apogee are required.")
        return
    devs = []
    for _, row in devices.iterrows():
        if not row.get("Name"):
            continue
        alt = row.get("Altitude (ft)")
        devs.append(ManualDevice(
            name=str(row["Name"]), kind=str(row.get("Type") or "parachute"),
            diameter_m=in_to_m(float(row["Diameter (in)"])) if pd.notna(row.get("Diameter (in)")) else None,
            cd=float(row["Cd"]) if pd.notna(row.get("Cd")) else None,
            deploy_event=str(row.get("Deploys at") or "apogee"),
            deploy_altitude_m=ft_to_m(float(alt)) if pd.notna(alt) else None))
    spec = ManualRocket(
        name=name, motor_label=motor, devices=devs, diameter_m=in_to_m(dia) if dia else None,
        length_m=in_to_m(length) if length else None,
        flight=ManualFlight(apogee_m=ft_to_m(apo), descent_mass_kg=lb_to_kg(mass), time_to_apogee_s=tta,
                            burnout_time_s=burn, rail_length_m=ft_to_m(rail) if rail else None,
                            rail_exit_velocity_ms=fps_to_ms(vexit) if vexit else None, stability_cal=stab,
                            motor_delay_s=delay, weathercock_m_per_ms=(gain or 0.0) / FT_PER_MPH_PER_M_PER_MS))
    v = lib.save_manual(spec, rocket_id=attach)
    common.bump()
    st.success(f"Saved {lib.rocket(v.rocket_id).name} {v.label}.")


def render():
    st.title("Rocket library")
    lib = common.library()
    import_tab, rockets_tab, manual_tab = st.tabs(["Import .ork", "Rockets and versions", "Manual entry"])
    with import_tab:
        _import_tab(lib)
    with rockets_tab:
        _rockets_tab(lib)
    with manual_tab:
        _manual_tab(lib)
