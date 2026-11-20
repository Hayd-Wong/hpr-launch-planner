"""Flight log: enter what actually happened, compare it with the prediction, and tune the model."""

from __future__ import annotations

from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from launchplanner.flightlog import actual_from_inputs, compare, suggest_tuning
from launchplanner.geo import magnetic_to_true
from launchplanner.mapview import flight_map
from launchplanner.planner import Tuning
from launchplanner.units import m_to_ft

from . import common

MANUAL_SIM = "Manual flight values"


def _tz(sites, site_id) -> str:
    site = sites.get(site_id)
    return site.timezone if site else "America/New_York"


def _actual_form(lib, f, tz, declination):
    act = f.actual
    clicked = st.session_state.get(f"click_{f.id}")
    lat0 = clicked[0] if clicked else act.get("landing_lat")
    lon0 = clicked[1] if clicked else act.get("landing_lon")
    planned = datetime.fromisoformat(f.planned_for).astimezone(ZoneInfo(tz)) if f.planned_for else None
    flown = datetime.fromisoformat(act["flown_at"]).astimezone(ZoneInfo(tz)) if act.get("flown_at") else planned
    with st.form(f"actual_{f.id}_{lat0}_{lon0}"):
        st.markdown("**What actually happened**")
        c = st.columns(2)
        day = c[0].date_input("Date", value=flown.date() if flown else None)
        hour = c[1].time_input("Launch time", value=flown.time().replace(second=0, microsecond=0) if flown
                               else dtime(12, 0))
        apogee = st.number_input("Altimeter apogee (ft AGL)", value=act.get("apogee_ft"), min_value=0.0, step=10.0)
        c = st.columns(2)
        lat = c[0].number_input("Landing latitude", value=lat0, format="%.6f")
        lon = c[1].number_input("Landing longitude", value=lon0, format="%.6f")
        st.caption("Paste GPS coordinates, or click the landing spot on the map.")
        c = st.columns(3)
        wind = c[0].number_input("Measured wind (mph)", value=act.get("wind_mph"), min_value=0.0, step=0.5)
        wdir = c[1].number_input("From (deg)", value=act.get("wind_from_deg"), min_value=0.0, max_value=359.0,
                                 step=5.0)
        gust = c[2].number_input("Gusts (mph)", value=act.get("gust_mph"), min_value=0.0, step=0.5)
        magnetic = st.checkbox(f"Direction is a compass reading (correct by {declination:+.0f} deg)")
        c = st.columns(2)
        temp = c[0].number_input("Temperature (F)", value=act.get("temperature_f"), step=1.0)
        alt = c[1].text_input("Altimeter", value=act.get("altimeter", ""))
        notes = st.text_area("Notes", value=f.notes, height=80)
        if st.form_submit_button("Save results", type="primary"):
            direction = magnetic_to_true(wdir, declination) if (magnetic and wdir is not None) else wdir
            when = datetime.combine(day, hour, ZoneInfo(tz)).isoformat() if day else None
            lib.record_actual(f.id, actual_from_inputs(apogee, lat, lon, wind_mph=wind, wind_from_deg=direction,
                                                       gust_mph=gust, temperature_f=temp, flown_at=when,
                                                       altimeter=alt), notes=notes)
            st.session_state.pop(f"click_{f.id}", None)
            st.success("Saved.")
            st.rerun()


def _tuning(lib, rocket, flights):
    st.subheader("Tune the model from your flights")
    t = rocket.tuning_factors
    st.write(f"Current tuning for **{rocket.name}**: descent rate x{t.descent_rate_factor:.2f}, weathercocking "
             f"x{t.weathercock_factor:.2f} (1.00 = exactly as simulated).")
    flown = [f for f in flights if f.flown and f.actual.get("landing_lat") is not None]
    key = f"tuning_suggestion_{rocket.id}"
    if not flown:
        st.caption("Log at least one flight with a landing spot to get a suggestion.")
    elif st.button(f"Suggest tuning from {len(flown)} flight(s)"):
        cases = []
        for f in flown:
            try:
                sel = lib.selection(f.version_id, f.prediction.get("config_id"),
                                    None if f.sim_name == MANUAL_SIM else f.sim_name)
            except (ValueError, KeyError):
                continue
            cases.append((sel, f.prediction, f.actual))
        with st.spinner("Rerunning your flights..."):
            st.session_state[key] = suggest_tuning(cases)
    s = st.session_state.get(key)
    if s is not None:
        st.info(f"Suggested: descent rate x{s.tuning.descent_rate_factor:.2f}, weathercocking "
                f"x{s.tuning.weathercock_factor:.2f}. RMS landing miss over {s.flights_used} flight(s): "
                f"{s.rms_miss_before_ft:,.0f} ft as simulated, {s.rms_miss_after_ft:,.0f} ft tuned. "
                "With only a flight or two, treat this as a hint, not a law.")
        if st.button("Apply the suggestion to this rocket", type="primary"):
            lib.set_tuning(rocket.id, s.tuning)
            common.bump()
            st.session_state.pop(key, None)
            st.rerun()
    with st.expander("Set tuning by hand"):
        c = st.columns(2)
        r = c[0].number_input("Descent rate factor", 0.3, 3.0, float(t.descent_rate_factor), 0.01)
        w = c[1].number_input("Weathercocking factor", 0.0, 4.0, float(t.weathercock_factor), 0.05)
        c = st.columns(2)
        if c[0].button("Save tuning"):
            lib.set_tuning(rocket.id, Tuning(r, w))
            common.bump()
            st.rerun()
        if c[1].button("Reset to 1.00 (as simulated)"):
            lib.set_tuning(rocket.id, Tuning())
            common.bump()
            st.rerun()


def render():
    st.title("Flight log")
    lib = common.library()
    rockets = lib.rockets()
    if not rockets:
        st.info("No rockets yet. Import one on the Rocket library page.")
        return
    by_id = {r.id: r for r in rockets}
    rocket = by_id[st.selectbox("Rocket", list(by_id), format_func=lambda i: by_id[i].name, key="log_rocket")]
    flights = lib.flights(rocket.id)
    sites = {s.id: s for s in common.site_store().list()}
    if not flights:
        st.info("No flights logged yet. On the Plan launch page, use **Save this hour to the flight log** "
                "before you fly, then come back here with the results.")
        _tuning(lib, rocket, flights)
        return

    rows = []
    for f in flights:
        cmp_ = compare(f.prediction, f.actual) if f.flown else None
        rows.append({
            "Planned for": common.time_label(datetime.fromisoformat(f.planned_for), _tz(sites, f.site_id))
            if f.planned_for else "—",
            "Site": sites[f.site_id].name.split(" - ")[0] if f.site_id in sites else f.site_id,
            "Motor config": f.config_label, "Simulation": f.sim_name,
            "Plan said": f.prediction.get("overall", "—"),
            "Predicted apogee (ft)": round(m_to_ft(f.prediction["apogee_m"])) if f.prediction.get("apogee_m") else None,
            "Actual apogee (ft)": f.actual.get("apogee_ft"),
            "Landing miss (ft)": round(cmp_.landing_miss_ft) if cmp_ and cmp_.landing_miss_ft is not None else None,
            "Status": "flown" if f.flown else "planned",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    fmap = {f.id: f for f in flights}
    labels = {f.id: f"{row['Planned for']} - {row['Motor config']} ({row['Status']})" for f, row in zip(flights, rows)}
    f = fmap[st.selectbox("Flight", list(fmap), format_func=labels.get, key=f"log_flight_{rocket.id}")]
    pred, act = f.prediction, f.actual
    tz = _tz(sites, f.site_id)
    declination = sites[f.site_id].magnetic_declination_deg if f.site_id in sites else 0.0
    pad = pred.get("pad") or {}

    left, right = st.columns([3, 2], gap="medium")
    with left:
        if pad:
            out = st_folium(flight_map(pad["lat"], pad["lon"], (pred.get("landing_lat"), pred.get("landing_lon")),
                                       (act.get("landing_lat"), act.get("landing_lon")) if act else None),
                            height=470, use_container_width=True, returned_objects=["last_clicked"],
                            key=f"flight_map_{f.id}")
            clicked = (out or {}).get("last_clicked")
            if clicked and st.session_state.get(f"click_{f.id}") != (clicked["lat"], clicked["lng"]):
                st.session_state[f"click_{f.id}"] = (clicked["lat"], clicked["lng"])
                st.rerun()
            st.caption("Red flag: predicted landing. Green: actual. Click the map to set the landing spot.")
    with right:
        st.markdown(f"**The plan said {common.OVERALL_BADGE.get(pred.get('overall'), pred.get('overall'))}**")
        if pred.get("reasons"):
            with st.expander("Reasons at the time"):
                st.markdown("\n".join(f"- {r}" for r in pred["reasons"]))
        _actual_form(lib, f, tz, declination)

    if f.flown:
        cmp_ = compare(pred, act)
        c = st.columns(4)
        c[0].metric("Apogee", f"{cmp_.apogee_actual_ft:,.0f} ft" if cmp_.apogee_actual_ft is not None else "—",
                    f"{cmp_.apogee_error_ft:+,.0f} ft ({cmp_.apogee_error_pct:+.0f}%)" if cmp_.apogee_error_ft
                    is not None else None, delta_color="off")
        c[1].metric("Landing miss", f"{cmp_.landing_miss_ft:,.0f} ft" if cmp_.landing_miss_ft is not None else "—")
        c[2].metric("Downwind of prediction", f"{cmp_.downwind_ft:+,.0f} ft" if cmp_.downwind_ft is not None else "—")
        c[3].metric("Crosswind (right +)", f"{cmp_.crosswind_ft:+,.0f} ft" if cmp_.crosswind_ft is not None else "—")
        st.caption("Landing farther downwind than predicted usually means a slower descent than simulated (or more "
                   "wind than forecast); short of the prediction usually means a faster descent or stronger "
                   "weathercocking.")

    with st.expander("Delete this flight"):
        sure = st.checkbox("Yes, delete this flight record permanently", key=f"del_{f.id}")
        if st.button("Delete flight", disabled=not sure, key=f"delbtn_{f.id}"):
            lib.delete_flight(f.id)
            st.rerun()

    _tuning(lib, rocket, flights)
