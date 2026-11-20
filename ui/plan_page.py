"""Plan a launch: pick the site, rocket and window; get the go/no-go, the map and an hour-by-hour table."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, time as dtime, timedelta, timezone
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from launchplanner.flightlog import prediction_record  # noqa: E402
from launchplanner.geo import compass_point, magnetic_to_true  # noqa: E402
from launchplanner.mapview import plan_map  # noqa: E402
from launchplanner.model.descent import active_phases  # noqa: E402
from launchplanner.planner import best_hour_index, plan_window  # noqa: E402
from launchplanner.units import f_to_c, ft_to_m, m_per_ms_to_ft_per_mph, m_to_ft, mph_to_ms, ms_to_mph  # noqa: E402
from launchplanner.weather import WeatherError, fetch_conditions, manual_conditions, with_observation  # noqa: E402

from . import common  # noqa: E402

MANUAL_SIM = "Manual flight values"


# --- sidebar choices -------------------------------------------------------------------


def _choose_site(settings):
    sites = common.site_store().list()
    if not sites:
        st.error("No sites configured yet. Add one on the Sites page.")
        st.stop()
    by_id = {s.id: s for s in sites}
    ids = list(by_id)
    default = ids.index(settings["default_site"]) if settings["default_site"] in by_id else 0
    site = by_id[st.selectbox("Site", ids, index=default, format_func=lambda i: by_id[i].name, key="plan_site")]
    pad = site.pad(st.selectbox("Pad", [p.name for p in site.pads], key=f"plan_pad_{site.id}"))
    names = [r.name for r in site.rails]
    choice = st.selectbox("Launch rail", names + ["No rail selected"], index=min(1, len(names)),
                          key=f"plan_rail_{site.id}")
    rail = next((r for r in site.rails if r.name == choice), None)
    return site, pad, rail


def _choose_rocket(lib):
    rockets = lib.rockets()
    if not rockets:
        return None
    by_id = {r.id: r for r in rockets}
    rocket = by_id[st.selectbox("Rocket", list(by_id), format_func=lambda i: by_id[i].name, key="plan_rocket")]
    versions = {v.id: v for v in reversed(lib.versions(rocket.id))}
    v = versions[st.selectbox("Version", list(versions), format_func=lambda i: versions[i].label,
                              key=f"plan_version_{rocket.id}")]
    choice = {"rocket": rocket, "version": v, "config_id": None, "sim_name": None, "config_label": "manual entry",
              "ok": True}
    if v.source != "ork":
        return choice
    design = common.design_cached(v.id, common.revision())
    configs = [c for c in design.motor_configs if c.motors]
    if not configs:
        st.warning("This design has no motor configurations with motors loaded.")
        return {**choice, "ok": False}
    with_data = [s for s in design.simulations if s.has_time_series]
    default_cfg = with_data[0].config_id if with_data else (design.default_config() or configs[0]).config_id
    ids = [c.config_id for c in configs]
    config_id = st.selectbox("Motor configuration", ids, index=ids.index(default_cfg) if default_cfg in ids else 0,
                             format_func=lambda i: design.config(i).label, key=f"plan_cfg_{v.id}")
    sims = [s for s in design.simulations_for(config_id) if s.has_flight_data]
    labels = {s.name: f"{s.name} - {m_to_ft(s.summary.max_altitude_m):,.0f} ft"
              + (" (OUT OF DATE)" if s.is_outdated else "") for s in sims
              if s.summary and s.summary.max_altitude_m}
    options = [s.name for s in sims] + ([MANUAL_SIM] if v.manual.get("flight") else [])
    choice.update(config_id=config_id, config_label=design.config(config_id).label)
    if not options:
        st.warning("No saved simulation for this motor configuration. Re-run it in OpenRocket and save, or "
                   "enter flight values on the Rocket library page.")
        return {**choice, "ok": False}
    sim = st.selectbox("Simulation", options, format_func=lambda n: labels.get(n, n), key=f"plan_sim_{v.id}_{config_id}")
    choice["sim_name"] = None if sim == MANUAL_SIM else sim
    return choice


def _window(site, settings):
    tz = ZoneInfo(site.timezone)
    today = datetime.now(tz).date()
    day = st.date_input("Launch date", value=today, min_value=today - timedelta(days=1),
                        max_value=today + timedelta(days=7), key="plan_day")
    start_h, end_h = st.slider("Launch window (local time)", 0, 23,
                               (int(settings["window_start_hour"]), int(settings["window_end_hour"])), key="plan_hours")
    start = datetime.combine(day, dtime(start_h), tz).astimezone(timezone.utc)
    end = datetime.combine(day, dtime(end_h), tz).astimezone(timezone.utc)
    return day, start, end


def _field_inputs(site):
    now = datetime.now(ZoneInfo(site.timezone))
    st.caption("Wind you measure at the field, or anything when the forecast services are down.")
    values = {
        "time": st.time_input("Measured at (local)", value=dtime(now.hour, 0), key="field_time"),
        "wind": st.number_input("Wind (mph)", 0.0, 60.0, 8.0, 0.5, key="field_wind"),
        "dir": st.number_input("Direction the wind is FROM (deg)", 0.0, 359.0, 270.0, 5.0, key="field_dir"),
        "magnetic": st.checkbox(f"Compass (magnetic) reading: correct by {site.magnetic_declination_deg:+.0f} deg",
                                key="field_mag"),
        "gust": st.number_input("Gusts (mph, 0 = none)", 0.0, 80.0, 0.0, 0.5, key="field_gust"),
        "temp_f": st.number_input("Temperature (F)", -20.0, 110.0, 50.0, 1.0, key="field_temp"),
        "sky": st.slider("Sky cover (%)", 0, 100, 10, key="field_sky"),
        "ceiling_ft": st.number_input("Lowest cloud base (ft AGL, 0 = none / unknown)", 0.0, 30000.0, 0.0, 100.0,
                                      key="field_ceiling"),
        "keep": st.checkbox("Blend into the forecast winds aloft (forecast kept above ~1,000 ft)", value=True,
                            key="field_keep"),
    }
    return values


def _field_conditions(v, day, site, bundle):
    t = datetime.combine(day, v["time"], ZoneInfo(site.timezone)).astimezone(timezone.utc)
    direction = magnetic_to_true(v["dir"], site.magnetic_declination_deg) if v["magnetic"] else v["dir"]
    base = None
    if bundle is not None and bundle.hours and v["keep"]:
        nearest = min(bundle.hours, key=lambda h: abs(h.time - t))
        base = nearest if abs(nearest.time - t) <= timedelta(hours=3) else None
    c = manual_conditions(t, mph_to_ms(v["wind"]), direction,
                          gust_ms=mph_to_ms(v["gust"]) if v["gust"] > 0 else None, base=base,
                          keep_forecast_shape=v["keep"], temperature_c=f_to_c(v["temp_f"]),
                          sky_cover_pct=float(v["sky"]),
                          ceiling_m=ft_to_m(v["ceiling_ft"]) if v["ceiling_ft"] > 0 else None)
    if base is None and v["ceiling_ft"] <= 0:
        c.ceiling_m = c.cloud_base_m = None
    return c


# --- forecast ------------------------------------------------------------------------------


def _forecast(site, pad, apogee_m, settings, online: bool):
    key = (site.id, pad.name, round(pad.lat, 5), round(pad.lon, 5), round(site.elevation_m, 1))
    stored = st.session_state.get("forecast")
    if stored and stored["key"] == key and not online:
        return stored
    try:
        bundle = fetch_conditions(common.weather_cache(settings), pad.lat, pad.lon, site.elevation_m, apogee_m,
                                  days=7, offline=not online)
        error = None
    except WeatherError as exc:
        bundle, error = None, str(exc)
    stored = {"key": key, "bundle": bundle, "error": error, "stamp": datetime.now(timezone.utc).isoformat()}
    if bundle is not None or online or not (st.session_state.get("forecast") or {}).get("bundle"):
        st.session_state["forecast"] = stored
    return st.session_state["forecast"]


# --- display pieces ------------------------------------------------------------------------------


def _numbers(plan, selection, site, rail):
    p = plan.prediction
    if p is None:
        st.error(f"Can't predict this flight: {plan.error}")
        return
    atm = plan.conditions.atmosphere(site.elevation_m)
    c1, c2 = st.columns(2)
    c1.metric("Apogee", f"{m_to_ft(p.apogee.altitude_m):,.0f} ft AGL")
    c2.metric("Predicted landing", f"{m_to_ft(plan.landing_distance_m):,.0f} ft {compass_point(plan.landing_bearing_deg)}")
    c1.metric("Descent time", f"{p.full.descent_time_s:.0f} s")
    c2.metric("Ground hit", common.fps(p.full.ground_speed_ms))
    names = [ph for ph, _ in active_phases(p.phases, p.apogee.altitude_m)]
    rates = "; ".join(f"{ph.name}: {common.fps(ph.terminal_velocity_ms(float(atm.density(0.0))))}" for ph in names)
    model = selection.weathercock
    gain = (m_per_ms_to_ft_per_mph(model.k1) if model is not None else
            (m_per_ms_to_ft_per_mph(selection.analysis.weathercock.offset_per_ms) if selection.analysis.weathercock
             else None))
    gap = float(np.hypot(p.layer.landing_east_m - p.landing_east_m, p.layer.landing_north_m - p.landing_north_m))
    lines = [
        f"Apogee drifts **{common.ft(p.apogee.upwind_offset_m)} upwind** (toward "
        f"{compass_point(p.apogee.mean_wind_from_deg)}) in a {ms_to_mph(p.apogee.mean_wind_ms):.0f} mph mean ascent wind"
        + (f", weathercocking {gain:.1f} ft/mph from the sim." if gain is not None else "."),
        f"Steady descent near the ground: {rates}.",
        f"The steady-descent layer model lands **{m_to_ft(gap):,.0f} ft** from the full model (it ignores the "
        "upwind carry after apogee and the speed changes).",
    ]
    if p.rail is not None and p.rail.velocity_ms:
        gust = f", {p.rail.aoa_gust_deg:.0f} deg in gusts" if p.rail.aoa_gust_deg is not None else ""
        aoa = f"; angle of attack {p.rail.aoa_deg:.0f} deg{gust}" if p.rail.aoa_deg is not None else ""
        lines.append(f"Rail exit {common.fps(p.rail.velocity_ms)} off the {rail.name if rail else 'rail'}{aoa}.")
    if p.free_fall_s > 0.05:
        lines.append(f"First deployment {p.free_fall_s:.1f} s after apogee (falls without a chute until then).")
    lines += [f"Note: {n}" for n in p.notes]
    st.markdown("\n".join(f"- {line}" for line in lines))


def _checks_table(plan):
    rows = [{"Status": common.STATUS_BADGE[r.status], "Check": r.name, "Value": r.value, "Details": r.detail,
             "Basis": r.source} for r in plan.gonogo.results]
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "Details": st.column_config.TextColumn(width="large")})


def _hourly_table(plans, best, tz):
    rows = []
    for i, p in enumerate(plans):
        c = p.conditions
        drawn = [d for d in p.hazards if d.distance_m is not None]
        closest = min(drawn, key=lambda d: d.distance_m) if drawn else None
        rail = p.prediction.rail if p.prediction else None
        rows.append({
            "Time": common.hour_label(c.time, tz) + (" ★ best" if i == best else ""),
            "Status": common.OVERALL_BADGE[p.gonogo.overall],
            "Wind": common.wind_text(c.surface_wind_ms, c.surface_wind_from_deg),
            "Gusts": common.mph(c.gust_ms),
            "Sky": f"{c.sky_cover_pct:.0f}%" if c.sky_cover_pct is not None else "—",
            "Precip": f"{c.precip_pct:.0f}%" if c.precip_pct is not None else "—",
            "Cloud base": common.ft(c.cloud_base_m) if c.cloud_base_m is not None else "—",
            "Landing": (f"{m_to_ft(p.landing_distance_m):,.0f} ft {compass_point(p.landing_bearing_deg)}"
                        if p.prediction else "—"),
            "Closest hazard": (f"{closest.hazard.name.split(' (')[0]}: {m_to_ft(closest.distance_m):,.0f} ft"
                               if closest else "not drawn"),
            "Rail AoA": f"{rail.aoa_deg:.0f}°" if rail and rail.aoa_deg is not None else "—",
            "Cautions / no-gos": f"{sum(r.status == 'warn' for r in p.gonogo.results)} / "
                                 f"{sum(r.status == 'fail' for r in p.gonogo.results)}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _profile_chart(c, apogee_m):
    prof = c.wind_profile
    if prof is None:
        st.info("No wind profile for this hour.")
        return
    top = max(apogee_m * 1.15, 300.0)
    h = np.linspace(0.0, top, 240)
    speed, direction = prof.speed_direction_at(h)
    knots = prof.height_agl_m[prof.height_agl_m <= top]
    k_speed, k_dir = prof.speed_direction_at(knots) if len(knots) else ([], [])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    a1.plot(ms_to_mph(speed), m_to_ft(h), color="#0277bd")
    a1.scatter(ms_to_mph(np.asarray(k_speed)), m_to_ft(knots), s=14, color="#0277bd", zorder=3)
    a1.set_xlabel("Wind speed (mph)")
    a1.set_ylabel("Height above pad (ft)")
    a2.plot(direction, m_to_ft(h), color="#ef6c00")
    a2.scatter(k_dir, m_to_ft(knots), s=14, color="#ef6c00", zorder=3)
    a2.set_xlabel("Wind from (deg)")
    a2.set_xlim(0, 360)
    a2.set_xticks([0, 90, 180, 270, 360], ["N", "E", "S", "W", "N"])
    for ax in (a1, a2):
        ax.axhline(m_to_ft(apogee_m), ls="--", color="gray", lw=1)
        ax.grid(alpha=0.3)
    a1.text(0.02, m_to_ft(apogee_m), " apogee", va="bottom", color="gray", transform=a1.get_yaxis_transform())
    fig.suptitle(f"Wind profile ({prof.source})", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _layers_table(result, names):
    rows = []
    for lay in result.layers:
        drift = float(np.hypot(lay.drift_east_m, lay.drift_north_m))
        rows.append({
            "From (ft)": round(m_to_ft(lay.top_m)), "To (ft)": round(m_to_ft(lay.bottom_m)),
            "Under": "free fall" if lay.phase_index < 0 else names[min(lay.phase_index, len(names) - 1)],
            "Time (s)": round(lay.time_s, 2),
            "Descent rate (ft/s)": round(m_to_ft(lay.descent_rate_ms), 1),
            "Drift (ft)": round(m_to_ft(drift), 1),
            "Drift toward": compass_point(float(np.degrees(np.arctan2(lay.drift_east_m, lay.drift_north_m))) % 360)
            if drift > 0.01 else "—",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=300)


# --- page -----------------------------------------------------------------------------------


def render():
    settings = common.app_settings()
    lib = common.library()
    with st.sidebar:
        st.header("Site")
        site, pad, rail = _choose_site(settings)
        st.header("Rocket")
        choice = _choose_rocket(lib)
        st.header("Window")
        day, start, end = _window(site, settings)
        st.header("Weather")
        mode = st.radio("Wind source", ["Forecast", "Field measurement"], horizontal=True, key="plan_wx_mode")
        offline = st.toggle("Offline: use the saved forecast", key="plan_offline")
        fetch = st.button("Fetch forecast", type="primary", width="stretch")
        field = _field_inputs(site) if mode == "Field measurement" else None

    st.title("Plan a launch")
    for warning in site.placeholder_warnings():
        st.warning(warning + " (Sites page).", icon=":material/edit_location_alt:")
    if choice is None:
        st.info("Your rocket library is empty. Import an OpenRocket file on the **Rocket library** page.")
        return
    if not choice["ok"]:
        return
    try:
        selection = common.selection_cached(choice["version"].id, choice["config_id"], choice["sim_name"],
                                            common.revision())
    except ValueError as exc:
        st.warning(str(exc))
        return
    for issue in selection.analysis.issues:
        if issue.severity in ("warning", "error"):
            st.warning(issue.message, icon=":material/report:")

    apogee_m = selection.analysis.apogee_m or 3000.0
    forecast = _forecast(site, pad, apogee_m, settings, online=fetch and not offline)
    bundle = forecast.get("bundle")
    if fetch and forecast.get("error"):
        st.error(forecast["error"])
    if bundle is not None:
        for msg in bundle.messages:
            st.info(msg)
        ages = [f.age_s for f in (bundle.nws_fetched, bundle.openmeteo_fetched) if f is not None]
        if ages:
            st.caption(f"Forecast downloaded {min(ages) / 60:.0f} min ago.")

    if mode == "Field measurement":
        hours = [_field_conditions(field, day, site, bundle)]
    elif bundle is None:
        st.info("No forecast loaded yet. Click **Fetch forecast** in the sidebar, or switch to **Field "
                "measurement** to plan with the wind you measure.")
        return
    else:
        hours = bundle.between(start, end)
        if not hours:
            st.info("The forecast doesn't cover that window (NWS goes out about 7 days). Pick another date or hours.")
            return
        obs = bundle.observation
        if obs is not None and obs.time is not None:
            with st.expander(f"Latest observation: {obs.station_name or obs.station_id}"):
                st.write(f"{common.time_label(obs.time, site.timezone)}: {obs.text or ''}; wind "
                         f"{common.wind_text(obs.wind_ms, obs.wind_from_deg)}"
                         + (f", gusts {common.mph(obs.gust_ms)}" if obs.gust_ms else "")
                         + (f"; ceiling {common.ft(obs.ceiling_m)}" if obs.ceiling_m else "; no ceiling reported"))
                use_obs = st.checkbox("Use this observation for the current hour", key="plan_use_obs")
            if use_obs:
                for i, h in enumerate(hours):
                    if abs(h.time - obs.time) <= timedelta(minutes=45):
                        hours[i] = with_observation(h, obs)

    thresholds = common.thresholds()
    signature = hashlib.sha1(json.dumps([
        choice["version"].id, choice["config_id"], choice["sim_name"], common.revision(), site.to_dict(), pad.name,
        rail.name if rail else None, thresholds, settings["layer_ft"], forecast.get("stamp"), mode,
        {k: str(v) for k, v in (field or {}).items()}, [h.time.isoformat() for h in hours],
        [h.surface_wind_ms for h in hours], [h.sources for h in hours]], default=str).encode()).hexdigest()
    cached = st.session_state.get("plan_cache")
    if cached and cached["sig"] == signature:
        plans = cached["plans"]
    else:
        with st.spinner("Predicting each hour..."):
            plans = plan_window(selection, site, pad, rail, hours, thresholds,
                                layer_m=ft_to_m(float(settings["layer_ft"])))
        st.session_state["plan_cache"] = {"sig": signature, "plans": plans}

    best = best_hour_index(plans)
    if len(plans) > 1:
        labels = [f"{common.hour_label(p.conditions.time, site.timezone)} {common.OVERALL_BADGE[p.gonogo.overall]}"
                  + (" ★" if i == best else "") for i, p in enumerate(plans)]
        idx = st.select_slider("Hour", options=list(range(len(plans))), value=best, format_func=lambda k: labels[k])
    else:
        idx = 0
    plan = plans[idx]
    common.overall_banner(plan.gonogo, f"{common.time_label(plan.conditions.time, site.timezone)} · "
                                       f"{selection.label}")

    left, right = st.columns([3, 2], gap="medium")
    with left:
        st_folium(plan_map(site, pad, plan), height=560, use_container_width=True, returned_objects=[],
                  key="plan_map")
        st.caption("Orange/blue track: descent under each recovery phase. Grey dot: layer model landing. "
                   "Dashed lines: distance to each drawn hazard. Arrow: surface wind.")
    with right:
        _numbers(plan, selection, site, rail)

    st.subheader("Go / no-go checks")
    _checks_table(plan)
    if len(plans) > 1:
        st.subheader("Hour by hour")
        _hourly_table(plans, best, site.timezone)

    if plan.prediction is not None:
        names = [ph.name for ph, _ in active_phases(plan.prediction.phases, plan.prediction.apogee.altitude_m)]
        with st.expander("Wind profile"):
            _profile_chart(plan.conditions, plan.prediction.apogee.altitude_m)
        with st.expander("Descent layer by layer"):
            tab_full, tab_layer = st.tabs(["Full model", "Layer model (your spec)"])
            with tab_full:
                _layers_table(plan.prediction.full, names)
            with tab_layer:
                _layers_table(plan.prediction.layer, names)
        with st.expander("Weather details for this hour"):
            c = plan.conditions
            st.write({
                "sources": " + ".join(c.sources), "surface wind": common.wind_text(c.surface_wind_ms,
                                                                                   c.surface_wind_from_deg),
                "gusts": common.mph(c.gust_ms), "temperature": f"{c.temperature_c:.0f} C" if c.temperature_c is not
                None else "—", "sky cover": c.sky_cover_pct, "precipitation chance": c.precip_pct,
                "ceiling": f"{common.ft(c.ceiling_m)} ({c.ceiling_source})" if c.ceiling_m else "none forecast",
                "lowest cloud": f"{common.ft(c.cloud_base_m)} ({c.cloud_source})" if c.cloud_base_m else "none",
                "visibility": f"{c.visibility_m / 1609.344:.1f} mi" if c.visibility_m else "—",
                "weather": c.weather_text or "—"})

        st.subheader("Save and share")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Save this hour to the flight log", width="stretch"):
                record = prediction_record(plan, selection, site, rail, choice["config_id"])
                lib.log_flight(choice["rocket"].id, choice["version"].id, site_id=site.id,
                               planned_for=plan.conditions.time.isoformat(), config_label=choice["config_label"],
                               sim_name=selection.analysis.sim_name, prediction=record)
                st.success("Saved. After the flight, enter the results on the Flight log page.")
        with col_b:
            if st.button("Create one-page report (PDF + PNG)", width="stretch"):
                from launchplanner.report import build_report
                with st.spinner("Drawing the report (fetching satellite imagery)..."):
                    pdf, png = build_report(plan, selection, site, pad, rail, plans=plans,
                                            tile_cache_dir=common.DATA / "tiles",
                                            user_agent=common.user_agent(settings))
                stamp = common.local(plan.conditions.time, site.timezone).strftime("%Y-%m-%d_%H%M")
                st.session_state["report"] = {"pdf": pdf, "png": png,
                                              "name": f"launch_plan_{choice['rocket'].name}_{stamp}"}
        report = st.session_state.get("report")
        if report:
            d1, d2 = st.columns(2)
            d1.download_button("Download PDF", report["pdf"], file_name=report["name"] + ".pdf",
                               mime="application/pdf", width="stretch")
            d2.download_button("Download PNG", report["png"], file_name=report["name"] + ".png",
                               mime="image/png", width="stretch")
            st.image(report["png"], caption="Report preview")
