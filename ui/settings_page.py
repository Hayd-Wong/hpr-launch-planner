"""Settings: go/no-go thresholds, weather options, saved data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from launchplanner.checks import THRESHOLDS, default_thresholds, save_thresholds
from launchplanner.weather import HttpCache

from . import common


def render():
    st.title("Settings")

    st.subheader("Go / no-go thresholds")
    st.caption("Defaults cite their basis. Those marked 'planning default' or 'rule of thumb' are judgment calls: "
               "set them to your own and your club's standards.")
    values = common.thresholds()
    table = pd.DataFrame([{"key": t.key, "Threshold": t.label, "Value": values[t.key], "Unit": t.unit,
                           "Default": t.default, "Basis": t.source} for t in THRESHOLDS])
    edited = st.data_editor(table, hide_index=True, key="thresholds_editor",
                            disabled=["Threshold", "Unit", "Default", "Basis"],
                            column_config={"key": None, "Basis": st.column_config.TextColumn(width="large")})
    c = st.columns(2)
    if c[0].button("Save thresholds", type="primary", width="stretch"):
        save_thresholds(common.CHECKS_CONFIG, {k: float(v) for k, v in zip(edited["key"], edited["Value"])})
        st.session_state.pop("plan_cache", None)
        st.success("Saved. The Plan page uses them right away.")
    if c[1].button("Reset all to defaults", width="stretch"):
        save_thresholds(common.CHECKS_CONFIG, default_thresholds())
        st.session_state.pop("plan_cache", None)
        st.session_state.pop("thresholds_editor", None)
        st.rerun()

    st.subheader("App")
    settings = common.app_settings()
    sites = common.site_store().list()
    with st.form("app_settings"):
        contact = st.text_input(
            "Your contact for the weather services (optional)", value=settings["nws_contact"],
            help="NWS asks API users to identify themselves with an email or website. It's added to the "
                 "User-Agent header only if you enter it here, and sent only to the weather services.")
        c = st.columns(3)
        minutes = c[0].number_input("Reuse a downloaded forecast for (minutes)", 1, 240, int(settings["cache_minutes"]))
        layer = c[1].number_input("Layer thickness for the layer model (ft)", 5, 500, int(settings["layer_ft"]))
        ids = [s.id for s in sites]
        default_site = c[2].selectbox("Default site", ids, index=ids.index(settings["default_site"])
                                      if settings["default_site"] in ids else 0,
                                      format_func=lambda i: next(s.name for s in sites if s.id == i))
        start_h, end_h = st.slider("Default launch window (local time)", 0, 23,
                                   (int(settings["window_start_hour"]), int(settings["window_end_hour"])))
        if st.form_submit_button("Save settings", type="primary"):
            common.save_app_settings({"nws_contact": contact.strip(), "cache_minutes": minutes, "layer_ft": layer,
                                      "default_site": default_site, "window_start_hour": start_h,
                                      "window_end_hour": end_h})
            st.session_state.pop("plan_cache", None)
            st.success("Saved.")
            settings = common.app_settings()
    st.caption(f"User-Agent sent to the weather services: `{common.user_agent(settings)}`")

    st.subheader("Saved forecasts")
    cache_dir = common.DATA / "cache"
    n = len(list(cache_dir.glob("*.json"))) if cache_dir.exists() else 0
    st.write(f"{n} saved responses in `data/cache/`. These let the Plan page work offline at the field.")
    if st.button("Delete saved forecasts", disabled=n == 0):
        HttpCache(cache_dir).clear()
        st.session_state.pop("forecast", None)
        st.rerun()

    st.subheader("Where your data lives")
    st.markdown(
        "- Rocket library and flight log: `data/library.sqlite`, original files in `data/rockets/`\n"
        "- Sites and hazards: `config/sites/*.json` (edit on the Sites page or by hand)\n"
        "- Thresholds: `config/checks.json` · App settings: `config/app.json`\n"
        "- Back up the `data/` and `config/` folders to keep everything.")
