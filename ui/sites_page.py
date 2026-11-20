"""Sites: pads, field elevation, waiver, rails, and the hazards you draw on the map or type in."""

from __future__ import annotations

import copy
import json

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from launchplanner.mapview import site_map
from launchplanner.sites import HAZARD_KINDS, Hazard, Pad, Rail, Site, slugify
from launchplanner.units import ft_to_m, m_to_ft

from . import common


def _rev(site_id: str, what: str) -> int:
    return st.session_state.setdefault(f"site_rev_{what}_{site_id}", 0)


def _bump(site_id: str, what: str) -> None:
    st.session_state[f"site_rev_{what}_{site_id}"] = _rev(site_id, what) + 1


def _working(store, site_id: str) -> Site:
    key = f"site_work_{site_id}"
    if key not in st.session_state:
        st.session_state[key] = store.get(site_id)
    return st.session_state[key]


def _new_site(store, sites):
    st.subheader("Add a site")
    with st.form("new_site"):
        name = st.text_input("Site name", placeholder="e.g. NAR section field, Plattsburgh")
        template = st.selectbox("Copy settings from", [s.id for s in sites],
                                format_func=lambda i: next(s.name for s in sites if s.id == i))
        c = st.columns(2)
        lat = c[0].number_input("Pad latitude", value=44.83, format="%.6f")
        lon = c[1].number_input("Pad longitude", value=-73.15, format="%.6f")
        st.caption("Right-click the pad in Google Maps to copy its coordinates. You can move it later.")
        if st.form_submit_button("Create site", type="primary") and name:
            base = copy.deepcopy(next(s for s in sites if s.id == template))
            new_id, n = slugify(name), 2
            while store.path(new_id).exists():
                new_id, n = f"{slugify(name)}-{n}", n + 1
            base.id, base.name, base.description, base.notes = new_id, name, "", ""
            base.pads = [Pad("Pad 1", lat, lon, placeholder=False)]
            base.hazards, base.elevation_placeholder = [], True
            store.save(base)
            st.session_state["sites_pick_next"] = new_id
            st.rerun()


def _general(site: Site) -> None:
    sid = site.id
    c = st.columns(3)
    site.name = c[0].text_input("Name", site.name, key=f"s_name_{sid}")
    site.timezone = c[1].text_input("Time zone", site.timezone, key=f"s_tz_{sid}")
    site.magnetic_declination_deg = c[2].number_input("Magnetic declination (deg, east +)",
                                                      value=float(site.magnetic_declination_deg), step=0.5,
                                                      key=f"s_decl_{sid}", help="Northern Vermont is about -14 (14 W).")
    c = st.columns(4)
    site.elevation_m = ft_to_m(c[0].number_input("Field elevation (ft MSL)", value=round(m_to_ft(site.elevation_m), 1),
                                                 step=5.0, key=f"s_elev_{sid}"))
    site.elevation_placeholder = c[1].checkbox("Elevation is a placeholder", site.elevation_placeholder,
                                               key=f"s_elevph_{sid}")
    site.waiver_ceiling_m = ft_to_m(c[2].number_input("Waiver ceiling (ft)",
                                                      value=float(round(m_to_ft(site.waiver_ceiling_m))),
                                                      step=500.0, key=f"s_waiver_{sid}"))
    site.waiver_reference = c[3].selectbox("Measured", ["AGL", "MSL"],
                                           index=0 if site.waiver_reference == "AGL" else 1, key=f"s_ref_{sid}")
    site.description = st.text_input("Description", site.description, key=f"s_desc_{sid}")


def _tables(site: Site) -> None:
    sid = site.id
    left, right = st.columns(2)
    with left:
        st.markdown("**Pads**")
        pads = st.data_editor(pd.DataFrame([{"Name": p.name, "Latitude": p.lat, "Longitude": p.lon,
                                             "Placeholder": p.placeholder} for p in site.pads]),
                              num_rows="dynamic", hide_index=True, key=f"pads_{sid}_{_rev(sid, 'pads')}",
                              column_config={"Latitude": st.column_config.NumberColumn(format="%.6f"),
                                             "Longitude": st.column_config.NumberColumn(format="%.6f")})
        site.pads = [Pad(str(r["Name"]), float(r["Latitude"]), float(r["Longitude"]), bool(r["Placeholder"]))
                     for _, r in pads.iterrows() if r["Name"] and pd.notna(r["Latitude"]) and pd.notna(r["Longitude"])]
    with right:
        st.markdown("**Launch rails**")
        rails = st.data_editor(pd.DataFrame([{"Name": r.name, "Length (ft)": round(m_to_ft(r.length_m), 2)}
                                             for r in site.rails]),
                               num_rows="dynamic", hide_index=True, key=f"rails_{sid}_{_rev(sid, 'rails')}")
        site.rails = [Rail(str(r["Name"]), ft_to_m(float(r["Length (ft)"]))) for _, r in rails.iterrows()
                      if r["Name"] and pd.notna(r["Length (ft)"])]
        site.rails_placeholder = st.checkbox("Rail lengths are placeholders", site.rails_placeholder,
                                             key=f"s_railph_{sid}")
    st.markdown("**Hazards** (distances are checked against the predicted landing point)")
    geometries = {h.id: h.geometry for h in site.hazards}
    table = st.data_editor(
        pd.DataFrame([{"ID": h.id, "Name": h.name, "Kind": h.kind, "Caution within (ft)": round(m_to_ft(h.warn_m)),
                       "No-go within (ft)": round(m_to_ft(h.fail_m)), "Drawn": h.drawn, "Notes": h.notes}
                      for h in site.hazards]),
        num_rows="dynamic", hide_index=True, key=f"hazards_{sid}_{_rev(sid, 'hazards')}", disabled=["Drawn"],
        column_config={"Kind": st.column_config.SelectboxColumn(options=list(HAZARD_KINDS)),
                       "Notes": st.column_config.TextColumn(width="large")})
    hazards = []
    for _, r in table.iterrows():
        if not r["Name"]:
            continue
        kind = r["Kind"] if r["Kind"] in HAZARD_KINDS else "other"
        hid = str(r["ID"]) if r["ID"] and pd.notna(r["ID"]) else slugify(str(r["Name"]))
        warn = r["Caution within (ft)"] if pd.notna(r["Caution within (ft)"]) else HAZARD_KINDS[kind]["warn_ft"]
        fail = r["No-go within (ft)"] if pd.notna(r["No-go within (ft)"]) else HAZARD_KINDS[kind]["fail_ft"]
        hazards.append(Hazard(hid, str(r["Name"]), kind, geometries.get(hid), ft_to_m(float(warn)),
                              ft_to_m(float(fail)), str(r["Notes"]) if pd.notna(r["Notes"]) else ""))
    site.hazards = hazards


def _parse_coords(text: str) -> list[list[float]]:
    pts = []
    for line in text.strip().splitlines():
        parts = [p for p in line.replace(";", ",").replace("\t", ",").split(",") if p.strip()]
        if len(parts) >= 2:
            lat, lon = float(parts[0]), float(parts[1])
            pts.append([lon, lat])   # GeoJSON order is lon, lat
    return pts


def _map_tools(site: Site) -> None:
    sid = site.id
    left, right = st.columns([3, 2], gap="medium")
    ids = [h.id for h in site.hazards]
    with right:
        st.markdown("**Shape a hazard**")
        if not ids:
            st.info("Add a hazard row in the table above first.")
            target = None
        else:
            target = st.selectbox("Hazard", ids, key=f"s_target_{sid}",
                                  format_func=lambda i: next(h.name for h in site.hazards if h.id == i))
    with left:
        out = st_folium(site_map(site, draw=True, highlight=target), height=540, use_container_width=True,
                        returned_objects=["last_active_drawing", "last_clicked"], key=f"site_map_{sid}")
        st.caption("Draw with the tools on the left edge of the map: a line for a road or shoreline, an area for "
                   "the lake, trees or a building, a marker for a single point.")
    drawing = (out or {}).get("last_active_drawing")
    clicked = (out or {}).get("last_clicked")
    with right:
        hazard = next((h for h in site.hazards if h.id == target), None)
        if hazard is not None:
            geometry = drawing.get("geometry") if drawing else None
            if st.button("Use the shape I just drew", disabled=geometry is None, width="stretch"):
                hazard.geometry = geometry
                _bump(sid, "hazards")
                st.rerun()
            if st.button("Clear this hazard's shape", disabled=not hazard.drawn, width="stretch"):
                hazard.geometry = None
                _bump(sid, "hazards")
                st.rerun()
            with st.popover("Type coordinates instead", width="stretch"):
                kind = st.radio("Shape", ["Line", "Area", "Point"], horizontal=True, key=f"s_shape_{sid}")
                text = st.text_area("One 'latitude, longitude' per line", key=f"s_coords_{sid}",
                                    placeholder="44.83120, -73.15210\n44.83480, -73.15330")
                if st.button("Set shape from coordinates", key=f"s_setc_{sid}"):
                    pts = _parse_coords(text)
                    needed = {"Line": 2, "Area": 3, "Point": 1}[kind]
                    if len(pts) < needed:
                        st.error(f"A {kind.lower()} needs at least {needed} point(s).")
                    else:
                        hazard.geometry = ({"type": "Point", "coordinates": pts[0]} if kind == "Point" else
                                           {"type": "LineString", "coordinates": pts} if kind == "Line" else
                                           {"type": "Polygon", "coordinates": [pts + [pts[0]]]})
                        _bump(sid, "hazards")
                        st.rerun()
        st.markdown("**Move a pad**")
        if site.pads:
            pad_name = st.selectbox("Pad", [p.name for p in site.pads], key=f"s_padmove_{sid}")
            if clicked:
                st.caption(f"Last map click: {clicked['lat']:.6f}, {clicked['lng']:.6f}")
            if st.button("Move the pad to my last map click", disabled=not clicked, width="stretch"):
                for p in site.pads:
                    if p.name == pad_name:
                        p.lat, p.lon, p.placeholder = clicked["lat"], clicked["lng"], False
                _bump(sid, "pads")
                st.rerun()


def render():
    st.title("Sites")
    store = common.site_store()
    sites = store.list()
    if "sites_pick_next" in st.session_state:
        st.session_state["sites_pick"] = st.session_state.pop("sites_pick_next")
    by_id = {s.id: s for s in sites}
    options = list(by_id) + ["__new__"]
    site_id = st.selectbox("Site", options, key="sites_pick",
                           format_func=lambda i: "+ Add a new site" if i == "__new__" else by_id[i].name)
    if site_id == "__new__":
        _new_site(store, sites)
        return
    site = _working(store, site_id)
    st.caption(f"Stored in `config/sites/{site.id}.json`. Changes apply when you press Save.")
    for warning in site.placeholder_warnings():
        st.warning(warning, icon=":material/edit_location_alt:")
    _general(site)
    _tables(site)
    _map_tools(site)

    st.divider()
    c = st.columns(4)
    if c[0].button("Save site", type="primary", width="stretch"):
        if not site.pads:
            st.error("A site needs at least one pad.")
        else:
            store.save(site)
            st.session_state.pop("plan_cache", None)
            st.session_state.pop("forecast", None)
            st.success("Saved.")
    if c[1].button("Discard unsaved changes", width="stretch"):
        st.session_state.pop(f"site_work_{site_id}", None)
        for what in ("pads", "rails", "hazards"):
            _bump(site_id, what)
        st.rerun()
    c[2].download_button("Export hazards (GeoJSON)", json.dumps(site.to_dict()["hazards"], indent=2),
                         file_name=f"{site.id}_hazards.geojson", mime="application/geo+json", width="stretch")
    with c[3].popover("Import hazards (GeoJSON)", width="stretch"):
        up = st.file_uploader("GeoJSON FeatureCollection", type=["geojson", "json"], key=f"s_import_{site_id}")
        if up is not None and st.button("Add these hazards", key=f"s_importbtn_{site_id}"):
            try:
                features = json.loads(up.getvalue()).get("features", [])
            except ValueError:
                st.error("That file isn't valid GeoJSON.")
                features = []
            existing = {h.id: h for h in site.hazards}
            for i, feature in enumerate(features):
                h = Hazard.from_feature(feature, f"imported-{i + 1}")
                existing[h.id] = h
            site.hazards = list(existing.values())
            _bump(site_id, "hazards")
            st.rerun()
