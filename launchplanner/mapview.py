"""Folium (Leaflet) maps: satellite imagery with the pad, the predicted flight, hazards and wind.

Base layers: Esri World Imagery (satellite, with Esri's attribution) and OpenStreetMap,
plus an optional Esri road-label overlay so roads stay visible on the imagery. Leaflet's
scale bar shows feet and metres.
"""

from __future__ import annotations

import math

import folium
from folium import plugins

from .geo import compass_point
from .sites import HazardDistance, Pad, Site
from .units import m_to_ft, ms_to_mph

ESRI_IMAGERY_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_IMAGERY_ATTR = ("Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, "
                     "Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community")
ESRI_ROADS_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/"
                  "MapServer/tile/{z}/{y}/{x}")
ESRI_ROADS_ATTR = "Road labels &copy; Esri"

STATUS_COLORS = {"pass": "#2e7d32", "warn": "#f9a825", "fail": "#d32f2f", "n/a": "#9e9e9e"}
PHASE_COLORS = ["#ff9800", "#29b6f6", "#ce93d8", "#a5d6a7"]   # first device, second, third...
FREE_FALL_COLOR = "#e0e0e0"


def base_map(lat: float, lon: float, zoom: int = 16) -> folium.Map:
    m = folium.Map(location=[lat, lon], zoom_start=zoom, control_scale=True, tiles=None, max_zoom=20)
    folium.TileLayer(ESRI_IMAGERY_URL, attr=ESRI_IMAGERY_ATTR, name="Satellite (Esri World Imagery)",
                     max_zoom=20, max_native_zoom=19).add_to(m)
    # show=False keeps the satellite layer as the one displayed (Leaflet shows the last base layer added).
    folium.TileLayer("OpenStreetMap", name="Streets (OpenStreetMap)", max_zoom=19, show=False).add_to(m)
    folium.TileLayer(ESRI_ROADS_URL, attr=ESRI_ROADS_ATTR, name="Road labels (Esri)", overlay=True, show=True,
                     max_zoom=20, max_native_zoom=19).add_to(m)
    return m


def _coords(geometry: dict | None):
    """Every (lat, lon) in a GeoJSON geometry, for fitting the map bounds."""
    if not geometry:
        return []
    out = []

    def walk(c):
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            out.append((c[1], c[0]))
        elif isinstance(c, (list, tuple)):
            for x in c:
                walk(x)

    if geometry.get("type") == "GeometryCollection":
        for g in geometry.get("geometries", []):
            out += _coords(g)
    else:
        walk(geometry.get("coordinates"))
    return out


def add_hazards(m: folium.Map, site: Site, distances: list[HazardDistance] | None = None) -> list:
    status = {d.hazard.id: d for d in distances or []}
    points = []
    for h in site.hazards:
        if not h.drawn:
            continue
        d = status.get(h.id)
        color = STATUS_COLORS[d.status if d else "n/a"]
        tip = h.name + (f": {m_to_ft(d.distance_m):,.0f} ft from landing ({d.status})"
                        if d and d.distance_m is not None else "")
        if h.geometry["type"] in ("Point", "MultiPoint"):
            for lat, lon in _coords(h.geometry):
                folium.CircleMarker([lat, lon], radius=7, color=color, fill=True, fill_opacity=0.7,
                                    tooltip=tip).add_to(m)
        else:
            folium.GeoJson(h.to_feature(), tooltip=tip, style_function=lambda _f, c=color: {
                "color": c, "weight": 4, "fillColor": c, "fillOpacity": 0.25}).add_to(m)
        points += _coords(h.geometry)
    return points


def add_wind_arrow(m: folium.Map, lat: float, lon: float, speed_ms: float | None, from_deg: float | None,
                   label_prefix: str = "Surface wind") -> None:
    """An arrow pointing the way the wind blows, with its speed and direction."""
    if speed_ms is None or from_deg is None:
        return
    to_deg = (from_deg + 180.0) % 360.0
    text = f"{label_prefix}: {ms_to_mph(speed_ms):.0f} mph from {compass_point(from_deg)}"
    html = (f'<div style="width:64px;height:64px;transform:rotate({to_deg:.0f}deg);">'
            '<svg width="64" height="64" viewBox="0 0 64 64">'
            '<path d="M32 4 L46 26 L36 26 L36 60 L28 60 L28 26 L18 26 Z" fill="#00bcd4" stroke="white" '
            'stroke-width="2"/></svg></div>'
            f'<div style="width:150px;margin-left:-43px;text-align:center;font:bold 12px sans-serif;'
            f'color:white;text-shadow:0 0 3px black;">{text}</div>')
    folium.Marker([lat, lon], icon=folium.DivIcon(html=html, icon_size=(64, 64), icon_anchor=(32, 32)),
                  tooltip=text).add_to(m)


def _offset(lat: float, lon: float, bearing: float, dist_m: float) -> tuple[float, float]:
    d_n, d_e = dist_m * math.cos(math.radians(bearing)), dist_m * math.sin(math.radians(bearing))
    return lat + d_n / 111_320.0, lon + d_e / (111_320.0 * math.cos(math.radians(lat)))


def plan_map(site: Site, pad: Pad, plan=None, *, show_layer_model: bool = True) -> folium.Map:
    """Map for one planned hour: pad, apogee, descent track by phase, landing, hazards, wind."""
    m = base_map(pad.lat, pad.lon)
    bounds = [(pad.lat, pad.lon)]
    folium.Marker([pad.lat, pad.lon], tooltip=f"Pad: {pad.name}" + (" (placeholder location)" if pad.placeholder
                                                                      else ""),
                  icon=folium.Icon(color="blue", icon="rocket", prefix="fa")).add_to(m)
    bounds += add_hazards(m, site, plan.hazards if plan is not None else None)

    if plan is not None and plan.prediction is not None:
        p = plan.prediction
        frame = site.frame(pad)
        full = p.full
        lat, lon = frame.to_latlon(full.track_east_m, full.track_north_m)
        opened = full.phase_open_altitudes_m
        idx = [sum(1 for a in opened if a >= h - 1e-6) - 1 for h in full.track_alt_m]
        start = 0
        for i in range(1, len(idx) + 1):
            if i == len(idx) or idx[i] != idx[start]:
                seg = list(zip(lat[start:i + 1], lon[start:i + 1]))
                phase = idx[start]
                color = FREE_FALL_COLOR if phase < 0 else PHASE_COLORS[min(phase, len(PHASE_COLORS) - 1)]
                name = "free fall before deployment" if phase < 0 else \
                    (p.phases[phase].name if phase < len(p.phases) else "descent")
                if len(seg) >= 2:
                    folium.PolyLine(seg, color=color, weight=4, opacity=0.95, tooltip=f"Descent under {name}"
                                    if phase >= 0 else name).add_to(m)
                start = i
        bounds += list(zip(lat, lon))
        folium.PolyLine([(pad.lat, pad.lon), (plan.apogee_lat, plan.apogee_lon)], color="white", weight=2,
                        dash_array="6 6", tooltip="Ascent (apogee offset from the OpenRocket calibration)").add_to(m)
        folium.CircleMarker([plan.apogee_lat, plan.apogee_lon], radius=6, color="white", fill=True,
                            fill_color="#ff9800", fill_opacity=1,
                            tooltip=f"Apogee {m_to_ft(p.apogee.altitude_m):,.0f} ft AGL, "
                                    f"{m_to_ft(p.apogee.upwind_offset_m):,.0f} ft upwind").add_to(m)
        dist_ft = m_to_ft(plan.landing_distance_m)
        folium.Marker([plan.landing_lat, plan.landing_lon],
                      tooltip=f"Predicted landing: {dist_ft:,.0f} ft {compass_point(plan.landing_bearing_deg)} "
                              f"of the pad",
                      icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)
        if show_layer_model:
            llat, llon = frame.to_latlon(p.layer.landing_east_m, p.layer.landing_north_m)
            folium.CircleMarker([llat, llon], radius=5, color="#bdbdbd", fill=True, fill_opacity=0.8,
                                tooltip="Layer model (steady descent, no carry) landing").add_to(m)
            bounds.append((llat, llon))
        for d in plan.hazards:
            if d.distance_m is not None and d.closest_lat is not None and not d.inside:
                folium.PolyLine([(plan.landing_lat, plan.landing_lon), (d.closest_lat, d.closest_lon)],
                                color=STATUS_COLORS[d.status], weight=2, dash_array="4 6",
                                tooltip=f"{d.hazard.name}: {m_to_ft(d.distance_m):,.0f} ft").add_to(m)

    if plan is not None:
        c = plan.conditions
        span = max((math.hypot(la - pad.lat, lo - pad.lon) * 111_320.0 for la, lo in bounds), default=0.0)
        if c.surface_wind_from_deg is not None:
            alat, alon = _offset(pad.lat, pad.lon, c.surface_wind_from_deg, max(span * 0.6, 120.0))
            add_wind_arrow(m, alat, alon, c.surface_wind_ms, c.surface_wind_from_deg)
            bounds.append((alat, alon))
    _fit(m, bounds)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def site_map(site: Site, *, draw: bool = True, highlight: str | None = None) -> folium.Map:
    """Map for editing a site: pads, hazards, and drawing tools."""
    pad = site.pads[0] if site.pads else None
    m = base_map(pad.lat if pad else 44.83, pad.lon if pad else -73.15)
    bounds = []
    for p in site.pads:
        folium.Marker([p.lat, p.lon], tooltip=f"Pad: {p.name}" + (" (placeholder)" if p.placeholder else ""),
                      icon=folium.Icon(color="blue", icon="rocket", prefix="fa")).add_to(m)
        bounds.append((p.lat, p.lon))
    for h in site.hazards:
        if not h.drawn:
            continue
        color = "#ff5252" if h.id == highlight else "#ffd740"
        folium.GeoJson(h.to_feature(), tooltip=f"{h.name} ({h.kind})", style_function=lambda _f, c=color: {
            "color": c, "weight": 4, "fillColor": c, "fillOpacity": 0.25},
            marker=folium.CircleMarker(radius=7, color=color, fill=True)).add_to(m)
        bounds += _coords(h.geometry)
    if draw:
        plugins.Draw(export=False, draw_options={"circle": False, "circlemarker": False},
                     edit_options={"edit": False}).add_to(m)
    _fit(m, bounds, min_span_m=400.0)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def flight_map(pad_lat: float, pad_lon: float, predicted: tuple[float, float] | None,
               actual: tuple[float, float] | None) -> folium.Map:
    m = base_map(pad_lat, pad_lon)
    bounds = [(pad_lat, pad_lon)]
    folium.Marker([pad_lat, pad_lon], tooltip="Pad", icon=folium.Icon(color="blue", icon="rocket",
                                                                       prefix="fa")).add_to(m)
    if predicted and predicted[0] is not None:
        folium.Marker(list(predicted), tooltip="Predicted landing",
                      icon=folium.Icon(color="red", icon="flag", prefix="fa")).add_to(m)
        bounds.append(predicted)
    if actual and actual[0] is not None:
        folium.Marker(list(actual), tooltip="Actual landing",
                      icon=folium.Icon(color="green", icon="check", prefix="fa")).add_to(m)
        bounds.append(actual)
        if predicted and predicted[0] is not None:
            folium.PolyLine([predicted, actual], color="white", dash_array="5 5", tooltip="Miss").add_to(m)
    _fit(m, bounds, min_span_m=300.0)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def _fit(m: folium.Map, points: list, min_span_m: float = 250.0) -> None:
    if not points:
        return
    lats, lons = [p[0] for p in points], [p[1] for p in points]
    lat0, lon0 = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
    half_lat = max((max(lats) - min(lats)) / 2, min_span_m / 2 / 111_320.0)
    half_lon = max((max(lons) - min(lons)) / 2, min_span_m / 2 / (111_320.0 * math.cos(math.radians(lat0))))
    m.fit_bounds([[lat0 - half_lat, lon0 - half_lon], [lat0 + half_lat, lon0 + half_lon]], padding=(25, 25))
