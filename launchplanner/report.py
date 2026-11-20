"""One-page launch plan (US Letter, PDF + PNG) to attach to a Design Safety Committee checklist.

Drawn with matplotlib. It holds the header and disclaimer, the GO / CAUTION / NO-GO call
with its reasons, the rocket and flight numbers, and the weather used. It also has a
satellite map (pad, apogee, descent track, landing, hazards, wind arrow, scale bar,
north arrow, imagery credit), the go/no-go checks, the launch window, and signature lines.
"""

from __future__ import annotations

import io
import math
import textwrap
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from . import DISCLAIMER, __version__  # noqa: E402
from .geo import compass_point  # noqa: E402
from .model.descent import active_phases  # noqa: E402
from .tiles import ATTRIBUTION, fetch_static_map  # noqa: E402
from .units import m_per_ms_to_ft_per_mph, m_to_ft, m_to_in, ms_to_fps, ms_to_mph  # noqa: E402
from .weather.cache import DEFAULT_USER_AGENT  # noqa: E402

STATUS_FILL = {"GO": "#2e7d32", "CAUTION": "#c79100", "NO-GO": "#c62828"}
CHECK_COLOR = {"pass": "#2e7d32", "warn": "#a67c00", "fail": "#c62828", "n/a": "#757575"}
CHECK_TEXT = {"pass": "PASS", "warn": "WARN", "fail": "FAIL", "n/a": "N/A"}
HAZARD_COLOR = {"pass": "#66bb6a", "warn": "#ffca28", "fail": "#ef5350", "n/a": "#bdbdbd"}
PHASE_COLORS = ["#ff9800", "#29b6f6", "#ce93d8", "#a5d6a7"]
NICE_FT = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000]


def _hour(t: datetime) -> str:
    """'2 PM' on every OS (strftime's "%-I" doesn't exist on Windows)."""
    return f"{t.hour % 12 or 12} {t:%p}"


def build_report(plan, selection, site, pad, rail, *, plans=None, tile_cache_dir=None,
                 user_agent: str = DEFAULT_USER_AGENT, offline: bool = False, session=None) -> tuple[bytes, bytes]:
    """Return (PDF bytes, PNG bytes)."""
    fig = render_figure(plan, selection, site, pad, rail, plans=plans, tile_cache_dir=tile_cache_dir,
                        user_agent=user_agent, offline=offline, session=session)
    pdf, png = io.BytesIO(), io.BytesIO()
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=150)
    plt.close(fig)
    return pdf.getvalue(), png.getvalue()


def _lines(fig, x, y, title, rows, width=58, size=7.2):
    """A titled block of 'label: value' lines; returns the y below it."""
    fig.text(x, y, title, fontsize=9, weight="bold")
    y -= 0.016
    for label, value in rows:
        wrapped = textwrap.wrap(f"{value}", width) or [""]
        fig.text(x, y, f"{label}:", fontsize=size, color="#424242")
        for i, part in enumerate(wrapped):
            fig.text(x + 0.115, y - i * 0.0115, part, fontsize=size)
        y -= 0.0115 * max(1, len(wrapped)) + 0.002
    return y - 0.008


def _rocket_rows(selection, rail):
    d, a = selection.design, selection.analysis
    cfg = d.config(a.config_id)
    rows = [("Rocket", d.name)]
    size = []
    if d.reference_diameter_m:
        size.append(f"{m_to_in(d.reference_diameter_m):.2f} in dia")
    if d.overall_length_m:
        size.append(f"{m_to_in(d.overall_length_m):.1f} in long")
    if size:
        rows.append(("Airframe", ", ".join(size)))
    if cfg is not None:
        rows.append(("Motor", f"{cfg.label}: " + ", ".join(m.full_label for m in cfg.motors)))
    for dev in d.recovery_devices:
        if dev.stage_index != 0:
            continue
        size = f"{m_to_in(dev.diameter_m):.0f} in" if dev.diameter_m else dev.kind
        cd = f"Cd {dev.cd:g}" if dev.cd is not None else "Cd auto"
        rows.append((dev.name, f"{size} {dev.kind}, {cd}, {dev.deploy_for(a.config_id).describe()}"))
    rows.append(("Simulation", f"{a.sim_name} ({d.openrocket_version or d.file_format})"))
    t = selection.tuning
    if (t.descent_rate_factor, t.weathercock_factor) != (1.0, 1.0):
        rows.append(("Tuning", f"descent rate x{t.descent_rate_factor:.2f}, weathercocking x{t.weathercock_factor:.2f}"))
    return rows


def _flight_rows(plan, selection, site, rail):
    p, a = plan.prediction, selection.analysis
    if p is None:
        return [("Prediction", f"not available: {plan.error}")]
    atm = plan.conditions.atmosphere(site.elevation_m)
    rows = [("Apogee", f"{m_to_ft(p.apogee.altitude_m):,.0f} ft AGL (waiver {m_to_ft(site.waiver_ceiling_agl_m()):,.0f} "
                       "ft AGL)")]
    gain = (m_per_ms_to_ft_per_mph(selection.weathercock.k1) if selection.weathercock is not None else
            m_per_ms_to_ft_per_mph(a.weathercock.offset_per_ms) if a.weathercock is not None else None)
    rows.append(("Apogee offset", f"{m_to_ft(p.apogee.upwind_offset_m):,.0f} ft upwind (toward "
                                  f"{compass_point(p.apogee.mean_wind_from_deg)})"
                 + (f", {gain:.1f} ft/mph from the sim" if gain is not None else "")))
    if p.rail is not None and p.rail.velocity_ms:
        aoa = f", AoA {p.rail.aoa_deg:.0f} deg" if p.rail.aoa_deg is not None else ""
        gust = f" ({p.rail.aoa_gust_deg:.0f} in gusts)" if p.rail.aoa_gust_deg is not None else ""
        rows.append(("Rail exit", f"{ms_to_fps(p.rail.velocity_ms):.0f} ft/s off {rail.name if rail else 'rail'}"
                                  f"{aoa}{gust}"))
    if a.stability_rail_exit_cal is not None:
        pct = f" / {a.stability_rail_exit_pct:.1f}% of length" if a.stability_rail_exit_pct is not None else ""
        rows.append(("Stability", f"{a.stability_rail_exit_cal:.2f} cal at rail exit{pct}"))
    if a.motor_plugged:
        rows.append(("Motor ejection", "plugged"))
    elif a.ejection_after_apogee_s is not None:
        speed = f" at {ms_to_fps(a.ejection_velocity_ms):.0f} ft/s" if a.ejection_velocity_ms is not None else ""
        rows.append(("Motor ejection", f"{a.ejection_after_apogee_s:+.1f} s from apogee{speed} "
                                       f"({'deploys recovery' if a.motor_ejection_primary else 'backup'})"))
    phases = [ph for ph, _ in active_phases(p.phases, p.apogee.altitude_m)]
    rates = "; ".join(f"{ph.name} {ms_to_fps(ph.terminal_velocity_ms(float(atm.density(0.0)))):.0f} ft/s"
                      for ph in phases)
    rows.append(("Descent", f"{p.full.descent_time_s:.0f} s; {rates}"))
    rows.append(("Ground hit", f"{ms_to_fps(p.full.ground_speed_ms):.0f} ft/s"))
    rows.append(("Landing", f"{m_to_ft(plan.landing_distance_m):,.0f} ft {compass_point(plan.landing_bearing_deg)} of "
                            f"the pad ({plan.landing_lat:.5f}, {plan.landing_lon:.5f})"))
    gap = math.hypot(p.layer.landing_east_m - p.landing_east_m, p.layer.landing_north_m - p.landing_north_m)
    rows.append(("Layer model", f"lands {m_to_ft(gap):,.0f} ft from the full model (steady descent, no carry)"))
    return rows


def _weather_rows(c):
    rows = [("Sources", " + ".join(c.sources) or "—")]
    if c.surface_wind_ms is not None:
        wind = f"{ms_to_mph(c.surface_wind_ms):.0f} mph"
        if c.surface_wind_from_deg is not None:
            wind += f" from {compass_point(c.surface_wind_from_deg)} ({c.surface_wind_from_deg:.0f} deg true)"
        if c.gust_ms is not None:
            wind += f", gusts {ms_to_mph(c.gust_ms):.0f} mph"
        rows.append(("Surface wind", wind))
    sky = []
    if c.sky_cover_pct is not None:
        sky.append(f"{c.sky_cover_pct:.0f}% cover")
    sky.append(f"ceiling {m_to_ft(c.ceiling_m):,.0f} ft ({c.ceiling_source})" if c.ceiling_m is not None
               else "no ceiling forecast")
    rows.append(("Sky", ", ".join(sky)))
    other = []
    if c.precip_pct is not None:
        other.append(f"{c.precip_pct:.0f}% precip")
    if c.temperature_c is not None:
        other.append(f"{c.temperature_c * 9 / 5 + 32:.0f} F")
    if c.visibility_m is not None:
        other.append(f"visibility {c.visibility_m / 1609.344:.0f} mi")
    if c.thunder:
        other.append("THUNDER")
    if other:
        rows.append(("Other", ", ".join(other)))
    return rows


def _map_bounds(plan, site, pad):
    pts = [(pad.lat, pad.lon)]
    p = plan.prediction
    if p is not None:
        frame = site.frame(pad)
        lat, lon = frame.to_latlon(p.full.track_east_m, p.full.track_north_m)
        pts += list(zip(lat, lon)) + [(plan.apogee_lat, plan.apogee_lon), (plan.landing_lat, plan.landing_lon)]
        pts.append(frame.to_latlon(p.layer.landing_east_m, p.layer.landing_north_m))
    reach = max(max(math.hypot((la - pad.lat) * 111_320.0, (lo - pad.lon) * 111_320.0 * math.cos(math.radians(pad.lat)))
                    for la, lo in pts), 150.0)
    for h in site.hazards:
        for la, lo in _hazard_coords(h.geometry):
            if math.hypot((la - pad.lat) * 111_320.0, (lo - pad.lon) * 111_320.0 * math.cos(math.radians(pad.lat))) \
                    < 2.5 * reach:
                pts.append((la, lo))
    lats, lons = [x[0] for x in pts], [x[1] for x in pts]
    half_lat = max((max(lats) - min(lats)) * 0.62, 150.0 / 111_320.0)
    half_lon = max((max(lons) - min(lons)) * 0.62, 150.0 / (111_320.0 * math.cos(math.radians(pad.lat))))
    clat, clon = (max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2
    return clat - half_lat, clon - half_lon, clat + half_lat, clon + half_lon


def _hazard_coords(geometry):
    out = []

    def walk(c):
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            out.append((c[1], c[0]))
        elif isinstance(c, (list, tuple)):
            for x in c:
                walk(x)

    if geometry:
        walk(geometry.get("coordinates"))
    return out


def _draw_map(fig, rect, plan, site, pad, tile_cache_dir, user_agent, offline, session):
    ax = fig.add_axes(rect)
    w_px, h_px = 820, 900
    smap = fetch_static_map(*_map_bounds(plan, site, pad), width_px=w_px, height_px=h_px, cache_dir=tile_cache_dir,
                            user_agent=user_agent, session=session, offline=offline)
    if smap.image is not None:
        ax.imshow(smap.image, extent=(0, w_px, h_px, 0))
    else:
        ax.add_patch(Rectangle((0, 0), w_px, h_px, color="#e0e0e0"))
        ax.text(w_px / 2, h_px / 2, smap.note, ha="center", va="center", fontsize=8, color="#616161")
    ax.set_xlim(0, w_px)
    ax.set_ylim(h_px, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    status = {d.hazard.id: d.status for d in plan.hazards}
    for h in site.hazards:
        if not h.drawn:
            continue
        color = HAZARD_COLOR[status.get(h.id, "n/a")]
        geom = h.geometry
        rings = {"LineString": [geom["coordinates"]], "MultiLineString": geom["coordinates"]}.get(geom["type"])
        if rings is not None:
            for line in rings:
                xy = [smap.to_px(la, lo) for lo, la, *_ in line]
                ax.plot([x for x, _ in xy], [y for _, y in xy], color=color, lw=2.5)
        elif geom["type"] in ("Polygon", "MultiPolygon"):
            polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
            for poly in polys:
                xy = [smap.to_px(la, lo) for lo, la, *_ in poly[0]]
                ax.add_patch(MplPolygon(xy, closed=True, facecolor=color, edgecolor=color, alpha=0.35, lw=2))
        else:
            for la, lo in _hazard_coords(geom):
                x, y = smap.to_px(la, lo)
                ax.plot(x, y, "o", color=color, ms=6, mec="black")

    px, py = smap.to_px(pad.lat, pad.lon)
    p = plan.prediction
    if p is not None:
        frame = site.frame(pad)
        lat, lon = frame.to_latlon(p.full.track_east_m, p.full.track_north_m)
        xy = [smap.to_px(la, lo) for la, lo in zip(lat, lon)]
        opened = p.full.phase_open_altitudes_m
        idx = [sum(1 for a in opened if a >= h - 1e-6) - 1 for h in p.full.track_alt_m]
        start = 0
        for i in range(1, len(xy) + 1):          # one line per recovery phase
            if i == len(xy) or idx[i] != idx[start]:
                phase = idx[start]
                color = "#e0e0e0" if phase < 0 else PHASE_COLORS[min(phase, len(PHASE_COLORS) - 1)]
                seg = xy[start:i + 1]
                ax.plot([x for x, _ in seg], [y for _, y in seg], color=color, lw=2.2)
                start = i
        ax_, ay_ = smap.to_px(plan.apogee_lat, plan.apogee_lon)
        ax.plot([px, ax_], [py, ay_], color="white", lw=1, ls="--")
        ax.plot(ax_, ay_, "o", color="#ff9800", mec="white", ms=7)
        lx, ly = smap.to_px(*frame.to_latlon(p.layer.landing_east_m, p.layer.landing_north_m))
        ax.plot(lx, ly, "o", color="#bdbdbd", mec="black", ms=5)
        tx, ty = smap.to_px(plan.landing_lat, plan.landing_lon)
        ax.plot(tx, ty, "*", color="#e53935", mec="white", ms=15)

        def label(text, x, y, away_x, away_y, bold=False):
            """Put a label on the side away from (away_x, away_y) so labels don't sit on each other."""
            dx = 10 if x >= away_x else -10
            dy = -10 if y <= away_y else 14
            ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color="white", fontsize=7,
                        weight="bold" if bold else "normal", ha="left" if dx > 0 else "right",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.35, lw=0))

        label("landing", tx, ty, px, py, bold=True)
        label("apogee", ax_, ay_, tx, ty)
    ax.plot(px, py, "^", color="#1e88e5", mec="white", ms=10)
    ax.annotate("pad", (px, py), xytext=(0, -16), textcoords="offset points", color="white", fontsize=7,
                weight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.35, lw=0))

    c = plan.conditions
    if c.surface_wind_from_deg is not None and c.surface_wind_ms is not None:
        to = math.radians((c.surface_wind_from_deg + 180.0) % 360.0)
        cx, cy, length = 95, 95, 120
        dx, dy = length * math.sin(to), -length * math.cos(to)
        ax.annotate("", xy=(cx + dx / 2, cy + dy / 2), xytext=(cx - dx / 2, cy - dy / 2),
                    arrowprops=dict(arrowstyle="simple,head_width=1.2,head_length=1.2,tail_width=0.45",
                                    color="#00bcd4", ec="white", lw=1, mutation_scale=16))
        ax.text(cx, cy + 75, f"wind {ms_to_mph(c.surface_wind_ms):.0f} mph\nfrom {compass_point(c.surface_wind_from_deg)}",
                ha="center", va="top", color="white", fontsize=7, weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.35, lw=0))
    ax.annotate("N", xy=(w_px - 45, 30), xytext=(w_px - 45, 95), ha="center", color="white", fontsize=10,
                weight="bold", arrowprops=dict(arrowstyle="-|>", color="white", lw=2))
    mpp = smap.meters_per_px
    target_ft = m_to_ft(0.25 * w_px * mpp)
    bar_ft = min(NICE_FT, key=lambda v: abs(v - target_ft))
    bar_px = bar_ft * 0.3048 / mpp
    x0, y0 = 30, h_px - 40
    ax.add_patch(Rectangle((x0, y0 - 8), bar_px, 8, facecolor="white", edgecolor="black"))
    ax.text(x0 + bar_px / 2, y0 - 14, f"{bar_ft:,} ft", ha="center", va="bottom", color="white", fontsize=7,
            weight="bold")
    note = f" {smap.note}." if smap.note and smap.image is not None else ""
    fig.text(rect[0], rect[1] - 0.012, textwrap.fill(ATTRIBUTION + "." + note, 95), fontsize=4.6, color="#616161",
             va="top")


def _checks(fig, rect, results):
    ax = fig.add_axes(rect)
    ax.axis("off")
    rows = []
    for r in results:
        detail = textwrap.wrap(r.detail, 92)[:2] or [""]
        rows.append((r, detail))
    lines = sum(len(d) for _, d in rows) + 1
    dy = min(1.0 / (lines + 1), 0.045)
    y = 1.0
    for x, head in ((0.0, "Status"), (0.06, "Check"), (0.335, "Value"), (0.47, "Details")):
        ax.text(x, y, head, fontsize=6.8, weight="bold", va="top", transform=ax.transAxes)
    y -= dy
    for r, detail in rows:
        if y - dy * len(detail) < -0.02:
            ax.text(0.0, y, f"... {len(rows)} checks in total; see the app for the rest.", fontsize=6,
                    va="top", transform=ax.transAxes)
            break
        ax.text(0.0, y, CHECK_TEXT[r.status], fontsize=6.3, weight="bold", color=CHECK_COLOR[r.status], va="top",
                transform=ax.transAxes)
        ax.text(0.06, y, textwrap.shorten(r.name, 44, placeholder="..."), fontsize=6.2, va="top",
                transform=ax.transAxes)
        ax.text(0.335, y, textwrap.shorten(r.value, 19, placeholder="..."), fontsize=6.2, va="top",
                transform=ax.transAxes)
        for i, part in enumerate(detail):
            ax.text(0.47, y - i * dy, part, fontsize=6.1, va="top", color="#212121", transform=ax.transAxes)
        y -= dy * len(detail)


def render_figure(plan, selection, site, pad, rail, *, plans=None, tile_cache_dir=None,
                  user_agent: str = DEFAULT_USER_AGENT, offline: bool = False, session=None):
    fig = plt.figure(figsize=(8.5, 11))
    tz = ZoneInfo(site.timezone)
    when = plan.conditions.time.astimezone(tz)
    overall = plan.gonogo.overall

    fig.text(0.04, 0.966, f"Launch plan: {selection.design.name}", fontsize=16, weight="bold")
    fig.text(0.04, 0.948, f"{site.name} · pad '{pad.name}' · {when:%a %b %d, %Y %I:%M %p %Z}", fontsize=8.5)
    fig.text(0.04, 0.934, f"Prepared {datetime.now(tz):%Y-%m-%d %H:%M} with HPR Launch Planner {__version__}",
             fontsize=6.5, color="#616161")
    fig.text(0.04, 0.922, textwrap.fill(DISCLAIMER, 150), fontsize=6.6, color="#b71c1c", style="italic", va="top")

    banner = fig.add_axes([0.04, 0.825, 0.92, 0.075])
    banner.axis("off")
    banner.add_patch(Rectangle((0, 0), 1, 1, transform=banner.transAxes, color=STATUS_FILL[overall], alpha=0.14))
    banner.text(0.012, 0.5, overall, fontsize=19, weight="bold", color=STATUS_FILL[overall], va="center",
                transform=banner.transAxes)
    reasons = plan.gonogo.reasons or ["All checks pass."]
    shown = reasons[:5] + ([f"... and {len(reasons) - 5} more (see the checks below)"] if len(reasons) > 5 else [])
    for i, text in enumerate(shown):
        banner.text(0.235, 0.88 - i * 0.165, textwrap.shorten(text, 118, placeholder=" ..."), fontsize=6.4,
                    va="top", transform=banner.transAxes)

    y = _lines(fig, 0.04, 0.80, "Rocket", _rocket_rows(selection, rail))
    y = _lines(fig, 0.04, y, "Flight prediction", _flight_rows(plan, selection, site, rail))
    _lines(fig, 0.04, y, "Weather for this hour", _weather_rows(plan.conditions))

    _draw_map(fig, [0.53, 0.435, 0.43, 0.37], plan, site, pad, tile_cache_dir, user_agent, offline, session)

    fig.text(0.04, 0.392, "Go / no-go checks", fontsize=9, weight="bold")
    _checks(fig, [0.04, 0.115, 0.92, 0.27], plan.gonogo.results)

    if plans and len(plans) > 1:
        window = "   ".join(f"{_hour(p.conditions.time.astimezone(tz))} {p.gonogo.overall}" for p in plans)
        fig.text(0.04, 0.097, textwrap.shorten("Launch window: " + window, 190), fontsize=6.3, color="#424242")
    fig.text(0.04, 0.062, "Flier: ______________________________   Cert level: ________   Date: ______________",
             fontsize=8)
    fig.text(0.04, 0.036, "RSO / DSC review: ________________________   Signature: ________________________",
             fontsize=8)
    fig.text(0.04, 0.014, "Planning aid only. The RSO's decision at the field is final.", fontsize=6, color="#616161")
    return fig
