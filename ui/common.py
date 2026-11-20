"""Shared pieces for the Streamlit pages: paths, cached data, formatting, banners."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from launchplanner import DISCLAIMER
from launchplanner.checks import CAUTION, GO, NO_GO, load_thresholds
from launchplanner.geo import compass_point
from launchplanner.library import RocketLibrary
from launchplanner.sites import SiteStore
from launchplanner.units import m_to_ft, ms_to_fps, ms_to_mph
from launchplanner.weather import DEFAULT_USER_AGENT, HttpCache

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
APP_CONFIG = CONFIG / "app.json"
CHECKS_CONFIG = CONFIG / "checks.json"
SITES_DIR = CONFIG / "sites"

DEFAULT_APP = {"nws_contact": "", "cache_minutes": 15, "layer_ft": 25, "default_site": "crmrc",
               "window_start_hour": 9, "window_end_hour": 17}

STATUS_BADGE = {"pass": "🟢 Pass", "warn": "🟡 Warn", "fail": "🔴 Fail", "n/a": "⚪ N/A"}
OVERALL_BADGE = {GO: "🟢 GO", CAUTION: "🟡 CAUTION", NO_GO: "🔴 NO-GO"}


# --- settings ---------------------------------------------------------------------


def app_settings() -> dict:
    values = dict(DEFAULT_APP)
    if APP_CONFIG.exists():
        try:
            values.update(json.loads(APP_CONFIG.read_text(encoding="utf-8")))
        except ValueError:
            pass
    return values


def save_app_settings(values: dict) -> None:
    APP_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    APP_CONFIG.write_text(json.dumps({k: values[k] for k in DEFAULT_APP if k in values}, indent=2) + "\n", encoding="utf-8")


def user_agent(settings: dict) -> str:
    """NWS asks for an app name plus a contact. The contact is added only if you set one."""
    contact = (settings.get("nws_contact") or "").strip()
    return f"{DEFAULT_USER_AGENT[:-1]}; {contact})" if contact else DEFAULT_USER_AGENT


# --- data (cached) -------------------------------------------------------------------


@st.cache_resource
def library() -> RocketLibrary:
    return RocketLibrary(DATA)


def site_store() -> SiteStore:
    return SiteStore(SITES_DIR)


def thresholds() -> dict[str, float]:
    return load_thresholds(CHECKS_CONFIG)


def weather_cache(settings: dict) -> HttpCache:
    return HttpCache(DATA / "cache", user_agent(settings), ttl_s=60.0 * float(settings["cache_minutes"]))


def revision() -> int:
    """Bumped whenever library data changes, so cached designs and selections are rebuilt."""
    return st.session_state.setdefault("data_rev", 0)


def bump() -> None:
    st.session_state["data_rev"] = revision() + 1


@st.cache_resource(show_spinner="Reading the design...")
def design_cached(version_id: int, rev: int):
    return library().load_design(version_id)


@st.cache_resource(show_spinner="Analysing the simulation...")
def selection_cached(version_id: int, config_id: str | None, sim_name: str | None, rev: int):
    return library().selection(version_id, config_id, sim_name)


# --- display helpers ---------------------------------------------------------------------


def disclaimer() -> None:
    st.warning(DISCLAIMER, icon=":material/warning:")


def overall_banner(gonogo, label: str = "") -> None:
    head = f"**{OVERALL_BADGE[gonogo.overall]}**" + (f" &nbsp;·&nbsp; {label}" if label else "")
    reasons = gonogo.reasons
    body = head + ("\n\n" + "\n".join(f"- {r}" for r in reasons[:14]) if reasons else "\n\nAll checks pass.")
    {GO: st.success, CAUTION: st.warning, NO_GO: st.error}[gonogo.overall](body)


def ft(m: float | None, digits: int = 0) -> str:
    return "—" if m is None else f"{m_to_ft(m):,.{digits}f} ft"


def mph(ms: float | None) -> str:
    return "—" if ms is None else f"{ms_to_mph(ms):.0f} mph"


def fps(ms: float | None) -> str:
    return "—" if ms is None else f"{ms_to_fps(ms):.0f} ft/s"


def wind_text(speed_ms: float | None, from_deg: float | None) -> str:
    if speed_ms is None:
        return "—"
    return f"{ms_to_mph(speed_ms):.0f} mph" + (f" {compass_point(from_deg)}" if from_deg is not None else "")


def local(dt: datetime, tz: str) -> datetime:
    return dt.astimezone(ZoneInfo(tz))


def time_label(dt: datetime, tz: str) -> str:
    t = local(dt, tz)   # built by hand: "%-d"/"%-I" don't exist on Windows
    return f"{t:%a %b} {t.day}, {t.hour % 12 or 12}:{t:%M %p}"


def hour_label(dt: datetime, tz: str) -> str:
    t = local(dt, tz)
    return f"{t.hour % 12 or 12} {t:%p}"
