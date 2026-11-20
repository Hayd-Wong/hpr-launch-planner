import io
import math
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

from launchplanner.checks import default_thresholds
from launchplanner.ork.flightdata import analyze_simulation
from launchplanner.planner import RocketSelection, plan_window
from launchplanner.report import build_report
from launchplanner.sites import SiteStore
from launchplanner.tiles import TILE, choose_zoom, fetch_static_map, meters_per_px, world_px
from launchplanner.units import mph_to_ms
from launchplanner.weather import manual_conditions

ROOT = Path(__file__).resolve().parents[1]


def test_web_mercator():
    assert world_px(0.0, 0.0, 0) == pytest.approx((128.0, 128.0))
    x, y = world_px(44.83, -73.15, 16)
    assert 0 < x < TILE * 2**16 and 0 < y < TILE * 2**16
    assert meters_per_px(0.0, 0) == pytest.approx(156543.03392)
    assert meters_per_px(60.0, 1) == pytest.approx(156543.03392 / 4, rel=1e-9)   # cos 60 = 0.5, 2^1
    z = choose_zoom(44.82, -73.16, 44.84, -73.14, 900, 900)
    x0, y0 = world_px(44.84, -73.16, z)
    x1, y1 = world_px(44.82, -73.14, z)
    assert x1 - x0 <= 900 and y1 - y0 <= 900
    assert z == 15


class TileSession:
    """Returns a solid green JPEG for every tile request."""

    def __init__(self):
        self.calls = 0
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), (0, 128, 0)).save(buf, format="JPEG")
        self.jpeg = buf.getvalue()

    def get(self, url, headers=None, timeout=None):
        self.calls += 1
        resp = type("R", (), {})()
        resp.content = self.jpeg
        resp.raise_for_status = lambda: None
        return resp


def test_tiles_stitched_and_cached(tmp_path):
    session = TileSession()
    smap = fetch_static_map(44.825, -73.155, 44.835, -73.145, width_px=600, height_px=500, cache_dir=tmp_path,
                            session=session)
    assert smap.image.size == (600, 500) and session.calls > 0
    assert smap.image.getpixel((300, 250))[1] > 100            # green tiles pasted in
    x, y = smap.to_px(44.83, -73.15)
    assert abs(x - 300) < 1 and abs(y - 250) < 1             # the centre lands in the middle
    again = fetch_static_map(44.825, -73.155, 44.835, -73.145, width_px=600, height_px=500, cache_dir=tmp_path,
                             offline=True)
    assert again.image is not None                            # served from the tile cache


def test_offline_without_tiles_still_draws(tmp_path):
    smap = fetch_static_map(44.825, -73.155, 44.835, -73.145, cache_dir=tmp_path, offline=True)
    assert smap.image is None and "unavailable" in smap.note


@pytest.fixture(scope="module")
def plans(dual):
    site = SiteStore(ROOT / "config" / "sites").get("crmrc")
    road = next(h for h in site.hazards if h.kind == "road")
    pad = site.pad()
    frame = site.frame(pad)
    a, b = frame.to_latlon(250.0, -600.0), frame.to_latlon(150.0, 600.0)
    road.geometry = {"type": "LineString", "coordinates": [[a[1], a[0]], [b[1], b[0]]]}
    sel = RocketSelection("Dual deploy example - Simulation 2", dual,
                          analyze_simulation(dual, dual.simulation("Simulation 2")))
    hours = [manual_conditions(datetime(2026, 11, 21, h, tzinfo=timezone.utc), mph_to_ms(4.0 + h % 5), 300.0)
             for h in range(14, 18)]
    return site, sel, plan_window(sel, site, pad, site.rails[1], hours, default_thresholds())


def test_report_pdf_and_png(plans, tmp_path):
    site, sel, window = plans
    pdf, png = build_report(window[0], sel, site, site.pad(), site.rails[1], plans=window, tile_cache_dir=tmp_path,
                            offline=True)
    assert pdf.startswith(b"%PDF") and len(pdf) > 10_000
    img = Image.open(io.BytesIO(png))
    assert img.size == (1275, 1650)                           # 8.5 x 11 in at 150 dpi
    assert not math.isnan(window[0].landing_distance_m)
