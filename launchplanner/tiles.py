"""Static satellite map for the report: Esri World Imagery tiles, stitched into one image.

Web Mercator is the tiling scheme every web map uses. At zoom z the world is
W = 256 * 2^z pixels wide, and a point at latitude phi, longitude lambda sits at

    x = (lambda + 180) / 360 * W
    y = (1 - ln(tan(phi) + sec(phi)) / pi) / 2 * W

Tiles are 256 x 256 px images addressed by (z, x // 256, y // 256). Ground resolution is
156543.03 * cos(phi) / 2^z metres per pixel. Downloaded tiles are kept on disk, so a
report can be redrawn offline.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image

TILE = 256
ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ATTRIBUTION = ("Imagery (c) Esri. Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, "
               "UPR-EGP, and the GIS User Community")


def world_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    w = TILE * 2**zoom
    s = math.radians(lat)
    return (lon + 180.0) / 360.0 * w, (1.0 - math.log(math.tan(s) + 1.0 / math.cos(s)) / math.pi) / 2.0 * w


def meters_per_px(lat: float, zoom: int) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / 2**zoom


def choose_zoom(lat_min: float, lon_min: float, lat_max: float, lon_max: float, width_px: int, height_px: int,
                max_zoom: int = 18) -> int:
    """Highest zoom at which the box fits in the image."""
    for z in range(max_zoom, 1, -1):
        x0, y0 = world_px(lat_max, lon_min, z)
        x1, y1 = world_px(lat_min, lon_max, z)
        if x1 - x0 <= width_px and y1 - y0 <= height_px:
            return z
    return 2


@dataclass
class StaticMap:
    image: Image.Image | None       # None when no imagery could be loaded
    zoom: int
    x0: float                       # world pixel of the image's top-left corner
    y0: float
    width: int
    height: int
    center_lat: float
    note: str = ""

    def to_px(self, lat: float, lon: float) -> tuple[float, float]:
        x, y = world_px(lat, lon, self.zoom)
        return x - self.x0, y - self.y0

    @property
    def meters_per_px(self) -> float:
        return meters_per_px(self.center_lat, self.zoom)


def _tile(z: int, x: int, y: int, cache_dir, user_agent: str, session, offline: bool, timeout_s: float):
    path = Path(cache_dir) / str(z) / str(x) / f"{y}.jpg" if cache_dir else None
    if path is not None and path.exists():
        try:
            return Image.open(path).convert("RGB")
        except OSError:
            pass
    if offline:
        return None
    try:
        resp = session.get(ESRI_TILE_URL.format(z=z, x=x, y=y), headers={"User-Agent": user_agent},
                           timeout=timeout_s)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except (requests.RequestException, OSError):
        return None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    return img


def fetch_static_map(lat_min: float, lon_min: float, lat_max: float, lon_max: float, *, width_px: int = 900,
                     height_px: int = 900, cache_dir=None, user_agent: str = "hpr-launch-planner", session=None,
                     offline: bool = False, timeout_s: float = 10.0) -> StaticMap:
    z = choose_zoom(lat_min, lon_min, lat_max, lon_max, width_px, height_px)
    clat, clon = (lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0
    cx, cy = world_px(clat, clon, z)
    x0, y0 = cx - width_px / 2.0, cy - height_px / 2.0
    canvas = Image.new("RGB", (width_px, height_px), (60, 60, 60))
    session = session or requests.Session()
    n = 2**z
    total = missing = 0
    for tx in range(int(x0 // TILE), int((x0 + width_px) // TILE) + 1):
        for ty in range(int(y0 // TILE), int((y0 + height_px) // TILE) + 1):
            if not 0 <= ty < n:
                continue
            total += 1
            tile = _tile(z, tx % n, ty, cache_dir, user_agent, session, offline, timeout_s)
            if tile is None:
                missing += 1
                continue
            canvas.paste(tile, (int(round(tx * TILE - x0)), int(round(ty * TILE - y0))))
    if total and missing == total:
        return StaticMap(None, z, x0, y0, width_px, height_px, clat, "Satellite imagery unavailable (offline?)")
    return StaticMap(canvas, z, x0, y0, width_px, height_px, clat,
                     f"{missing} of {total} imagery tiles missing" if missing else "")
