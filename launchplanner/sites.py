"""Launch sites: pads, field elevation, waiver, rails, and hazards.

Each site is one JSON file in config/sites/<id>.json. The JSON is written in feet,
the units you think in. The code converts to SI on load. Hazards are a GeoJSON
FeatureCollection (lon/lat), so they can be drawn in the app, typed in as
coordinates, or imported from other mapping tools.

Every hazard has two distances, measured from the predicted landing point:
    warn_ft   closer than this -> CAUTION
    fail_ft   closer than this (or landing inside an area) -> NO-GO
The defaults per kind below are planning placeholders; set them to what your club
and RSO expect.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .geo import LocalFrame
from .geometry import distance_to_geometry
from .units import ft_to_m, m_to_ft

HAZARD_KINDS: dict[str, dict] = {
    "water": {"label": "Water / shoreline", "warn_ft": 300.0, "fail_ft": 50.0},
    "road": {"label": "Road", "warn_ft": 500.0, "fail_ft": 150.0},
    "trees": {"label": "Tree line", "warn_ft": 150.0, "fail_ft": 0.0},
    "building": {"label": "Building", "warn_ft": 500.0, "fail_ft": 200.0},
    "powerline": {"label": "Power line", "warn_ft": 500.0, "fail_ft": 200.0},
    "other": {"label": "Other", "warn_ft": 300.0, "fail_ft": 0.0},
}


@dataclass
class Pad:
    name: str
    lat: float
    lon: float
    placeholder: bool = False


@dataclass
class Rail:
    name: str
    length_m: float


@dataclass
class Hazard:
    id: str
    name: str
    kind: str
    geometry: dict | None
    warn_m: float
    fail_m: float
    notes: str = ""

    @property
    def drawn(self) -> bool:
        return bool(self.geometry)

    def to_feature(self) -> dict:
        return {"type": "Feature", "geometry": self.geometry,
                "properties": {"id": self.id, "name": self.name, "kind": self.kind,
                               "warn_ft": round(m_to_ft(self.warn_m), 1), "fail_ft": round(m_to_ft(self.fail_m), 1),
                               "notes": self.notes}}

    @classmethod
    def from_feature(cls, feature: dict, fallback_id: str = "hazard") -> "Hazard":
        props = feature.get("properties") or {}
        kind = props.get("kind") if props.get("kind") in HAZARD_KINDS else "other"
        defaults = HAZARD_KINDS[kind]
        return cls(
            id=str(props.get("id") or fallback_id),
            name=str(props.get("name") or HAZARD_KINDS[kind]["label"]),
            kind=kind,
            geometry=feature.get("geometry"),
            warn_m=ft_to_m(float(props.get("warn_ft", defaults["warn_ft"]))),
            fail_m=ft_to_m(float(props.get("fail_ft", defaults["fail_ft"]))),
            notes=str(props.get("notes") or ""),
        )


@dataclass
class Site:
    id: str
    name: str
    pads: list[Pad]
    elevation_m: float
    waiver_ceiling_m: float
    waiver_reference: str = "AGL"          # "AGL" or "MSL"
    rails: list[Rail] = field(default_factory=list)
    hazards: list[Hazard] = field(default_factory=list)
    magnetic_declination_deg: float = 0.0  # east positive
    timezone: str = "America/New_York"
    description: str = ""
    notes: str = ""
    elevation_placeholder: bool = False
    rails_placeholder: bool = False

    def pad(self, name: str | None = None) -> Pad:
        if not self.pads:
            raise ValueError(f"Site '{self.name}' has no pads.")
        return next((p for p in self.pads if p.name == name), self.pads[0])

    def frame(self, pad: Pad | None = None) -> LocalFrame:
        p = pad or self.pad()
        return LocalFrame(p.lat, p.lon)

    def waiver_ceiling_agl_m(self) -> float:
        return self.waiver_ceiling_m if self.waiver_reference.upper() == "AGL" else \
            self.waiver_ceiling_m - self.elevation_m

    def placeholder_warnings(self) -> list[str]:
        out = [f"Pad '{p.name}' coordinates are placeholders" for p in self.pads if p.placeholder]
        if self.elevation_placeholder:
            out.append("Field elevation is a placeholder")
        if self.rails_placeholder:
            out.append("Rail lengths are placeholders")
        missing = [h.name for h in self.hazards if not h.drawn]
        if missing:
            out.append("Hazards not drawn yet: " + ", ".join(missing))
        return out

    # -- JSON (feet) ---------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "timezone": self.timezone,
            "elevation_ft": round(m_to_ft(self.elevation_m), 1),
            "elevation_placeholder": self.elevation_placeholder,
            "waiver_ceiling_ft": round(m_to_ft(self.waiver_ceiling_m), 1),
            "waiver_reference": self.waiver_reference,
            "magnetic_declination_deg": self.magnetic_declination_deg,
            "pads": [{"name": p.name, "lat": p.lat, "lon": p.lon, "placeholder": p.placeholder} for p in self.pads],
            "rails": [{"name": r.name, "length_ft": round(m_to_ft(r.length_m), 2)} for r in self.rails],
            "rails_placeholder": self.rails_placeholder,
            "hazards": {"type": "FeatureCollection", "features": [h.to_feature() for h in self.hazards]},
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Site":
        features = (d.get("hazards") or {}).get("features", [])
        return cls(
            id=str(d["id"]),
            name=str(d.get("name") or d["id"]),
            description=str(d.get("description") or ""),
            timezone=str(d.get("timezone") or "America/New_York"),
            elevation_m=ft_to_m(float(d.get("elevation_ft", 0.0))),
            elevation_placeholder=bool(d.get("elevation_placeholder", False)),
            waiver_ceiling_m=ft_to_m(float(d.get("waiver_ceiling_ft", 0.0))),
            waiver_reference=str(d.get("waiver_reference") or "AGL").upper(),
            magnetic_declination_deg=float(d.get("magnetic_declination_deg", 0.0)),
            pads=[Pad(str(p["name"]), float(p["lat"]), float(p["lon"]), bool(p.get("placeholder", False)))
                  for p in d.get("pads", [])],
            rails=[Rail(str(r["name"]), ft_to_m(float(r["length_ft"]))) for r in d.get("rails", [])],
            rails_placeholder=bool(d.get("rails_placeholder", False)),
            hazards=[Hazard.from_feature(f, f"hazard-{i + 1}") for i, f in enumerate(features)],
            notes=str(d.get("notes") or ""),
        )


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "site"


class SiteStore:
    """Sites as JSON files in a folder (config/sites by default)."""

    def __init__(self, directory: Path | str):
        self.directory = Path(directory)

    def path(self, site_id: str) -> Path:
        return self.directory / f"{slugify(site_id)}.json"

    def list(self) -> list[Site]:
        if not self.directory.exists():
            return []
        return [Site.from_dict(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(self.directory.glob("*.json"))]

    def get(self, site_id: str) -> Site:
        return Site.from_dict(json.loads(self.path(site_id).read_text(encoding="utf-8")))

    def save(self, site: Site) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(site.id)
        path.write_text(json.dumps(site.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path


@dataclass
class HazardDistance:
    hazard: Hazard
    distance_m: float | None      # None when the hazard isn't drawn yet
    inside: bool = False
    closest_lat: float | None = None
    closest_lon: float | None = None

    @property
    def status(self) -> str:
        if self.distance_m is None:
            return "n/a"
        if self.inside or self.distance_m < self.hazard.fail_m:
            return "fail"
        if self.distance_m < self.hazard.warn_m:
            return "warn"
        return "pass"


def hazard_distances(site: Site, pad: Pad, east_m: float, north_m: float) -> list[HazardDistance]:
    """Distance from a landing point (metres east/north of the pad) to every hazard."""
    frame = site.frame(pad)
    out = []
    for h in site.hazards:
        if not h.drawn:
            out.append(HazardDistance(h, None))
            continue
        fd = distance_to_geometry((east_m, north_m), h.geometry, frame)
        lat, lon = frame.to_latlon(*fd.closest_en)
        out.append(HazardDistance(h, fd.distance_m, fd.inside, lat, lon))
    return out
