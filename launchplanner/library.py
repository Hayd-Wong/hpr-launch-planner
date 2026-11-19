"""Rocket library: imported designs with their original .ork files, version history,
hand fill-ins, per-rocket tuning, and the flight log (SQLite + files on disk).

Layout under the data folder:
    library.sqlite
    rockets/<rocket id>/v<version>_<original file name>

The original .ork stays the source of truth. The database keeps a summary of the
extracted values (for listing and comparing versions) and anything typed in by hand.
Uploading a file whose design name matches an existing rocket offers to save it as
that rocket's next version.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .manual import ManualRocket, apply_fills, manual_analysis, manual_design
from .model.weathercock import WeathercockModel
from .ork import parse_ork_bytes
from .ork.flightdata import analyze_simulation
from .ork.models import RocketDesign
from .planner import RocketSelection, Tuning
from .units import m_per_ms_to_ft_per_mph, m_to_ft, m_to_in, ms_to_fps

SCHEMA = """
CREATE TABLE IF NOT EXISTS rockets (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at TEXT NOT NULL,
    tuning_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS versions (
    id INTEGER PRIMARY KEY,
    rocket_id INTEGER NOT NULL REFERENCES rockets(id),
    version_no INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL,
    source TEXT NOT NULL,
    filename TEXT,
    sha256 TEXT,
    file_path TEXT,
    summary_json TEXT NOT NULL,
    manual_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE (rocket_id, version_no)
);
CREATE TABLE IF NOT EXISTS flights (
    id INTEGER PRIMARY KEY,
    rocket_id INTEGER NOT NULL REFERENCES rockets(id),
    version_id INTEGER REFERENCES versions(id),
    site_id TEXT,
    planned_for TEXT,
    config_label TEXT,
    sim_name TEXT,
    prediction_json TEXT NOT NULL DEFAULT '{}',
    actual_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RocketRecord:
    id: int
    name: str
    created_at: str
    tuning: dict
    notes: str
    version_count: int = 0
    latest_version_id: int | None = None

    @property
    def tuning_factors(self) -> Tuning:
        return Tuning(float(self.tuning.get("descent_rate_factor", 1.0)),
                      float(self.tuning.get("weathercock_factor", 1.0)))


@dataclass
class VersionRecord:
    id: int
    rocket_id: int
    version_no: int
    uploaded_at: str
    source: str           # "ork" | "manual"
    filename: str | None
    sha256: str | None
    file_path: str | None
    summary: dict
    manual: dict
    notes: str

    @property
    def label(self) -> str:
        what = self.filename or "manual entry"
        return f"v{self.version_no} ({what}, {self.uploaded_at[:10]})"


@dataclass
class FlightRecord:
    id: int
    rocket_id: int
    version_id: int | None
    site_id: str | None
    planned_for: str | None
    config_label: str | None
    sim_name: str | None
    prediction: dict
    actual: dict
    notes: str
    created_at: str

    @property
    def flown(self) -> bool:
        return bool(self.actual)


@dataclass
class ImportCheck:
    design: RocketDesign
    summary: dict
    sha256: str
    existing: RocketRecord | None = None       # a rocket with the same name is already in the library
    duplicate: VersionRecord | None = None     # this exact file was already imported


def design_summary(design: RocketDesign) -> dict:
    """Key values for listing and comparing versions (imperial, as shown in the app)."""
    sims = {}
    for sim in design.simulations:
        a = analyze_simulation(design, sim)
        cfg = design.config(sim.config_id)
        sims[sim.name] = {
            "motor config": cfg.label if cfg else "?",
            "status": sim.status or "",
            "apogee (ft)": round(m_to_ft(a.apogee_m)) if a.apogee_m else None,
            "rail exit (ft/s)": round(ms_to_fps(a.rail_exit_velocity_ms), 1) if a.rail_exit_velocity_ms else None,
            # steady rate near the ground (sea-level ISA density)
            "descent rates (ft/s)": [round(ms_to_fps(p.descent_rate_ms(1.225)), 1) for p in a.descent_phases
                                     if p.beta() is not None],
            "ground hit (ft/s)": round(ms_to_fps(a.ground_hit_velocity_ms), 1) if a.ground_hit_velocity_ms else None,
            "weathercock (ft/mph)": round(m_per_ms_to_ft_per_mph(a.weathercock.offset_per_ms), 1)
            if a.weathercock else None,
            "stability (cal)": round(a.stability_rail_exit_cal, 2) if a.stability_rail_exit_cal else None,
        }
    return {
        "name": design.name,
        "OpenRocket": design.openrocket_version or design.file_format,
        "diameter (in)": round(m_to_in(design.reference_diameter_m), 2) if design.reference_diameter_m else None,
        "length (in)": round(m_to_in(design.overall_length_m), 1) if design.overall_length_m else None,
        "motor configs": {c.label: ", ".join(m.full_label for m in c.motors) for c in design.motor_configs},
        "recovery": {d.name: {"type": d.kind,
                              "size (in)": round(m_to_in(d.diameter_m), 1) if d.diameter_m else
                              (f"{m_to_in(d.strip_length_m or 0):.0f} x {m_to_in(d.strip_width_m or 0):.1f}"
                               if d.kind == "streamer" else None),
                              "Cd": d.cd if d.cd is not None else "auto",
                              "deploy": d.deploy.describe()} for d in design.recovery_devices},
        "mass overrides (lb)": {o.component_name: round(o.mass_kg / 0.45359237, 3) for o in design.mass_overrides
                                if o.mass_kg is not None},
        "simulations": sims,
        "issues": [str(i) for i in design.issues if i.severity != "info"],
    }


def _flatten(d, prefix="") -> dict:
    out = {}
    for key, value in d.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, path + " / "))
        else:
            out[path] = value
    return out


def compare_summaries(a: dict, b: dict) -> list[tuple[str, object, object, bool]]:
    """Rows of (field, value in A, value in B, changed) for two version summaries."""
    fa, fb = _flatten(a), _flatten(b)
    keys = list(fa) + [k for k in fb if k not in fa]
    return [(k, fa.get(k), fb.get(k), fa.get(k) != fb.get(k)) for k in keys]


class RocketLibrary:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "library.sqlite"
        with self._conn() as con:
            con.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    # -- rockets -------------------------------------------------------------

    def rockets(self) -> list[RocketRecord]:
        with self._conn() as con:
            rows = con.execute("""
                SELECT r.*, COUNT(v.id) AS n, MAX(v.id) AS latest FROM rockets r
                LEFT JOIN versions v ON v.rocket_id = r.id GROUP BY r.id ORDER BY r.name COLLATE NOCASE
            """).fetchall()
        return [RocketRecord(r["id"], r["name"], r["created_at"], json.loads(r["tuning_json"]), r["notes"],
                             r["n"], r["latest"]) for r in rows]

    def rocket(self, rocket_id: int) -> RocketRecord:
        return next(r for r in self.rockets() if r.id == rocket_id)

    def find_rocket(self, name: str) -> RocketRecord | None:
        return next((r for r in self.rockets() if r.name.lower() == name.strip().lower()), None)

    def _create_rocket(self, con, name: str) -> int:
        base, n = name.strip() or "Unnamed rocket", 2
        candidate = base
        while con.execute("SELECT 1 FROM rockets WHERE name = ?", (candidate,)).fetchone():
            candidate = f"{base} ({n})"
            n += 1
        return con.execute("INSERT INTO rockets (name, created_at) VALUES (?, ?)", (candidate, _now())).lastrowid

    def set_tuning(self, rocket_id: int, tuning: Tuning) -> None:
        with self._conn() as con:
            con.execute("UPDATE rockets SET tuning_json = ? WHERE id = ?",
                        (json.dumps({"descent_rate_factor": tuning.descent_rate_factor,
                                     "weathercock_factor": tuning.weathercock_factor}), rocket_id))

    # -- versions ------------------------------------------------------------

    def versions(self, rocket_id: int) -> list[VersionRecord]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM versions WHERE rocket_id = ? ORDER BY version_no", (rocket_id,)).fetchall()
        return [self._version(r) for r in rows]

    def version(self, version_id: int) -> VersionRecord:
        with self._conn() as con:
            row = con.execute("SELECT * FROM versions WHERE id = ?", (version_id,)).fetchone()
        if row is None:
            raise KeyError(f"No version {version_id}")
        return self._version(row)

    @staticmethod
    def _version(r) -> VersionRecord:
        return VersionRecord(r["id"], r["rocket_id"], r["version_no"], r["uploaded_at"], r["source"], r["filename"],
                             r["sha256"], r["file_path"], json.loads(r["summary_json"]), json.loads(r["manual_json"]),
                             r["notes"])

    def check_import(self, data: bytes, filename: str) -> ImportCheck:
        """Parse an upload and say what saving it would do (new rocket, new version, or duplicate)."""
        design = parse_ork_bytes(data, filename=filename)
        sha = hashlib.sha256(data).hexdigest()
        check = ImportCheck(design, design_summary(design), sha, self.find_rocket(design.name))
        with self._conn() as con:
            row = con.execute("SELECT * FROM versions WHERE sha256 = ?", (sha,)).fetchone()
        if row is not None:
            check.duplicate = self._version(row)
        return check

    def save_import(self, data: bytes, filename: str, *, rocket_id: int | None = None, notes: str = "",
                    check: ImportCheck | None = None) -> VersionRecord:
        """Save an upload. rocket_id=None creates a new rocket; otherwise it's that rocket's next version."""
        check = check or self.check_import(data, filename)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name) or "rocket.ork"
        with self._conn() as con:
            if rocket_id is None:
                rocket_id = self._create_rocket(con, check.design.name)
            version_no = (con.execute("SELECT MAX(version_no) FROM versions WHERE rocket_id = ?",
                                      (rocket_id,)).fetchone()[0] or 0) + 1
            rel = Path("rockets") / str(rocket_id) / f"v{version_no}_{safe}"
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_bytes(data)
            vid = con.execute("""
                INSERT INTO versions (rocket_id, version_no, uploaded_at, source, filename, sha256, file_path,
                                      summary_json, notes) VALUES (?, ?, ?, 'ork', ?, ?, ?, ?, ?)
            """, (rocket_id, version_no, _now(), filename, check.sha256, str(rel), json.dumps(check.summary),
                  notes)).lastrowid
        return self.version(vid)

    def save_manual(self, rocket: ManualRocket, *, rocket_id: int | None = None, notes: str = "") -> VersionRecord:
        design = manual_design(rocket)
        with self._conn() as con:
            if rocket_id is None:
                rocket_id = self._create_rocket(con, rocket.name)
            version_no = (con.execute("SELECT MAX(version_no) FROM versions WHERE rocket_id = ?",
                                      (rocket_id,)).fetchone()[0] or 0) + 1
            summary = design_summary(design)
            summary["apogee (ft)"] = round(m_to_ft(rocket.flight.apogee_m))
            vid = con.execute("""
                INSERT INTO versions (rocket_id, version_no, uploaded_at, source, summary_json, manual_json, notes)
                VALUES (?, ?, ?, 'manual', ?, ?, ?)
            """, (rocket_id, version_no, _now(), json.dumps(summary), json.dumps({"rocket": rocket.to_dict()}),
                  notes)).lastrowid
        return self.version(vid)

    def set_fills(self, version_id: int, fills: dict) -> None:
        """Store hand fill-ins for an .ork version (see manual.apply_fills for the keys)."""
        v = self.version(version_id)
        manual = dict(v.manual)
        manual["fills"] = {k: val for k, val in fills.items() if val not in (None, "")}
        with self._conn() as con:
            con.execute("UPDATE versions SET manual_json = ? WHERE id = ?", (json.dumps(manual), version_id))

    def set_manual_flight(self, version_id: int, flight: dict | None) -> None:
        """Hand-entered flight values for an .ork file that has no usable simulation."""
        v = self.version(version_id)
        manual = dict(v.manual)
        if flight:
            manual["flight"] = flight
        else:
            manual.pop("flight", None)
        with self._conn() as con:
            con.execute("UPDATE versions SET manual_json = ? WHERE id = ?", (json.dumps(manual), version_id))

    def file_bytes(self, version_id: int) -> bytes | None:
        v = self.version(version_id)
        return (self.root / v.file_path).read_bytes() if v.file_path else None

    def load_design(self, version_id: int) -> RocketDesign:
        v = self.version(version_id)
        if v.source == "manual":
            return manual_design(ManualRocket.from_dict(v.manual["rocket"]))
        design = parse_ork_bytes(self.file_bytes(version_id), filename=v.filename)
        return apply_fills(design, v.manual.get("fills", {}))

    def selection(self, version_id: int, config_id: str | None, sim_name: str | None) -> RocketSelection:
        """Everything the planner needs for one rocket version, motor configuration and simulation."""
        from .manual import ManualFlight
        v = self.version(version_id)
        rocket = self.rocket(v.rocket_id)
        design = self.load_design(version_id)
        if v.source == "manual":
            spec = ManualRocket.from_dict(v.manual["rocket"])
            analysis = manual_analysis(design, spec.flight)
            label = f"{rocket.name} {v.label}"
            return RocketSelection(label, design, analysis, tuning=rocket.tuning_factors,
                                   descent_mass_kg=spec.flight.descent_mass_kg)
        fills = v.manual.get("fills", {})
        sim = design.simulation(sim_name) if sim_name else None
        if sim is None:
            flight = v.manual.get("flight")
            if not flight:
                raise ValueError("This version has no usable simulation; enter flight values by hand first.")
            analysis = manual_analysis(design, ManualFlight(**flight), config_id or "", "Manual flight values")
            mass = flight.get("descent_mass_kg")
        else:
            analysis = analyze_simulation(design, sim)
            mass = fills.get("descent_mass_kg")
        calibrations = [analyze_simulation(design, s).weathercock for s in design.simulations
                        if sim is not None and s.config_id == sim.config_id and s.has_time_series]
        calibrations = [c for c in calibrations if c is not None]
        model = WeathercockModel.from_calibrations(calibrations) if calibrations else None
        cfg = design.config(config_id or (sim.config_id if sim else None))
        label = f"{rocket.name} {v.label} - {cfg.label if cfg else 'manual'} - {analysis.sim_name}"
        return RocketSelection(label, design, analysis, model, rocket.tuning_factors, mass)

    # -- flights -------------------------------------------------------------

    def log_flight(self, rocket_id: int, version_id: int | None, *, site_id: str, planned_for: str,
                   config_label: str, sim_name: str, prediction: dict, notes: str = "") -> FlightRecord:
        with self._conn() as con:
            fid = con.execute("""
                INSERT INTO flights (rocket_id, version_id, site_id, planned_for, config_label, sim_name,
                                     prediction_json, notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (rocket_id, version_id, site_id, planned_for, config_label, sim_name, json.dumps(prediction),
                  notes, _now())).lastrowid
        return self.flight(fid)

    def record_actual(self, flight_id: int, actual: dict, notes: str | None = None) -> None:
        with self._conn() as con:
            con.execute("UPDATE flights SET actual_json = ? WHERE id = ?", (json.dumps(actual), flight_id))
            if notes is not None:
                con.execute("UPDATE flights SET notes = ? WHERE id = ?", (notes, flight_id))

    def flight(self, flight_id: int) -> FlightRecord:
        with self._conn() as con:
            row = con.execute("SELECT * FROM flights WHERE id = ?", (flight_id,)).fetchone()
        return self._flight(row)

    def flights(self, rocket_id: int) -> list[FlightRecord]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM flights WHERE rocket_id = ? ORDER BY planned_for DESC, id DESC",
                               (rocket_id,)).fetchall()
        return [self._flight(r) for r in rows]

    def delete_flight(self, flight_id: int) -> None:
        with self._conn() as con:
            con.execute("DELETE FROM flights WHERE id = ?", (flight_id,))

    @staticmethod
    def _flight(r) -> FlightRecord:
        return FlightRecord(r["id"], r["rocket_id"], r["version_id"], r["site_id"], r["planned_for"],
                            r["config_label"], r["sim_name"], json.loads(r["prediction_json"]),
                            json.loads(r["actual_json"]), r["notes"], r["created_at"])
