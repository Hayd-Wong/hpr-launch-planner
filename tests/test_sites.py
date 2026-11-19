import math
from pathlib import Path

import pytest

from launchplanner.geo import LocalFrame
from launchplanner.geometry import distance_to_geometry, point_in_ring, point_segment
from launchplanner.sites import HAZARD_KINDS, Hazard, SiteStore, hazard_distances
from launchplanner.units import ft_to_m, m_to_ft

CONFIG_SITES = Path(__file__).resolve().parents[1] / "config" / "sites"


def test_point_segment_projection_and_clamping():
    assert point_segment((0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)) == (1.0, (0.0, 0.0))
    d, c = point_segment((3.0, 4.0), (0.0, 0.0), (0.0, 0.0))   # degenerate segment
    assert d == 5.0 and c == (0.0, 0.0)
    d, c = point_segment((5.0, 0.0), (0.0, 0.0), (2.0, 0.0))   # beyond the end: clamp to B
    assert d == 3.0 and c == (2.0, 0.0)


def test_ray_casting():
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert point_in_ring((5.0, 5.0), square)
    assert not point_in_ring((15.0, 5.0), square)


@pytest.fixture
def frame():
    return LocalFrame(44.83, -73.15)


def _ll(frame, east, north):
    lat, lon = frame.to_latlon(east, north)
    return [lon, lat]


def test_distances_to_geojson_geometries(frame):
    road = {"type": "LineString", "coordinates": [_ll(frame, 300, -500), _ll(frame, 300, 500)]}
    assert distance_to_geometry((0.0, 0.0), road, frame).distance_m == pytest.approx(300.0, abs=0.01)
    lake = {"type": "Polygon", "coordinates": [[_ll(frame, -800, -800), _ll(frame, -200, -800),
                                                 _ll(frame, -200, 800), _ll(frame, -800, 800),
                                                 _ll(frame, -800, -800)]]}
    outside = distance_to_geometry((0.0, 0.0), lake, frame)
    assert outside.distance_m == pytest.approx(200.0, abs=0.01) and not outside.inside
    inside = distance_to_geometry((-500.0, 0.0), lake, frame)
    assert inside.inside and inside.distance_m == 0.0
    barn = {"type": "Point", "coordinates": _ll(frame, 30, 40)}
    assert distance_to_geometry((0.0, 0.0), barn, frame).distance_m == pytest.approx(50.0, abs=0.01)
    multi = {"type": "MultiLineString", "coordinates": [road["coordinates"],
                                                        [_ll(frame, 0, 100), _ll(frame, 50, 100)]]}
    assert distance_to_geometry((0.0, 0.0), multi, frame).distance_m == pytest.approx(100.0, abs=0.01)


def test_polygon_hole_is_outside(frame):
    outer = [_ll(frame, -100, -100), _ll(frame, 100, -100), _ll(frame, 100, 100), _ll(frame, -100, 100)]
    hole = [_ll(frame, -10, -10), _ll(frame, 10, -10), _ll(frame, 10, 10), _ll(frame, -10, 10)]
    fd = distance_to_geometry((0.0, 0.0), {"type": "Polygon", "coordinates": [outer, hole]}, frame)
    assert not fd.inside and fd.distance_m == pytest.approx(10.0, abs=0.01)


def test_crmrc_default_site():
    site = SiteStore(CONFIG_SITES).get("crmrc")
    assert site.name.startswith("CRMRC")
    assert m_to_ft(site.waiver_ceiling_agl_m()) == pytest.approx(10000.0)
    assert m_to_ft(site.elevation_m) == pytest.approx(110.0)
    assert site.pad().placeholder and site.timezone == "America/New_York"
    assert [round(m_to_ft(r.length_m)) for r in site.rails] == [6, 8, 10, 12]
    assert {h.kind for h in site.hazards} == {"water", "road", "trees", "building"}
    warnings = " | ".join(site.placeholder_warnings())
    assert "placeholders" in warnings and "Hazards not drawn yet" in warnings


def test_round_trip_and_msl_waiver(tmp_path):
    store = SiteStore(tmp_path)
    site = SiteStore(CONFIG_SITES).get("crmrc")
    site.id, site.name = "test-field", "Test Field"
    site.waiver_reference, site.waiver_ceiling_m = "MSL", ft_to_m(5000.0)
    store.save(site)
    back = store.get("test-field")
    assert back.to_dict() == site.to_dict()
    assert m_to_ft(back.waiver_ceiling_agl_m()) == pytest.approx(5000.0 - 110.0)
    assert [s.id for s in store.list()] == ["test-field"]


def test_hazard_status_from_landing_point(frame):
    site = SiteStore(CONFIG_SITES).get("crmrc")
    pad = site.pad()
    road = next(h for h in site.hazards if h.kind == "road")
    road.geometry = {"type": "LineString", "coordinates": [_ll(frame, 400, -1000), _ll(frame, 400, 1000)]}
    results = {r.hazard.id: r for r in hazard_distances(site, pad, 0.0, 0.0)}
    assert results["vt36"].distance_m == pytest.approx(400.0, abs=0.01)
    assert results["vt36"].status == "pass"                    # 1312 ft > 500 ft warn
    assert results["lake"].status == "n/a"                     # not drawn yet
    close = {r.hazard.id: r for r in hazard_distances(site, pad, 300.0, 0.0)}["vt36"]
    assert close.status == "warn"                              # 328 ft: inside 500 ft, outside 150 ft
    near = {r.hazard.id: r for r in hazard_distances(site, pad, 370.0, 0.0)}["vt36"]
    assert near.status == "fail"                               # 98 ft
    assert near.closest_lat is not None


def test_hazard_feature_defaults():
    h = Hazard.from_feature({"type": "Feature", "geometry": None, "properties": {"kind": "powerline"}})
    assert h.name == "Power line"
    assert m_to_ft(h.warn_m) == pytest.approx(HAZARD_KINDS["powerline"]["warn_ft"])
    odd = Hazard.from_feature({"geometry": None, "properties": {"kind": "volcano", "name": "?"}})
    assert odd.kind == "other"
    assert math.isclose(m_to_ft(Hazard.from_feature(h.to_feature()).fail_m), HAZARD_KINDS["powerline"]["fail_ft"])
