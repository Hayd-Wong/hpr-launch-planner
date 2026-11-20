"""Shared fixtures: real .ork files plus small synthetic ones for the edge cases."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from launchplanner.ork import parse_ork_file

FIXTURES = Path(__file__).parent / "fixtures"
ORK_DIR = FIXTURES / "ork"
EXAMPLE_PATHS = sorted((ORK_DIR / "openrocket_24.12").glob("*.ork"))
#: Public reference rocket: OpenRocket's bundled dual-deploy example (drogue at apogee, main at 500 ft).
DUAL_PATH = ORK_DIR / "openrocket_24.12" / "Dual parachute deployment.ork"
#: The author's own Drago 3 XL design. It is NOT in the public repository; tests that need it
#: are skipped when the file isn't present.
DRAGO_PATH = ORK_DIR / "drago_3_xl.ork"
HAVE_DRAGO = DRAGO_PATH.exists()
needs_drago = pytest.mark.skipif(not HAVE_DRAGO, reason="the author's Drago 3 XL design isn't in the public repo")


def inner_xml(path: Path) -> bytes:
    """The rocket.ork XML inside a zip-format .ork file."""
    with zipfile.ZipFile(path) as zf:
        return zf.read("rocket.ork")


def make_zip(xml: bytes, name: str = "rocket.ork", extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, xml)
        for entry, data in (extra or {}).items():
            zf.writestr(entry, data)
    return buf.getvalue()


# An old-style document, modelled on early OpenRocket files: schema 1.0, no wind
# direction, wind-relative position columns, events without a source, a streamer
# with auto Cd, and a simulation marked outdated. Tests gzip it, as old versions did.
LEGACY_XML = b"""<?xml version='1.0' encoding='utf-8'?>
<openrocket version="1.0" creator="OpenRocket 1.0.0">
  <rocket>
    <name>Legacy Rocket</name>
    <motorconfiguration configid="cfg1" default="true"/>
    <referencetype>maximum</referencetype>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone><name>Nose cone</name><length>0.1</length><aftradius>auto</aftradius></nosecone>
          <bodytube>
            <name>Body tube</name><length>0.5</length><radius>0.0125</radius>
            <motormount>
              <ignitionevent>automatic</ignitionevent><ignitiondelay>0.0</ignitiondelay>
              <motor configid="cfg1">
                <type>single</type><manufacturer>Estes</manufacturer><designation>C6</designation>
                <diameter>0.018</diameter><length>0.07</length><delay>5.0</delay>
              </motor>
            </motormount>
            <subcomponents>
              <streamer>
                <name>Streamer</name><cd>auto</cd>
                <deployevent>ejection</deployevent><deployaltitude>200.0</deployaltitude><deploydelay>0.0</deploydelay>
                <material type="surface" density="0.025">Polyethylene (thin)</material>
                <striplength>0.5</striplength><stripwidth>0.05</stripwidth>
              </streamer>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
  <simulations>
    <simulation status="outdated">
      <name>Simulation 1</name>
      <conditions>
        <configid>cfg1</configid>
        <launchrodlength>1.0</launchrodlength><launchrodangle>0.0</launchrodangle>
        <launchroddirection>0.0</launchroddirection>
        <windaverage>2.0</windaverage><windturbulence>0.1</windturbulence>
        <launchaltitude>0.0</launchaltitude><launchlatitude>45.0</launchlatitude>
        <atmosphere model="isa"/><timestep>0.01</timestep>
      </conditions>
      <flightdata maxaltitude="150.0" maxvelocity="60.0" timetoapogee="5.0" flighttime="20.0"
                  groundhitvelocity="4.0" launchrodvelocity="15.0">
        <databranch name="Sustainer" types="Time,Altitude,Vertical velocity,Position upwind,Position parallel to wind">
          <event time="0.0" type="launch"/>
          <event time="5.0" type="apogee"/>
          <event time="5.1" type="recoverydevicedeployment"/>
          <event time="20.0" type="groundhit"/>
          <datapoint>0.0,0.0,0.0,0.0,0.0</datapoint>
          <datapoint>5.0,150.0,0.0,1.0,0.0</datapoint>
          <datapoint>20.0,0.0,-10.0,-20.0,NaN</datapoint>
        </databranch>
      </flightdata>
    </simulation>
  </simulations>
</openrocket>
"""


def minimal_xml(
    *,
    name: str | None = "Test Rocket",
    chute_diameter: str | None = "0.9144",
    delay: str = "6.0",
    radius: str = "auto 0.0381",
    deploy_override: str = "",
    sims: str = "",
) -> bytes:
    """A small modern-format design with optional pieces left out."""
    name_el = f"<name>{name}</name>" if name is not None else ""
    diameter_el = f"<diameter>{chute_diameter}</diameter>" if chute_diameter is not None else ""
    return f"""<?xml version='1.0' encoding='utf-8'?>
<openrocket version="1.10" creator="OpenRocket test">
  <rocket>
    {name_el}
    <motorconfiguration configid="cfg1" default="true"><stage number="0" active="true"/></motorconfiguration>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone><name>Nose</name><length>0.3</length><aftradius>0.0381</aftradius></nosecone>
          <bodytube>
            <name>Body</name><length>1.2</length><radius>{radius}</radius>
            <motormount>
              <motor configid="cfg1">
                <manufacturer>AeroTech</manufacturer><designation>I229T</designation>
                <diameter>0.054</diameter><length>0.156</length><delay>{delay}</delay>
              </motor>
            </motormount>
            <subcomponents>
              <parachute>
                <name>Main</name><id>chute-1</id><cd>auto</cd>{diameter_el}
                <deployevent>apogee</deployevent><deployaltitude>200</deployaltitude><deploydelay>0</deploydelay>
                {deploy_override}
              </parachute>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
  {sims}
</openrocket>
""".encode()


@pytest.fixture(scope="session")
def drago():
    """The author's Drago 3 XL design, parsed once per test session (skipped if not present)."""
    if not HAVE_DRAGO:
        pytest.skip("the author's Drago 3 XL design isn't in the public repo")
    return parse_ork_file(DRAGO_PATH)


@pytest.fixture(scope="session")
def dual():
    """OpenRocket's 'Dual parachute deployment' example, parsed once per test session."""
    return parse_ork_file(DUAL_PATH)
