import gzip
import math

import pytest

from launchplanner.ork import OrkFormatError, parse_ork_bytes, parse_ork_file
from launchplanner.ork.parser import parse_number
from tests.conftest import DUAL_PATH, EXAMPLE_PATHS, LEGACY_XML, minimal_xml

# ---------------------------------------------------------------------------
# OpenRocket's dual-deploy example (public reference rocket)
# ---------------------------------------------------------------------------


def test_example_dual_deploy_rocket(dual):
    assert dual.name == "Dual parachute deployment"
    assert dual.file_format == "zip" and dual.openrocket_version == "OpenRocket 24.12"
    drogue = next(d for d in dual.recovery_devices if d.deploy.event == "apogee")
    main = next(d for d in dual.recovery_devices if d.deploy.event == "altitude")
    assert drogue.diameter_m == pytest.approx(0.3048) and drogue.cd == pytest.approx(0.61)   # 12 in, Cd 0.61
    assert main.diameter_m == pytest.approx(1.0668) and main.cd == pytest.approx(1.5)        # 42 in, Cd 1.5
    assert main.deploy.altitude_m == pytest.approx(152.4)                                    # 500 ft
    assert len(dual.simulations) == 6
    sim = dual.simulation("Simulation 1")
    c = sim.conditions
    assert (c.rail_length_m, c.wind_speed_ms, c.wind_from_deg) == pytest.approx((3.048, 2.0, 90.0))
    assert sim.summary.max_altitude_m == pytest.approx(592.721)
    assert [e.kind for e in sim.main_branch.events_of("recoverydevicedeployment")] == ["recoverydevicedeployment"] * 2


# ---------------------------------------------------------------------------
# The author's Drago 3 XL file (OpenRocket 24.12, zip). Not in the public repo:
# these tests skip unless tests/fixtures/ork/drago_3_xl.ork is present.
# ---------------------------------------------------------------------------

L1_CONFIG = "2f8064f7-e396-4a05-ad29-3027df8ce291"   # "L1 cert flight" = AeroTech I229T
DROGUE_ID = "06ad14bd-8321-4ca5-9ce1-082f3ab123ca"
MAIN_ID = "c081947e-5837-44b9-a055-ced1d7a41897"


def test_drago_identity(drago):
    assert drago.name == "Drago 3 XL Cert"
    assert drago.file_format == "zip"
    assert drago.openrocket_version == "OpenRocket 24.12"
    assert drago.file_version == "1.10"
    assert [s.name for s in drago.stages] == ["Sustainer"]


def test_drago_geometry(drago):
    assert drago.reference_diameter_m == pytest.approx(0.0762)          # 3.0 in
    assert drago.overall_length_m == pytest.approx(0.381 + 0.55 + 0.0254 + 1.1176)


def test_drago_motor_configurations(drago):
    assert len(drago.motor_configs) == 10
    assert drago.default_config().motors[0].designation == "I284W"
    l1 = drago.config(L1_CONFIG)
    motor = l1.motors[0]
    assert (motor.manufacturer, motor.designation, motor.delay_s) == ("AeroTech", "I229T", 6.0)
    assert motor.diameter_m == pytest.approx(0.054)
    assert motor.mount_name == "Motor Tube"
    assert l1.label == "L1 cert flight: [I229T-6]"


def test_drago_recovery_devices(drago):
    drogue, main = drago.device(DROGUE_ID), drago.device(MAIN_ID)
    assert drogue.name == "Drogue Parachute" and drogue.kind == "parachute"
    assert drogue.diameter_m == pytest.approx(0.4572)                  # 18 in
    assert drogue.cd is None and drogue.cd_auto and drogue.effective_cd() == 0.8
    assert drogue.deploy.event == "apogee"
    assert main.diameter_m == pytest.approx(1.524)                     # 60 in
    assert main.deploy.event == "altitude"
    assert main.deploy.altitude_m == pytest.approx(182.88)             # 600 ft
    assert main.cd_area_m2() == pytest.approx(0.8 * math.pi * 1.524**2 / 4)


def test_drago_mass_overrides(drago):
    by_name = {o.component_name: o for o in drago.mass_overrides}
    assert by_name["Sustainer"].mass_kg == pytest.approx(3.3452437258)
    assert by_name["Booster"].mass_kg == pytest.approx(1.468)
    assert by_name["Fin Set"].cg_m == pytest.approx(0.146)
    assert not by_name["Booster"].includes_subcomponents


def test_drago_simulations(drago):
    assert [s.name for s in drago.simulations] == [
        "Simulation 3", "Simulation 4", "L1 Flight", "L2 Flight",
        "Simulation 5", "Simulation 6", "Simulation 7",
    ]
    sim = drago.simulation("L1 Flight")
    assert sim.status == "uptodate" and not sim.is_outdated
    assert sim.config_id == L1_CONFIG
    c = sim.conditions
    assert c.rail_length_m == pytest.approx(1.016)
    assert c.wind_model == "average"
    assert c.wind_speed_ms == pytest.approx(2.0)
    assert c.wind_from_deg == pytest.approx(90.0)        # stored as pi/2 radians
    assert c.launch_into_wind is True
    assert sim.summary.max_altitude_m == pytest.approx(137.23)
    assert sim.summary.rail_exit_velocity_ms == pytest.approx(7.418)
    assert sim.summary.optimum_delay_s == pytest.approx(4.437)


def test_drago_time_series(drago):
    branch = drago.simulation("Simulation 3").main_branch
    assert len(branch) == 330
    for key in ("time", "altitude", "vz", "az", "east", "north", "mass", "stability_cal",
                "wind_speed", "wind_direction", "air_density", "gravity"):
        assert branch.has(key), key
    assert branch.first_event_time("apogee") == pytest.approx(9.25)
    deployments = branch.events_of("recoverydevicedeployment")
    assert [e.source_id for e in deployments] == [DROGUE_ID, MAIN_ID]


def test_drago_has_no_problems(drago):
    assert not [i for i in drago.issues if i.severity in ("warning", "error")]


# ---------------------------------------------------------------------------
# OpenRocket's bundled examples: all must parse without crashing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=[p.stem for p in EXAMPLE_PATHS])
def test_openrocket_examples_parse(path):
    design = parse_ork_file(path)
    assert design.name
    assert design.file_format == "zip"
    for sim in design.simulations:
        if sim.has_time_series:
            assert sim.main_branch.has("time") and sim.main_branch.has("altitude")


def test_examples_present():
    assert len(EXAMPLE_PATHS) == 17


# ---------------------------------------------------------------------------
# Old format, missing fields, odd values
# ---------------------------------------------------------------------------


def test_legacy_gzip_file():
    design = parse_ork_bytes(gzip.compress(LEGACY_XML))
    assert design.file_format == "gzip"
    assert design.file_version == "1.0"
    assert design.name == "Legacy Rocket"
    assert design.reference_diameter_m == pytest.approx(0.025)
    streamer = design.recovery_devices[0]
    assert streamer.kind == "streamer" and streamer.deploy.event == "ejection"
    # OpenRocket's streamer formula: 0.034 * (0.025 + 0.025)/0.105 * (0.5 + 1)/0.5
    assert streamer.effective_cd() == pytest.approx(0.034 * (0.05 / 0.105) * 3.0)
    assert streamer.area_m2() == pytest.approx(0.025)
    sim = design.simulations[0]
    assert sim.is_outdated
    assert sim.conditions.wind_from_deg is None
    assert sim.main_branch.has("east")                 # mapped from "Position upwind"
    assert math.isnan(sim.main_branch.get("north")[-1])
    messages = " ".join(i.message for i in design.issues)
    assert "out of date" in messages
    assert "inferred from which way" in messages


def test_missing_name_and_chute_size_are_flagged_not_fatal():
    design = parse_ork_bytes(minimal_xml(name=None, chute_diameter=None), filename="MyRocket.ork")
    assert design.name == "MyRocket"
    fields = {i.field for i in design.issues}
    assert "rocket.name" in fields
    assert "recovery[Main].diameter" in fields
    assert "rocket.simulations" in fields
    assert design.recovery_devices[0].area_m2() is None


def test_plugged_motor():
    design = parse_ork_bytes(minimal_xml(delay="none"))
    motor = design.motor_configs[0].motors[0]
    assert motor.plugged and motor.delay_s is None
    assert motor.label == "I229T-P"


def test_auto_radius_with_value():
    design = parse_ork_bytes(minimal_xml(radius="auto 0.0381"))
    assert design.reference_diameter_m == pytest.approx(0.0762)


def test_per_config_deployment_override():
    override = ("<deploymentconfiguration configid='cfg1'><deployevent>altitude</deployevent>"
                "<deployaltitude>150</deployaltitude></deploymentconfiguration>")
    device = parse_ork_bytes(minimal_xml(deploy_override=override)).recovery_devices[0]
    assert device.deploy.event == "apogee"
    setting = device.deploy_for("cfg1")
    assert (setting.event, setting.altitude_m, setting.delay_s) == ("altitude", 150.0, 0.0)
    assert device.deploy_for("other-config").event == "apogee"


def test_simulation_without_flight_data_is_flagged():
    sims = ("<simulations><simulation status='notsimulated'><name>Sim A</name>"
            "<conditions><configid>cfg1</configid></conditions></simulation></simulations>")
    design = parse_ork_bytes(minimal_xml(sims=sims))
    assert not design.simulations[0].has_flight_data
    assert any("No saved flight data" in i.message for i in design.issues)


def test_summary_only_simulation_is_flagged():
    sims = ("<simulations><simulation status='uptodate'><name>Sim B</name>"
            "<conditions><configid>cfg1</configid></conditions>"
            "<flightdata maxaltitude='500.0' groundhitvelocity='6.0'/></simulation></simulations>")
    design = parse_ork_bytes(minimal_xml(sims=sims))
    sim = design.simulations[0]
    assert sim.summary.max_altitude_m == 500.0 and not sim.has_time_series
    assert any("Only summary values" in i.message for i in design.issues)


def test_damaged_xml_raises_format_error():
    with pytest.raises(OrkFormatError):
        parse_ork_bytes(b"<?xml version='1.0'?><openrocket><rocket><name>oops</rocket>")


@pytest.mark.parametrize(
    "text, expected",
    [("0.5", (0.5, False)), ("auto", (None, True)), ("auto 0.0381", (0.0381, True)),
     ("NaN", (None, False)), ("none", (None, False)), ("", (None, False)), (None, (None, False))],
)
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_parses_from_path_string():
    assert parse_ork_file(str(DUAL_PATH)).name == "Dual parachute deployment"
