import gzip

import pytest

from launchplanner.ork import OrkFormatError, load_ork_bytes, load_ork_file
from tests.conftest import DRAGO_PATH, inner_xml, make_zip


def test_zip_format_detected():
    loaded = load_ork_file(DRAGO_PATH)
    assert loaded.file_format == "zip"
    assert loaded.inner_name == "rocket.ork"
    assert loaded.xml.lstrip().startswith(b"<?xml")


def test_gzip_format_detected():
    xml = inner_xml(DRAGO_PATH)
    loaded = load_ork_bytes(gzip.compress(xml))
    assert loaded.file_format == "gzip"
    assert loaded.xml == xml


def test_plain_xml_detected():
    xml = inner_xml(DRAGO_PATH)
    loaded = load_ork_bytes(xml)
    assert loaded.file_format == "xml"
    assert loaded.xml == xml


def test_plain_xml_with_bom_and_whitespace():
    xml = b"\xef\xbb\xbf\n  " + inner_xml(DRAGO_PATH)
    assert load_ork_bytes(xml).file_format == "xml"


def test_zip_with_nonstandard_entry_name_and_decals():
    data = make_zip(inner_xml(DRAGO_PATH), name="Drago.ork", extra={"decals/fin.png": b"\x89PNG"})
    loaded = load_ork_bytes(data)
    assert loaded.inner_name == "Drago.ork"
    assert loaded.other_entries == ["decals/fin.png"]


@pytest.mark.parametrize(
    "data, fragment",
    [
        (b"", "empty"),
        (b"hello world", "doesn't look like an OpenRocket file"),
        (b"<?xml version='1.0'?><RockSimDocument></RockSimDocument>", "RockSim"),
        (b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", "isn't an OpenRocket design"),
        (b"\x1f\x8b\x08\x00garbage", "damaged"),
        (b"PK\x03\x04garbage", "damaged"),
    ],
)
def test_bad_files_rejected_with_clear_message(data, fragment):
    with pytest.raises(OrkFormatError, match=fragment):
        load_ork_bytes(data)


def test_zip_without_design_rejected():
    with pytest.raises(OrkFormatError, match="no rocket.ork"):
        load_ork_bytes(make_zip(b"just notes", name="readme.txt"))
