"""Open an OpenRocket .ork file in whichever container format it uses.

OpenRocket has written .ork files three ways over the years, all with the same
extension, so we detect the format from the first bytes ("magic numbers"):

  * ZIP archive holding ``rocket.ork`` (the XML) plus any decal images. Current
    versions, e.g. OpenRocket 24.12, write this.
  * gzip-compressed XML. Older versions (roughly 1.x to 15.03).
  * Plain uncompressed XML. Rare, but OpenRocket reads it, so we do too.
"""

from __future__ import annotations

import gzip
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ZIP_MAGIC = b"PK\x03\x04"
GZIP_MAGIC = b"\x1f\x8b"
UTF8_BOM = b"\xef\xbb\xbf"

# Refuse absurd decompressed sizes instead of exhausting memory (zip/gzip bombs).
MAX_XML_BYTES = 512 * 1024 * 1024


class OrkFormatError(ValueError):
    """The file cannot be read as an OpenRocket design. The message is user-facing."""


@dataclass
class LoadedOrk:
    xml: bytes
    file_format: str                      # "zip" | "gzip" | "xml"
    inner_name: str | None = None         # entry name inside a zip
    other_entries: list[str] = field(default_factory=list)  # e.g. decal images


def load_ork_file(path: str | Path) -> LoadedOrk:
    return load_ork_bytes(Path(path).read_bytes())


def load_ork_bytes(data: bytes) -> LoadedOrk:
    if not data:
        raise OrkFormatError("The file is empty.")
    if data.startswith(ZIP_MAGIC):
        return _from_zip(data)
    if data.startswith(GZIP_MAGIC):
        xml = _gunzip(data)
        _check_openrocket_xml(xml)
        return LoadedOrk(xml=xml, file_format="gzip")
    if _looks_like_xml(data):
        _check_openrocket_xml(data)
        return LoadedOrk(xml=data, file_format="xml")
    raise OrkFormatError(
        "This doesn't look like an OpenRocket file (expected a zip archive, gzip data, or XML)."
    )


def _from_zip(data: bytes) -> LoadedOrk:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise OrkFormatError(f"The .ork zip archive is damaged: {exc}") from exc
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        # Preference order: the standard entry name, any *.ork entry, then any XML entry.
        chosen = next((i for i in infos if i.filename.lower() == "rocket.ork"), None)
        if chosen is None:
            chosen = next((i for i in infos if i.filename.lower().endswith(".ork")), None)
        if chosen is None:
            for info in infos:
                with zf.open(info) as fh:
                    head = fh.read(4096)
                if _looks_like_xml(head) and b"<openrocket" in head:
                    chosen = info
                    break
        if chosen is None:
            if any(n.lower().endswith(".rkt") for n in names):
                raise OrkFormatError(
                    "This archive holds a RockSim .rkt design. Open it in OpenRocket and save it as .ork."
                )
            raise OrkFormatError("The zip archive has no rocket.ork entry inside it.")
        if chosen.file_size > MAX_XML_BYTES:
            raise OrkFormatError("The design inside the archive is unreasonably large.")
        xml = zf.read(chosen)
    if xml.startswith(GZIP_MAGIC):  # never seen in the wild, but cheap to support
        xml = _gunzip(xml)
    _check_openrocket_xml(xml)
    others = [n for n in names if n != chosen.filename]
    return LoadedOrk(xml=xml, file_format="zip", inner_name=chosen.filename, other_entries=others)


def _gunzip(data: bytes) -> bytes:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            xml = gz.read(MAX_XML_BYTES + 1)
    except (OSError, EOFError) as exc:
        raise OrkFormatError(f"The gzip-compressed .ork file is damaged: {exc}") from exc
    if len(xml) > MAX_XML_BYTES:
        raise OrkFormatError("The design inside the gzip file is unreasonably large.")
    return xml


def _looks_like_xml(data: bytes) -> bool:
    if data.startswith(UTF8_BOM):
        data = data[len(UTF8_BOM):]
    return data.lstrip()[:1] == b"<"


def _check_openrocket_xml(xml: bytes) -> None:
    head = xml[:8192]
    if b"<openrocket" in head:
        return
    if b"<RockSimDocument" in head:
        raise OrkFormatError(
            "This is a RockSim (.rkt) design. Open it in OpenRocket and save it as .ork."
        )
    raise OrkFormatError("The file contains XML, but it isn't an OpenRocket design.")
