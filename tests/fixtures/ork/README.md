# .ork test fixtures

| File | Source | Notes |
|---|---|---|
| `drago_3_xl.ork` | Hayden's own design ("Drago 3 XL Cert"), OpenRocket 24.12 | zip format, 10 motor configs, 7 up-to-date sims |
| `openrocket_24.12/*.ork` | Example rockets bundled with OpenRocket 24.12 (`datafiles/examples/` in `OpenRocket-24.12.jar`) | GPL-3.0, (c) the OpenRocket contributors; all zip format |

Old-format (gzip), plain-XML, no-sims, and outdated-sim cases are generated
on the fly in `tests/conftest.py` from these files or from small hand-written
XML documents, so no extra files need to be downloaded.
