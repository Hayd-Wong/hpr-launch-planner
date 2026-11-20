# .ork test fixtures

| File | Source | Notes |
|---|---|---|
| `openrocket_24.12/*.ork` | Example rockets bundled with OpenRocket 24.12 (`datafiles/examples/` in `OpenRocket-24.12.jar`) | GPL-3.0, (c) the OpenRocket contributors; zip format; 60 saved sims in total |

`Dual parachute deployment.ork` is the public reference rocket for the tests (drogue at
apogee, main at 500 ft).

Old-format (gzip), plain-XML, no-sims and outdated-sim cases are generated on the fly in
`tests/conftest.py` from these files or from small hand-written XML documents.

## Your own designs

Put private `.ork` files in `tests/fixtures/ork/private/` (git-ignored). The validation
script picks them up automatically:

```bash
.venv/bin/python scripts/validate_openrocket.py
```

The author's own Drago 3 XL design (`drago_3_xl.ork`) is not published; the tests that use
it are skipped when it's absent.
