# HPR Launch Planner

[![tests](https://github.com/Hide-In-Minion/hpr-launch-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/Hide-In-Minion/hpr-launch-planner/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A launch-day planning tool for high-power rocket flights. It reads the rocket you designed in
OpenRocket and pulls the forecast for the pad. From those it predicts:
- rail-exit speed and angle of attack
- weathercocking
- descent drift and where the rocket lands

It checks all of that against go/no-go rules and gives you **GO / CAUTION / NO-GO** for every
hour of your launch window. You also get a satellite map and a one-page report.

It runs on your own computer (Mac, Windows or Linux) in your web browser. It needs no account,
no API keys and no paid services. The default site is the Champlain Region Model Rocket Club
(CRMRC) field on Maquam Shore Rd, St. Albans, VT. You can add your own field in a few minutes.

> **Planning aid only.** This tool is not a replacement for the Range Safety Officer (RSO),
> the NAR/TRA safety codes, the site's waiver, or your own judgment at the pad. Predictions
> are estimates and can be wrong. The RSO's call at the field is final.

## What it does

- **Imports OpenRocket designs (.ork)**, new zip files and old gzip ones. It reads motors,
  recovery devices, mass overrides and every saved simulation, including the time series,
  and flags missing fields so you can fill them in.
- **Measures descent rates and weathercocking from your saved sims** instead of guessing, and
  re-estimates rail-exit speed for whichever rail you pick.
- **Pulls the forecast:** the NWS hourly forecast and observations for the surface, and
  Open-Meteo pressure-level winds up past apogee. You can also type in the wind you measure at
  the field. Forecasts are saved, so it works without signal at the pad.
- **Runs the go/no-go checks:** wind and gusts (NAR HPR limit), clouds vs. apogee and
  visibility (FAR 101.25), precipitation and thunder, waiver ceiling, rail-exit speed and
  angle of attack, stability, motor delay vs. apogee, ground-hit speed, and distance from the
  predicted landing point to each hazard you've drawn.
- **Rocket library:** keeps a version history (compare a bigger main or a new motor), lets you
  enter rockets without an .ork by hand, and keeps a **flight log** of predicted vs. actual.
  The log suggests tuning factors from your real flights.

## Download and run

You don't need to know any programming.

1. **Install Python 3.11 or newer** from [python.org/downloads](https://www.python.org/downloads/).
   On Windows, tick **"Add python.exe to PATH"** in the installer.
2. **Download the planner.** On this GitHub page, click the green **Code** button, choose
   **Download ZIP**, and unzip it wherever you like. Git users can run
   `git clone https://github.com/Hide-In-Minion/hpr-launch-planner.git` instead.
3. **Start it.**
   - **Mac:** double-click `run.command`. The first time, macOS may refuse to open it; if so,
     right-click it, choose **Open**, then **Open** again.
   - **Windows:** double-click `run.bat`.
   - **Linux** (or a Mac terminal): open a terminal in the folder and run `bash run.sh`.

The first start sets up a private Python environment in the `.venv` folder and installs what
the planner needs, which takes a few minutes. Later starts take seconds. The app then opens in
your browser at **http://localhost:8501**. To stop it, close the terminal window or press
**Ctrl+C** in it.

## First time through

1. **Sites**: pick CRMRC or add your own field.
   - Set the pad's latitude/longitude: in Google Maps, right-click the pad to copy them.
   - Set the field elevation, waiver ceiling and the rails you have.
   - Untick the "placeholder" boxes and draw the hazards (see below).
   - Press **Save site**.
2. **Rocket library**: upload your `.ork`. In OpenRocket, **run each simulation and save the
   file first**, so the planner can use the sim's measured descent rates. Uploading a file
   with the same rocket name saves it as the next version, and **Compare versions** shows what
   changed.
3. **Plan launch**: pick the rocket, motor configuration, simulation, rail, date and hours.
   Then press **Fetch forecast**, or switch to **Field measurement** and type in the wind you
   measure. You get:
   - GO / CAUTION / NO-GO with the reasons
   - the map
   - every check
   - an hour-by-hour table with the best hour starred
   - **Create one-page report** (PDF + PNG, for a Design Safety Committee checklist)
   - **Save this hour to the flight log**
4. **Flight log**: after flying, enter the altimeter apogee and where the rocket landed (paste
   GPS coordinates or click the map). The page compares predicted with actual. Once you've
   logged a few flights, **Suggest tuning** reruns them and proposes correction factors for
   that rocket.

## How to add a site

On the **Sites** page choose **+ Add a new site**, give it a name and pad coordinates, then fill
in the elevation, waiver ceiling (AGL or MSL), rails and hazards and press **Save site**.

Or copy `config/sites/crmrc.json` to a new file in `config/sites/` and edit it. Values are in
feet:

```json
{
  "id": "my-field",
  "name": "My Field",
  "timezone": "America/New_York",
  "elevation_ft": 450, "elevation_placeholder": false,
  "waiver_ceiling_ft": 8000, "waiver_reference": "AGL",
  "magnetic_declination_deg": -14.0,
  "pads": [{"name": "Pad 1", "lat": 44.0000, "lon": -73.0000, "placeholder": false}],
  "rails": [{"name": "8 ft 1010 rail", "length_ft": 8}],
  "hazards": {"type": "FeatureCollection", "features": []}
}
```

## How to update hazards

Each hazard is a GeoJSON feature with a kind (water, road, trees, building, powerline, other)
and two distances measured from the predicted landing point:
- `warn_ft`: closer than this gives CAUTION.
- `fail_ft`: closer than this, or landing inside an area, gives NO-GO.

The defaults per kind are placeholders. Set them to what your club and RSO expect.

To shape a hazard on the **Sites** page:
- **Draw** with the tools on the map's left edge: a line for a road or shoreline, an area for
  a lake, trees or a building, or a marker for a single point. Then pick the hazard and press
  **Use the shape I just drew**.
- **Type coordinates**: open **Type coordinates instead** and enter one `latitude, longitude`
  per line.
- **Import / export**: the buttons under the map read and write GeoJSON, so you can trace
  hazards in another mapping tool and bring them in.

Draw water as an area, not just a shoreline line, so that landing in it counts as "inside".
Press **Save site** when you're done.

## The model

All math is SI inside, and the app shows feet, mph and ft/s. The equations are commented in the
code.

- **Wind profile**:
  - The NWS hourly forecast gives the 10 m wind.
  - Open-Meteo gives the 80, 120 and 180 m winds and the pressure levels, each placed at its
    geopotential height minus the field elevation, up past apogee.
  - Winds are interpolated as east/north components against height.
  - A wind you measure at the field is blended into the forecast near the ground and tapers
    out by about 1,000 ft.
  - Air density comes from the ISA atmosphere, using the forecast surface temperature and
    pressure.
- **Rail exit**: `v_exit = v(s = L_rail)` is read from the sim's speed against distance
  travelled, so it works for any rail. The angle of attack is `alpha = atan(W / v_exit)`, for
  sustained wind and for gusts.
- **Descent drag, measured from the sim**: after deployment, OpenRocket moves the rocket as a
  point mass with drag on its air-relative velocity. The sim's vertical acceleration
  therefore gives `beta = sum(Cd*A)/m = 2*(a_z + g) / (rho*|v_rel|*|v_z|)` for each recovery
  phase. This matches chute size × Cd ÷ mass on every sim tested. The steady rate follows as
  `v_t(h) = sqrt(2*g / (rho(h)*beta))`. Without usable sims, the planner falls back to chute
  size, Cd and mass, and labels the result as an estimate.
- **Weathercocking**: calibrated from the sim as `k = (upwind apogee offset) / V_sim`. The
  rocket's horizontal speed at apogee is calibrated the same way. Both are scaled to your
  wind using the ascent-time-weighted mean wind. With sims at two or more winds, the planner
  fits `k1*V + k2*V^2`. The app warns when your wind is more than 2× the sim's.
- **Descent, layer model**: `t_i = dh / v_t(h_i)` and `drift_i = W(h_i) * t_i`, with layer
  edges at every deploy altitude.
- **Descent, full model** (the default): `dv/dt = -g z - (rho*beta/2) * |v - W| * (v - W)`,
  integrated with RK4 from the apogee state. In steady descent it reduces to the layer model.
  It also captures two effects the layer model misses:
  - the lag of `dt = (v_t/g) * ln(2 / (1 + v0/v_t))` after each speed change
  - the upwind carry after apogee, about 1 to 1.6 × `u0 * v_t / g`
- **Go / no-go**: thresholds are editable on the Settings page, and each one cites its basis.
  Any FAIL gives NO-GO. Any WARN, or a required check with no data, gives CAUTION. Hazard
  distances are measured from the predicted landing point.

## Validation

- **Model vs. OpenRocket**: the model is rerun on each saved sim with that sim's own wind, and
  the distance from its landing point to OpenRocket's is measured. Across the 60 sims in the
  17 example rockets bundled with OpenRocket 24.12, the full model lands within **15.5 ft**
  every time. The steady-descent layer model alone misses by up to 140 ft (49 of 60 within
  50 ft).
- **The author's own design**: on a 3 in HPR rocket with dual deploy (not included in this
  repository), all seven sims land within 5.1 ft.
- **Hand calculations**: the constant-wind case (767.6 ft) and the wind-shear case (638.0 ft)
  are tests.
- **Exact solutions**: the quadratic-drag free fall and the main-opening transient are checked
  against their closed forms.

Run the comparison on your own designs:

```bash
.venv/bin/python scripts/validate_openrocket.py path/to/your_rocket.ork
```

## For developers

```bash
python3 -m venv .venv                          # Windows: py -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py       # Windows: .venv\Scripts\python -m streamlit run app.py
.venv/bin/python -m pytest -q                  # 230+ tests, no network needed
.venv/bin/python -m pytest -q -m network       # also hit the live weather services
```

GitHub Actions runs the tests on Linux, macOS and Windows for every push. After editing Python
files, restart the app: Streamlit doesn't reload the `launchplanner` package by itself.

```
app.py                     Streamlit entry point
ui/                        pages: plan, library, flight log, sites, settings
launchplanner/
  ork/                     .ork loader (zip/gzip/xml), parser, flight-data analysis
  model/                   rail exit, weathercocking, descent, prediction, validation
  weather/                 NWS, Open-Meteo, merge + measured wind, on-disk cache
  sites.py geometry.py     sites and hazard distances
  checks.py planner.py     go/no-go rules, hour-by-hour planning
  library.py manual.py     rocket library (SQLite), versions, hand entry
  flightlog.py             predicted vs. actual, tuning
  mapview.py tiles.py report.py   Folium map, static imagery, PDF/PNG report
config/                    sites, thresholds, app settings
data/                      your rocket library, original .ork files, saved forecasts (not in git)
tests/                     tests and fixtures (OpenRocket example rockets, recorded weather)
run.command run.bat run.sh one-click launchers
```

## Data and privacy

Everything stays on your computer except three kinds of request:
- **Forecasts:** the NWS and Open-Meteo requests include the pad coordinates.
- **Map tiles:** these come from Esri (World Imagery and road labels) and OpenStreetMap.
- **Your contact, only if you add one:** NWS asks API users to identify themselves, so the
  Settings page can add an email or website to the request header. Nothing personal is sent
  by default.

Your rockets, sites and flight log live in `data/` and `config/`; `data/` is excluded from git.
Streamlit's usage statistics are turned off in `.streamlit/config.toml`. Esri imagery is used
with attribution under Esri's terms.

## Limitations

- **No Monte Carlo or landing ellipse:** hazard distances are measured from the predicted
  landing point, and the per-hazard distances are your margin.
- **Weathercocking** scales linearly from the sim's wind unless you save sims at several winds.
- **Sustainer only:** multi-stage boosters and separated payloads are read but not planned.
- **Ascent path:** apogee position comes from the weathercocking calibration rather than a
  simulated climb.
- **Body drag in descent** is ignored except during a deployment delay.
- **RockSim:** `.rkt` files aren't read. Open them in OpenRocket and save as `.ork`.

## License

MIT; see [LICENSE](LICENSE). The example rockets in `tests/fixtures/ork/openrocket_24.12/` come
from OpenRocket and are GPL-3.0, included unmodified as test data.
