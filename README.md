# HPR Launch Planner

A launch-day planning tool for high-power rocket flights. It reads the rocket you designed
in OpenRocket, pulls the forecast for the pad, and predicts:
- rail-exit speed and angle of attack
- weathercocking
- drift on the way down and where the rocket lands

It then checks all of that against go/no-go rules and gives you GO / CAUTION / NO-GO for
every hour of your launch window, with a satellite map and a one-page report.

The default site is the Champlain Region Model Rocket Club (CRMRC) field on Maquam Shore Rd,
St. Albans, VT. Other sites can be added.

> **Planning aid only.** This tool is not a replacement for the Range Safety Officer (RSO),
> the NAR/TRA safety codes, the site's waiver, or your own judgment at the pad. Predictions
> are estimates and can be wrong. The RSO's call at the field is final.

## Setup

Needs Python 3.11 or newer (developed on 3.12) and an internet connection for the forecast
and map imagery. No API keys or paid services.

```bash
cd ~/hpr-launch-planner
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv/bin/streamlit run app.py
```

It opens at http://localhost:8501. Stop it with Ctrl+C in the terminal. If you edit any Python
file, restart the app: Streamlit doesn't reload the `launchplanner` package by itself.

## First time through

1. **Sites**: set the CRMRC pad's real latitude/longitude (right-click the pad in Google Maps
   to copy them), the field elevation, and the rail lengths you have. Untick the
   "placeholder" boxes, draw the hazards (see below), and press **Save site**.
2. **Rocket library**: upload your `.ork`. In OpenRocket, run each simulation and save the
   file first, so the planner can use the sim's measured descent rates. Uploading a file
   with the same rocket name saves it as the next version, and **Compare versions** shows
   what changed.
3. **Plan launch**: pick the rocket, motor configuration, simulation, rail, date and hours.
   Then press **Fetch forecast** (or switch to **Field measurement** and type the wind you
   measure). You get:
   - GO / CAUTION / NO-GO with the reasons
   - the map
   - every check
   - an hour-by-hour table with the best hour starred
   - **Create one-page report** (PDF + PNG for the DSC checklist)
   - **Save this hour to the flight log**
4. **Flight log**: after flying, enter the altimeter apogee and where it landed (paste GPS
   coordinates or click the map). The page shows predicted vs. actual. Once you have flights
   logged, **Suggest tuning** reruns them and suggests per-rocket correction factors.

A forecast you fetch at home is saved, so the Plan page still works at the field without
signal. It shows how old the forecast is.

## How to add a site

On the **Sites** page choose **+ Add a new site**, give it a name and pad coordinates, then
fill in the elevation, waiver ceiling (AGL or MSL), rails and hazards and press **Save site**.

Or copy `config/sites/crmrc.json` to a new file in `config/sites/` and edit it. Values are
in feet:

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

Each hazard is a GeoJSON feature with a kind (water, road, trees, building, powerline,
other) and two distances measured from the predicted landing point:
- `warn_ft`: closer than this gives CAUTION.
- `fail_ft`: closer than this, or landing inside an area, gives NO-GO.

The defaults per kind are placeholders. Set them to what your club and RSO expect.

To shape one on the **Sites** page:
- **Draw**: use the tools on the map's left edge. Draw a line for a road or shoreline, an area
  for the lake, trees or a building, or a marker for a point. Pick the hazard in the list and
  press **Use the shape I just drew**.
- **Type coordinates**: open **Type coordinates instead** and enter one `latitude, longitude`
  per line.
- **Import / export**: the buttons under the map read and write GeoJSON, so you can trace
  hazards in another mapping tool and bring them in.

Draw the lake as an area, not just a shoreline line, so that landing in the water counts as
"inside". Press **Save site** when you're done.

## The model

All math is SI inside, and the UI shows feet, mph and ft/s. The equations are commented in
the code.

- **Wind profile**: the NWS hourly forecast gives the 10 m wind. Open-Meteo gives the 80, 120
  and 180 m winds and the pressure levels, each placed at its geopotential height minus the
  field elevation, up past apogee.
  - Winds are interpolated as east/north components vs. height.
  - A measured field wind is blended into the forecast near the ground and tapers out by
    about 1,000 ft.
  - Air density comes from the ISA atmosphere, using the forecast surface temperature and
    pressure.
- **Rail exit**: `v_exit = v(s = L_rail)` from the sim's speed vs. distance travelled, so it
  works for any rail. The angle of attack is `alpha = atan(W / v_exit)`, for sustained wind
  and for gusts.
- **Descent drag, measured from the sim**: after deployment OpenRocket moves the rocket as a
  point mass with drag on its air-relative velocity. The sim's vertical acceleration
  therefore gives `beta = sum(Cd*A)/m = 2*(a_z + g) / (rho*|v_rel|*|v_z|)` for each recovery
  phase. On every sim tested this matches the chute sizes × Cd ÷ mass. The steady rate
  follows as `v_t(h) = sqrt(2*g / (rho(h)*beta))`. Files without usable sims fall back to
  chute size, Cd and mass, labelled as estimates.
- **Weathercocking**: calibrated from the sim. `k = (upwind apogee offset) / V_sim` gives
  the apogee offset at your wind, using the ascent-time-weighted mean wind. The rocket's
  horizontal speed at apogee is calibrated the same way. With sims at two or more winds,
  `k1*V + k2*V^2` is fitted. The app warns when your wind is more than 2× the sim's.
- **Descent: layer model** (your spec): `t_i = dh / v_t(h_i)` and `drift_i = W(h_i) * t_i`,
  with layer edges at every deploy altitude.
- **Descent: full model** (the default): `dv/dt = -g z - (rho*beta/2) * |v - W| * (v - W)`,
  integrated with RK4 from the apogee state. It reduces to the layer model in steady descent.
  It also captures two effects the layer model misses:
  - The speed transients: a lag of `dt = (v_t/g) * ln(2 / (1 + v0/v_t))` after each speed
    change.
  - The upwind carry: about 1 to 1.6 × `u0 * v_t / g` of extra upwind travel after apogee.
- **Go / no-go checks**: thresholds are editable on the Settings page, and each one cites
  its basis. Any FAIL gives NO-GO. Any WARN, or a required check with no data, gives
  CAUTION. Hazard checks use the predicted landing point.

## Validation

```bash
.venv/bin/python -m pytest -q                      # 258 tests, no network needed
.venv/bin/python -m pytest -q -m network           # also hit the live weather services
.venv/bin/python scripts/validate_openrocket.py    # model vs. OpenRocket landing points
.venv/bin/python scripts/validate_openrocket.py path/to/your.ork
```

- **Model vs. OpenRocket**: the comparison reruns the model with each sim's own wind and
  measures the distance to OpenRocket's landing point. It covers 67 sims: your Drago 3 XL
  plus the 17 example rockets bundled with OpenRocket 24.12. The full model lands within
  15.5 ft on every one, and within 5.1 ft on all seven Drago sims. The layer model alone
  misses six of the seven Drago sims by more than 50 ft.
- **Hand calculations**: the constant-wind case (767.6 ft) and the wind-shear case
  (638.0 ft) are tests.
- **Exact solutions**: the quadratic-drag free fall and the main-opening transient are
  checked against their closed forms.

## Project layout

```
app.py                     Streamlit entry point
ui/                        pages: plan, library, flight log, sites, settings
launchplanner/
  ork/                     .ork loader (zip/gzip/xml), parser, flight-data analysis
  model/                   rail exit, weathercocking, descent, prediction, validation
  weather/                 NWS, Open-Meteo, merge + manual wind, on-disk cache
  sites.py geometry.py     sites and hazard distances
  checks.py planner.py     go/no-go rules, hour-by-hour planning
  library.py manual.py     rocket library (SQLite), versions, hand entry
  flightlog.py             predicted vs. actual, tuning
  mapview.py tiles.py report.py   Folium map, static imagery, PDF/PNG report
config/                    sites, thresholds, app settings (your edits live here)
data/                      rocket library, original .ork files, saved forecasts (not in git)
tests/                     tests and fixtures (your Drago file, OpenRocket examples, weather)
```

## Data and privacy

Everything stays on your computer except three kinds of request:
- **NWS and Open-Meteo forecasts**: these receive the pad coordinates.
- **Map tiles**: requested from Esri (World Imagery and road labels) and OpenStreetMap.
- **Your contact, only if you add one**: NWS asks API users to identify themselves, so the
  Settings page can add an email or website to the User-Agent. Nothing personal is sent by
  default.

Streamlit's usage statistics are turned off in `.streamlit/config.toml`. Esri imagery is
used with attribution under Esri's terms.

## Limitations

- **No Monte Carlo or landing ellipse**, by choice. Hazard distances are measured from the
  predicted landing point, and the per-hazard distances are your margin.
- **Weathercocking scales linearly** from the sim's wind unless you save sims at several
  winds.
- **Sustainer only**: multi-stage boosters and separated payloads are parsed but not planned.
- **Ascent and drag**: the ascent path isn't simulated (apogee position comes from the
  calibration), and body drag during descent is ignored except during a deployment delay.
- **RockSim**: `.rkt` files aren't read. Open them in OpenRocket and save as `.ork`.
