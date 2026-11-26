# Flight Simulator (F-16 default, F-22 legacy)

Python flight simulator: Panda3D rendering, JSBSim flight dynamics, real DEM terrain,
and an aircraft visual that follows `[flight] jsbsim_model`: a procedural F-16 stand-in by
default, or the animated F-22 glTF model (`F-22 Model/F22_Raptor_v3.glb`) for `"f22"`.

## Controls

| Key | Action |
|---|---|
| W / Up | Nose down |
| S / Down | Nose up |
| A / D | Roll left / right |
| Q / E | Yaw left / right |
| `[` / `]` or Home / End | Pitch trim down / up |
| Shift / + | Throttle up |
| Ctrl / - | Throttle down |
| Tab | Afterburner |
| G | Gear up/down |
| B | Brakes (hold) |
| V | Speedbrake |
| P | Pause |
| R | Reset to start |
| C | Cycle camera: chase / cockpit / orbit |
| H | Toggle HUD |
| Esc | Quit |

Joystick / gamepad is supported (`[input] joystick = true`).
Orbit camera: drag with the left mouse button, mouse wheel zooms.

## Configuration (`config.toml`)

All keys are optional; missing ones use defaults.

| Section | Keys |
|---|---|
| `[location]` | `name`, `origin_lat`, `origin_lon`, `dem_path`, `runway`, `runway_heading_deg`, `runway_length_m`, `runway_width_m` |
| `[start]` | `lat`, `lon` (default: origin), `alt_msl_m`, `heading_deg`, `speed_kts`, `on_runway` |
| `[graphics]` | `width`, `height`, `fullscreen`, `terrain_size_m`, `view_distance_m` |
| `[flight]` | `jsbsim_model` (`"f16"` default, or `"f22"` legacy), `rate_hz` |
| `[input]` | `joystick`, `mouse_flight` |
| `[model]` | `glb_path` |

With `on_runway = false` (default) you start airborne at `alt_msl_m` (1500 m) doing
`speed_kts` (250). With `on_runway = true` you start parked on the ground at the start point.

## Changing location

Default field: **Edwards AFB, CA (KEDW)** — main runway **04R/22L** (concrete), with
`data/edwards_dem.tif` (~80×80 km USGS 3DEP at ~30 m/pixel). Nellis sample tile kept as
`data/nellis_dem.tif`.

1. Fetch a DEM: `.venv\Scripts\python data\fetch_dem.py --lat <LAT> --lon <LON> --size-km 80 --res-m 30 --out data/edwards_dem.tif` (USGS `exportImage` often returns HTTP 500 above ~80 km at 30 m; reduce `size-km` or raise `res-m` if needed).
2. Set `[location]` `origin_lat` / `origin_lon` at the runway centre, `dem_path`, and runway keys (`runway`, `runway_heading_deg`, `runway_length_m`, `runway_width_m`) so the blended strip matches the real pavement on the DEM.
3. Set `[start]` `lat`/`lon`/`heading_deg` for the threshold (defaults to origin). Use `on_runway = true` for a ground start; airborne values can stay commented in `config.toml`.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

Tests run headless (no window required).

## Coordinates

Panda3D world is Z-up metres in a local tangent plane at the origin: +X east, +Y north,
+Z up (MSL). The aircraft nose points along +Y at HPR (0,0,0); `model.py` verifies this and
adds a correction node if the glb differs.

## Diagnostics

- Startup logs `Subsystems loaded: {...}` showing which implementations are active
  (real modules vs `f22sim/fallbacks.py`).
- `main.py --smoke`: offscreen scripted checks (runway sit/takeoff/climb/gear retract,
  airborne trim hold, camera cycle, HUD update) and writes `screenshots_integration_*.png`.
- `main.py --frames N`: windowed run of N frames, prints average FPS, 1%-low and RAM.

## Visuals

Terrain, sky, and haze are drawn to match the DEM you are flying over.

After you change location or `[location] dem_path`, download aerial imagery for that
DEM (same geographic bounding box, no API key). The script tries USGS National Map
NAIP, then USGS Imagery Only. Some military fields (including Edwards) are painted
over with a solid disk in those services, so it then uses the public Esri World
Imagery export, still with no API key:

```powershell
.venv\Scripts\python tools\fetch_imagery.py
```

The script writes `<dem_stem>_imagery.jpg` next to the GeoTIFF (for example
`data/edwards_dem_imagery.jpg`). Restart the sim and the photo is draped on the
mesh, with a repeating detail grain so it does not look flat up close. If that
file is missing, the terrain uses a procedural desert splat (playa, sand, scrub,
and rock blended by elevation and slope) plus the same detail grain. The runway
quad is drawn on top of either surface.

Optional `[graphics]` keys — every one has a default, so `config.toml` does not
need them:

| Key | Default | Role |
|---|---|---|
| `sun_heading_deg` | `40` | Directional-light heading (Panda HPR). Light travels this way; the sun disc is opposite it |
| `sun_pitch_deg` | `-32` | Directional-light pitch. Negative aims the light downward |
| `sun_color` | `[1.55, 1.38, 1.15]` | Sun light on the jet |
| `ambient_color` | `[0.88, 0.85, 0.78]` | Ambient light on the jet |
| `fill_color` | `[0.55, 0.58, 0.64]` | Opposite fill light so the shadowed side of the jet is visible |
| `aircraft_exposure` | `2.6` | Brightness scale on the aircraft only (stealth paint is very dark) |
| `horizon_color` | `[0.83, 0.71, 0.56]` | Sky color at the horizon |
| `zenith_color` | `[0.26, 0.48, 0.84]` | Sky color at the zenith |
| `fog_color` | `[0.83, 0.71, 0.56]` | Haze the terrain and the jet fade toward |
| `fog_start_ratio` | `0.12` | Haze start, as a fraction of `view_distance_m` |
| `fog_end_ratio` | `0.96` | Haze fully opaque, as a fraction of `view_distance_m` |
| `terrain_sun_color` | `[1.08, 0.98, 0.84]` | Sun tint used by the procedural terrain shader |
| `terrain_ambient` | `[0.50, 0.46, 0.40]` | Ambient used by the procedural terrain shader |
| `detail_strength` | `0.18` | Strength of the close-up detail grain (0..1) |
| `imagery` | `true` | Set `false` to force the procedural splat even when a sidecar image exists |
| `contact_shadow` | `true` | Soft ground shadow under the jet while it is on the runway |

`view_distance_m` still sets how far the haze reaches and how large the sky dome is.

## Known caveats

- Subsystems that fail to import are replaced by minimal fallbacks (flat ground, kinematic
  flight, keyboard-only input, no HUD/animation); check the startup log line.
- Terrain is a single 3DEP DEM tile; outside it the terrain is clamped/procedural.
- Flight dynamics and fly-by-wire control laws default to JSBSim's official built-in
  **F-16A** (`aircraft/f16` from the `jsbsim` package, including its G-load/alpha/roll-rate/yaw
  FCS and F100-PW-229 turbine). The F-16 visual is the procedural stand-in in
  `f22sim/f16_model.py`; its gear contacts come from the JSBSim F-16 gear table, so the wheels
  sit on the same contact points the FDM uses. The legacy bundled community F-22 model
  (`f22sim/jsbsim_data/aircraft/f22/f22.xml`) and its glTF visual are retained and can be
  selected via `[flight] jsbsim_model = "f22"` in `config.toml`.
- `requirements.txt` also lists `pytest` (dev) and `rasterio` (DEM loading).
