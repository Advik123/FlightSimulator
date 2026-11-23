# F-22 Raptor Flight Simulator

Python flight simulator: Panda3D rendering, JSBSim flight dynamics, real DEM terrain,
and an animated F-22 glTF model (`F-22 Model/F22_Raptor_v3.glb`).

## Controls

| Key | Action |
|---|---|
| W / Up | Nose down |
| S / Down | Nose up |
| A / D | Roll left / right |
| Q / E | Yaw left / right |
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
| `[location]` | `name`, `origin_lat`, `origin_lon`, `dem_path` |
| `[start]` | `lat`, `lon` (default: origin), `alt_msl_m`, `heading_deg`, `speed_kts`, `on_runway` |
| `[graphics]` | `width`, `height`, `fullscreen`, `terrain_size_m`, `view_distance_m` |
| `[flight]` | `jsbsim_model`, `rate_hz` |
| `[input]` | `joystick`, `mouse_flight` |
| `[model]` | `glb_path` |

With `on_runway = false` (default) you start airborne at `alt_msl_m` (1500 m) doing
`speed_kts` (250). With `on_runway = true` you start parked on the ground at the start point.

## Changing location

1. Fetch a DEM: `.venv\Scripts\python data\fetch_dem.py --lat <LAT> --lon <LON> --size-km 40 --res-m 30 --out data/sample_dem.tif`.
2. Edit `[location]` `origin_lat` / `origin_lon` (and `name`) in `config.toml`.
   (or point `dem_path` at your own GeoTIFF).
3. Optionally set `[start]` `lat`/`lon`/`heading_deg`; they default to the origin.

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

## Known caveats

- Subsystems that fail to import are replaced by minimal fallbacks (flat ground, kinematic
  flight, keyboard-only input, no HUD/animation); check the startup log line.
- Terrain is a single 3DEP DEM tile; outside it the terrain is clamped/procedural.
- Flight model is the bundled JSBSim F-22 (patched `f22.xml` in `f22sim/jsbsim_data`);
  handling is approximate.
- `requirements.txt` also lists `pytest` (dev) and `rasterio` (DEM loading).
