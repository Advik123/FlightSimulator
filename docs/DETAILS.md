# F-22 Raptor Flight Simulator

Python flight simulator: Panda3D rendering, JSBSim flight dynamics, a flat placeholder
terrain, and an animated F-22 glTF model (`F-22 Model/F22_Raptor_v3.glb`).

The terrain is a flat placeholder at the Edwards AFB runway elevation. It is a stopgap
while the flight model is tuned on level ground; a real terrain will be reworked later
behind the same interface (see [Terrain](#terrain-flat-placeholder)).

## Controls

| Key | Action |
|---|---|
| W / Up | Nose down |
| S / Down | Nose up |
| A / D | Roll left / right |
| Q / E | Yaw left / right |
| `[` / `]` or Home / End | Pitch trim down / up |
| T | Toggle 1-G pitch autotrim (default on) |
| Y | Toggle roll (bank) hold (default on) |
| Shift / + | Throttle up |
| Ctrl / - | Throttle down |
| Tab | Afterburner |
| G | Gear up/down (locked down while on the ground) |
| B | Brakes (hold) |
| V | Speedbrake |
| P | Pause |
| R | Reset to start |
| C | Cycle camera: chase / cockpit / orbit |
| H | Toggle HUD |
| M | Mute all sound; sonic boom visuals still play |
| Esc | Quit |

Joystick / gamepad is supported (`[input] joystick = true`).
Orbit camera: drag with the left mouse button, mouse wheel zooms.

## Configuration (`config.toml`)

All keys are optional; missing ones use defaults.

| Section | Keys |
|---|---|
| `[location]` | `name`, `origin_lat`, `origin_lon`, `runway`, `runway_heading_deg`, `runway_length_m`, `runway_width_m` (the runway keys only set the ground-roll physics strip, see below) |
| `[start]` | `lat`, `lon` (default: origin), `alt_msl_m`, `heading_deg`, `speed_kts`, `on_runway` |
| `[terrain]` | `flat_elevation_m` (default `702.0`, Edwards runway 04R) |
| `[graphics]` | `width`, `height`, `fullscreen` (plus the optional visual keys below) |
| `[effects]` | `smoke`, `afterburner_glow` (visual only; see `f22sim/effects.py`) |
| `[flight]` | `jsbsim_model` (`"f16"` default, or `"f22"` legacy), `rate_hz` |
| `[input]` | `joystick`, `mouse_flight` |
| `[model]` | `glb_path` |

With `on_runway = false` you start airborne at `alt_msl_m` (1500 m) doing `speed_kts` (250).
With `on_runway = true` you start at the 04R threshold position, resting on the gear at
`[terrain] flat_elevation_m` plus the gear height, with zero rates. `R` returns to the same start.

## Runway strip

The `[location]` keys `runway`, `runway_heading_deg`, `runway_length_m` and
`runway_width_m` describe the runway strip on the flat ground plane (drawn as a flush
pavement card in `terrain.py`) and used by the flight model: the brakes get an extra
0.12 whenever the jet is on the ground off the strip. Set `runway = false` to hide the
pavement graphic and apply no extra braking anywhere.

## Terrain (flat placeholder)

The ground is one level plane, about 80 km square, at `[terrain] flat_elevation_m`
metres MSL. There is no elevation data: the Edwards DEM, its imagery, the terrain
shaders, and the fetch scripts were removed. The only terrain-specific logic lives in
`f22sim/terrain.py`.

- `create_terrain(base, config)` returns the active terrain. The rest of the app only
  uses the `Terrain` protocol: `height_at(x, y)`, `update(camera_pos)`,
  `elevation_at_origin`, `view_distance_m` and `node`.
- `FlatTerrain.height_at` returns the same value everywhere. JSBSim reads it each step
  as `position/terrain-elevation-asl-ft`, so ground contact and the gear work as normal.
- The ground is a grid of 1 km cells with a procedurally generated, tiled desert texture
  (mipmapped, 16x anisotropic). The grid is only there so fixed-function fog varies
  smoothly across the plane. Nothing else is drawn on the ground.
- A real terrain should be a new class that implements the same protocol. Nothing outside
  `terrain.py` should need to change.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

Tests run headless (no window required). They cover the flat terrain (constant height,
config, ground geometry, texture settings), the material helpers, the flight
model (gear-resting spawn, airborne run with no crash), and the app (runway spawn, reset,
airborne start) in an offscreen subprocess.

## Coordinates

Panda3D world is Z-up metres in a local tangent plane at the origin: +X east, +Y north,
+Z up (MSL). The aircraft nose points along +Y at HPR (0,0,0); `model.py` verifies this and
adds a correction node if the glb differs.

## Diagnostics

- Startup logs `Subsystems loaded: {...}` showing which implementations are active
  (real modules vs `f22sim/fallbacks.py`).
- Windowed `main.py` plays engine audio from `assets/sounds/`. Press `M` to mute all sound; the sonic boom ripple and shake still play. Offscreen runs and the test suite set `audio-library-name null`.
- `main.py --smoke`: offscreen scripted checks (runway sit/takeoff/climb/gear retract,
  airborne trim hold, camera cycle, HUD update) and writes `screenshots_integration_*.png`.
  This uses Windows-only memory calls for its benchmark numbers.
- `main.py --frames N`: windowed run of N frames, prints average FPS, 1%-low and RAM.

## Visuals

The sky, haze, and aircraft lighting use the same config keys as before. The ground is
the flat plane described above, with a procedural desert texture and no aerial imagery.

Optional `[graphics]` keys. Every one has a default, so `config.toml` does not need them:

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
| `fog_color` | `[0.83, 0.71, 0.56]` | Haze the ground and the jet fade toward |
| `fog_start_ratio` | `0.12` | Haze start, as a fraction of the 50 km view distance |
| `fog_end_ratio` | `0.8` | Haze fully opaque, as a fraction of the 50 km view distance (40 km, where the plane ends in `config.toml`) |
| `contact_shadow` | `true` | Soft ground shadow under the jet while it is on the ground |

## Known caveats

- Terrain is a flat placeholder. It has no hills, no real elevation, and no imagery.
- Subsystems that fail to import are replaced by minimal fallbacks (kinematic flight,
  keyboard-only input, no HUD/animation); check the startup log line.
- Flight dynamics and fly-by-wire control laws default to JSBSim's official built-in
  **F-16A** (`aircraft/f16` from the `jsbsim` package, including its G-load/alpha/roll-rate/yaw
  FCS and F100-PW-229 turbine), while keeping the F-22 visuals, mesh, and HUD. The legacy
  bundled community F-22 model (`f22sim/jsbsim_data/aircraft/f22/f22.xml`) is retained and
  can be selected via `[flight] jsbsim_model = "f22"` in `config.toml`.
- `requirements.txt` also lists `pytest` (dev).
