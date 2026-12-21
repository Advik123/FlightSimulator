# F-22 Raptor Flight Simulator

A desktop flight simulator for the **F-22 Raptor**, written in Python. It uses **Panda3D** for rendering, **JSBSim** for flight dynamics, an animated glTF F-22 model, a green fighter-style HUD, and a first-person cockpit view with live multi-function displays (MFDs).

The aircraft, visuals, HUD, and cockpit are always presented as the F-22. Under the hood, the flight dynamics and fly-by-wire control laws come from **JSBSim's official built-in F-16A model** (`aircraft/f16`, loaded from the installed `jsbsim` package), using its single F100-PW-229 engine for thrust. A legacy bundled community F-22 JSBSim model is kept in the repo and can be selected in the config (see [Configuration](#configuration-configtoml)).

The flying location is **Edwards AFB, CA** (runway 04R/22L). The ground is currently a **flat placeholder** while the flight model is tuned; a realistic terrain rework is planned (see [Planned Features / Roadmap](#planned-features--roadmap-waiting-to-be-implemented)).

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Command-Line Options](#command-line-options)
- [Configuration (`config.toml`)](#configuration-configtoml)
- [Controls](#controls)
- [Flight Systems](#flight-systems)
- [Cockpit View](#cockpit-view)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Diagnostics](#diagnostics)
- [Known Caveats](#known-caveats)
- [Planned Features / Roadmap](#planned-features--roadmap-waiting-to-be-implemented)
- [Licenses & Third-Party Attributions](#licenses--third-party-attributions)

---

## Features

- **JSBSim flight dynamics** running at a fixed 120 Hz physics rate (`[flight] rate_hz`), with speed-dependent stick authority, G limiting, AoA limiting, and pitch-attitude limiting (see [`docs/FLIGHT_TUNING.md`](docs/FLIGHT_TUNING.md)).
- **F-22-style 1-G pitch autotrim**: with the pitch stick centered, the control law holds 1 G of path-normal load factor (adjusted for bank), so the jet keeps its flight path without manual trimming. Toggle with `T`.
- **Roll (bank) hold**: with the roll stick centered, the jet levels its wings or holds the captured bank angle. Toggle with `Y`.
- **Three camera views**: smoothed chase camera, first-person cockpit, and mouse-controlled orbit. Cycle with `C`, or start in a chosen view with `--view`.
- **First-person cockpit overlay** drawn in 2D screen space: canopy frame, tinted HUD combiner glass, glareshield, Up-Front Controller (UFC), caution/advisory annunciator strips, an AoA indexer, and three live MFDs (PFD, tactical/radar, status/stores).
- **Green HUD** with pitch ladder, flight path marker, heading tape, airspeed, altitude, vertical speed, Mach, G, AoA, throttle/afterburner, trim, autotrim and roll-hold status, and gear/brake/speedbrake/crash/pause indicators.
- **Animated F-22 model** (`F-22 Model/F22Raptor_game.glb`, the default; the older `F22_Raptor_v3.glb` remains available): stabilators, ailerons, flaperons, rudders, leading-edge flaps, pitch nozzles (driven by the real thrust-vectoring deflection), landing gear, and gear doors move with the flight state using hinge data stored in the model. The game model is derived from bohmerang's Sketchfab F-22 (CC BY-NC-SA); see [Licenses & Third-Party Attributions](#licenses--third-party-attributions).
- **Start on the ground or in the air**: wheels-down at the 04R threshold position, or airborne over the base. `R` resets to the configured start and restores all controls, visuals, and the camera.
- **Flat placeholder terrain** at 702 m MSL (Edwards runway 04R elevation) with a flush procedurally textured runway strip, desert ground, gradient sky, sun, and distance haze.
- **Input devices**: keyboard, joystick/gamepad (detected automatically), and optional mouse flight.
- **Crash detection**: the jet crashes when its center of gravity goes below the ground surface.
- **Engine audio**: idle, military-thrust, and afterburner loops follow throttle and afterburner; a sonic boom plays once when Mach crosses 1, with a screen ripple and camera shake. Press `M` to mute all sound; the sonic boom ripple and shake still play. Windowed runs play sound; tests and offscreen runs keep audio off.
- **Headless test suite** (`pytest`) plus scripted smoke and benchmark modes.

## Requirements

- **Windows**
- **Python 3.12 or 3.13**

Python dependencies (from [`requirements.txt`](requirements.txt)):

| Package | Version |
|---|---|
| `panda3d` | `==1.10.16` |
| `panda3d-gltf` | `==1.3.0` |
| `jsbsim` | `==1.3.3` |
| `numpy` | any |
| `pytest` | any (development/tests) |

## Installation

Open PowerShell in the project folder and run:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

(Use `py -3.12` if you have Python 3.12 instead.)

## Quick Start

```powershell
.venv\Scripts\python main.py
```

By default the F-22 starts at the 04R threshold position at Edwards AFB, resting on the flat ground (`on_runway = true` in `config.toml`). Set `on_runway = false` for an airborne start over the base.

To start directly in the cockpit view:

```powershell
.venv\Scripts\python main.py --view cockpit
```

Press **Esc** (or close the window) to quit.

## Command-Line Options

```text
.venv\Scripts\python main.py [config.toml] [--view chase|cockpit|orbit] [--smoke] [--frames N]
```

| Argument | Description |
|---|---|
| `config.toml` | Optional path to a config file. Defaults to `config.toml` in the project root. A missing file uses the built-in defaults. |
| `--view MODE` | Start in `chase` (default), `cockpit`, or `orbit`. Any other value exits with an error. |
| `--smoke` | Run offscreen scripted checks (runway sit/takeoff/climb/gear retract, airborne trim hold, camera cycle, HUD update) and write `screenshots_integration_*.png`. |
| `--frames N` | Run a windowed benchmark for N frames and print average FPS, 1%-low FPS, and RAM usage. |

## Configuration (`config.toml`)

All keys are optional; missing keys use defaults. See [`docs/DETAILS.md`](docs/DETAILS.md) and [`docs/FLIGHT_TUNING.md`](docs/FLIGHT_TUNING.md) for the full list.

| Section | Keys |
|---|---|
| `[location]` | `name`, `origin_lat`, `origin_lon`, `runway`, `runway_heading_deg`, `runway_length_m`, `runway_width_m`. These define the drawn runway pavement and the ground-roll physics strip (extra braking off the strip). |
| `[start]` | `lat`, `lon` (default: origin), `alt_msl_m`, `heading_deg`, `speed_kts`, `on_runway` |
| `[terrain]` | `flat_elevation_m` (default `702.0`, Edwards runway 04R) |
| `[graphics]` | `width` (default 1600), `height` (default 900), `fullscreen`, plus optional visual keys: `contact_shadow`, `aircraft_exposure`, `sun_heading_deg`, `sun_pitch_deg`, `sun_color`, `ambient_color`, `fill_color`, `fog_color`, `fog_start_ratio`, `fog_end_ratio`, `horizon_color`, `zenith_color` |
| `[effects]` | `smoke` (speed-dependent trailing smoke), `afterburner_glow` (nozzle glow). Both are visual only and do not change the flight model |
| `[flight]` | `jsbsim_model` (`"f16"` default, or `"f22"` for the legacy bundled model), `rate_hz`, `autotrim`, `roll_hold`, and stick-authority / limiter / autotrim / roll-hold tuning keys |
| `[input]` | `joystick`, `mouse_flight`, keyboard ramp/expo settings, `trim_rate`, joystick `deadzone` and `expo`, `mouse_sensitivity` |
| `[model]` | `glb_path` (`config.toml` sets `"F-22 Model/F22Raptor_game.glb"`; the code default is `"F-22 Model/F22_Raptor_v3.glb"`), `procedural_gear` (default `true`: draws the built-in struts and wheels at fixed v3 positions; `config.toml` sets `false` so the model's own gear is used, and each glTF gear unit is seated on the ground from its measured wheel contact) |

**Flight model:** keep `jsbsim_model = "f16"` to use JSBSim's built-in F-16A dynamics. Set `jsbsim_model = "f22"` to load the legacy bundled community F-22 model from `f22sim/jsbsim_data/`.

**Start mode:**
- `on_runway = true`: starts at the 04R threshold position, resting on the gear at `[terrain] flat_elevation_m` plus gear height, with zero speed.
- `on_runway = false`: starts airborne at `alt_msl_m` doing `speed_kts`.

## Controls

### Keyboard

| Key | Action |
|---|---|
| `W` / `Up` | Nose down (stick forward) |
| `S` / `Down` | Nose up (stick back) |
| `A` / `D` or `Left` / `Right` | Roll left / right |
| `Q` / `E` | Yaw left / right |
| `[` / `]` or `Home` / `End` | Pitch trim down / up (held, ramps). With autotrim on, this biases the held load factor instead of acting as a stick offset. |
| `T` | Toggle 1-G pitch autotrim (default on) |
| `Y` | Toggle roll (bank) hold (default on) |
| `O` | AoA limiter override: default on; off bypasses the F-16 FCS alpha and G limiting and shows `AOA LIMIT OFF` (airborne only, see [FLIGHT_TUNING](docs/FLIGHT_TUNING.md#aoa-limiter-override-o)) |
| `Shift` / `+` | Throttle up (held, ramps) |
| `Ctrl` / `-` | Throttle down (held, ramps) |
| `Tab` | Afterburner toggle |
| `G` | Gear up/down (locked down while on the ground) |
| `B` | Wheel brakes (hold) |
| `V` | Speedbrake toggle |
| `P` | Pause |
| `R` | Reset to start |
| `C` | Cycle camera: chase → cockpit → orbit |
| `H` | Toggle HUD |
| `M` | Mute all sound; the sonic boom ripple and shake still play |
| `Esc` | Quit |

Keyboard axes ramp smoothly, use expo, and are capped at a partial deflection for short taps, reaching full deflection only after holding the key (see [`docs/FLIGHT_TUNING.md`](docs/FLIGHT_TUNING.md)).

### Joystick / Gamepad

Enabled by default (`[input] joystick = true`). The first connected flight stick or gamepad is attached automatically, and hot-plugging is supported.

| Input | Action |
|---|---|
| Left stick X (or X / roll axis) | Roll |
| Left stick Y (or Y / pitch axis) | Pitch |
| Rudder axis (or yaw / right stick X) | Yaw |
| Throttle axis | Throttle position |
| Right trigger / left trigger (if no throttle axis) | Throttle up / down |
| `A` button / joystick button 1 | Gear toggle (locked down while on the ground) |
| `B` button / trigger button | Afterburner toggle |
| `X` button | Speedbrake toggle |
| `Y` button / joystick button 2 (hold) | Wheel brakes |

Joystick axes use a deadzone and expo (`[input] deadzone`, `[input] expo`). If a keyboard axis is active, the joystick is ignored for that axis.

### Mouse

- **Orbit camera:** drag with the left mouse button to rotate around the jet; the mouse wheel zooms in and out.
- **Mouse flight** (off by default): set `[input] mouse_flight = true` to fly pitch and roll with the mouse position. Keyboard input takes priority while pitch/roll/yaw keys are pressed.

## Flight Systems

### 1-G Pitch Autotrim

With the pitch stick centered, the autotrim holds **1 G of path-normal load factor** in level flight, so the jet keeps its flight path as speed, altitude, and Mach change. In a bank it holds `1/cos(bank)` G (capped at 2 G), and it unloads toward 0 G when inverted. The loop pauses while the stick is deflected and resumes smoothly after release. It is inactive on the ground and at low speed, and is seeded from JSBSim's solved trim on every reset.

- Toggle: `T`, or `[flight] autotrim = true|false` (default on).
- HUD: `A/T ON|HOLD|STICK|AOA|LOW|GND|ATT|OFF`.

### Roll (Bank) Hold

The JSBSim F-16 roll law is a pure roll-rate command and does not hold bank. With the roll stick centered, roll hold levels the wings (when released near level) or holds the captured bank angle. It is inactive on the ground, below 100 kt IAS, and above 80° pitch.

- Toggle: `Y`, or `[flight] roll_hold = true|false` (default on).
- HUD: `R/H LVL|HOLD|STICK|STBY|OFF`.

Details and tuning keys: [`docs/FLIGHT_TUNING.md`](docs/FLIGHT_TUNING.md).

## Cockpit View

Press `C` until the cockpit view appears, or launch with `--view cockpit`. In cockpit mode the external F-22 mesh is hidden and a 2D screen-space overlay is shown:

- **Canopy frame**: curved top bow and tapered side rails, leaving the upper part of the view open.
- **HUD combiner glass**: lightly green-tinted glass with base struts; the green HUD symbology is kept inside it.
- **Glareshield / dash** with caution/advisory annunciator strips (`MSTR CAUT`, `FUEL`, `HYD`, `ENG`, `OXY`, `GEAR`) and an AoA indexer beside the combiner.
- **UFC** (Up-Front Controller): keypad plus a display showing heading, Mach, altitude, and IAS/G (or `CRASHED` / `PAUSED`).
- **Left MFD (PFD)**: attitude display with airspeed, altitude, and vertical speed.
- **Center MFD (TAC RDR)**: heading-referenced compass ring with a sweep.
- **Right MFD (STATUS / STORES)**: throttle/afterburner, gear, speedbrake, brakes, trim, autotrim and roll-hold status, plus a static stores listing.

The overlay is shown only in cockpit mode and re-layouts when the window aspect ratio changes. The UFC keypad and tactical display are visual instruments; they are not interactive and do not simulate radar contacts yet.

## Project Structure

```text
FlightSimulator/
├── main.py                     Entry point and command-line options
├── config.toml                 Simulator configuration (all keys optional)
├── requirements.txt            Python dependencies
├── README.md
├── F-22 Model/
│   ├── F22Raptor_game.glb      Animated F-22 model used by the sim (default)
│   ├── F22_Raptor_v3.glb       Earlier animated F-22 model (fallback)
│   └── F22_Raptor_v3.blend     Blender source of the v3 F-22 model
├── data/
│   ├── README.md
│   └── nellis_dem.tif          DEM kept for the future terrain rework (not read currently)
├── docs/
│   ├── DETAILS.md              Location, config, terrain, tests, diagnostics, caveats
│   └── FLIGHT_TUNING.md        Input shaping, limiters, autotrim, roll hold
├── f22sim/
│   ├── app.py                  Panda3D application wiring all subsystems together
│   ├── flight.py               JSBSim flight model wrapper, control shaping, crash checks
│   ├── autotrim.py             1-G pitch autotrim controller
│   ├── rollhold.py             Roll (bank) hold controller
│   ├── input.py                Keyboard, joystick/gamepad, and mouse input mapping
│   ├── camera.py               Chase / cockpit / orbit camera rig
│   ├── cockpit.py              2D screen-space cockpit overlay and MFDs
│   ├── hud.py                  Green fighter HUD
│   ├── model.py                glTF F-22 model loading and orientation checks
│   ├── animation.py            Control-surface, nozzle, gear, and gear-door animation
│   ├── terrain.py              Flat placeholder terrain behind a Terrain interface
│   ├── geo.py                  Lat/lon to local tangent-plane coordinates
│   ├── attitude.py             JSBSim attitude to Panda3D orientation
│   ├── envelope.py             F-22A speed-envelope reference figures
│   ├── config.py               TOML loading, defaults, and validation
│   ├── fallbacks.py            Minimal fallbacks if an optional subsystem fails to load
│   ├── smoke.py                Scripted smoke checks and benchmark
│   ├── types.py                Shared data types
│   ├── shaders/                Sky dome and material helpers
│   └── jsbsim_data/            Legacy bundled community F-22 JSBSim model and engines
├── shots/                      Screenshots (runway and airborne)
├── tests/                      pytest suite (headless)
└── tools/
    └── capture_visuals.py      Offscreen screenshot capture helper
```

## Testing

```powershell
.venv\Scripts\python -m pytest
```

Tests run headless (no window required). They cover the flight model, input mapping, cameras, HUD, cockpit overlay, autotrim, roll hold, ground collision, reset behavior, terrain, model loading, and animation.

## Diagnostics

- At startup the log prints `Subsystems loaded: {...}`, showing which implementations are active (real modules vs. fallbacks) and which flight model was loaded.
- `main.py --smoke` runs offscreen scripted checks and writes screenshots. Its memory figures use Windows-only calls.
- `main.py --frames N` prints average FPS, 1%-low FPS, and RAM usage.
- `tools/capture_visuals.py` captures offscreen screenshots for checking visual changes.

## Known Caveats

- The terrain is a flat placeholder with no hills, real elevation, or imagery.
- Flight dynamics and fly-by-wire control laws default to JSBSim's built-in **F-16A**, including its FCS and F100-PW-229 engine, while the visuals, HUD, and cockpit are the F-22.
- If an optional subsystem fails to import, a minimal fallback is used (kinematic flight, keyboard-only input, no HUD/animation). Check the startup log line.
- There is no sound; audio is disabled.
- `requirements.txt` includes `pytest`, which is only needed for development and tests.

## Planned Features / Roadmap (Waiting to Be Implemented)

These items are **not implemented on `main`** yet (the cockpit view, 1-G autotrim, roll hold, and HUD flight path marker are already merged):

- **Realistic terrain rework**: replace the flat placeholder with detailed terrain and environment (`data/nellis_dem.tif` is kept for this).
- **Dedicated F-22 propulsion model**: replace the stock F-16 engine with F-22-class propulsion for authentic performance, including Mach 2.25 top speed and supercruise.
- **Custom F-22 flight model and fly-by-wire control laws**, validated against real data.
- **High-AoA maneuvers** such as the Cobra (pitch thrust vectoring physics is in; post-stall tuning and replayable maneuvers are in progress).
- **High-alpha flight behavior**: pitching the nose up while maintaining level flight path.
- **Functional weapons and radar**: live radar contacts and weapons systems (the cockpit tactical display and stores list are currently visual only).
- **Enemy AI dogfights**, including **TCAS** traffic display on the HUD with climb/descend advisories.
- **Missile warnings and evasion**.
- **Missions**.
- **Cockpit minimap**: the cockpit layout reserves the top-right corner for a minimap / network overlay, not yet drawn.
- **Custom hardware flight controls**: integration with a custom ESP32 BLE gamepad flight stick and physical throttle/switches.

## Licenses & Third-Party Attributions

### This Repository

- The original code and custom assets in this repository—including the v3 F-22 3D model (`F-22 Model/F22_Raptor_v3.glb` and `F22_Raptor_v3.blend`)—are created by **Advik Saxena** and licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

### Third-Party 3D Model: F-22 Game Model

- **`F-22 Model/F22Raptor_game.glb`** (the default aircraft model) is a modified version of the **F-22 Raptor** 3D model by **bohmerang** on Sketchfab, licensed under **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)**. The modifications include rescaling to 18.92 m, re-orienting and re-pivoting the model for the animated surfaces, splitting the control surfaces into separate meshes, and embedding the textures.
- This model is **not** covered by the MIT license above. Use is limited to **non-commercial** purposes, attribution to bohmerang is required, and derivatives must be shared under CC BY-NC-SA.

### JSBSim

- **JSBSim** (`jsbsim==1.3.3`) is licensed under the **GNU Lesser General Public License v2.1 or later (LGPL-2.1+)** — [JSBSim on GitHub](https://github.com/JSBSim-Team/jsbsim). The JSBSim package also includes license files for GeographicLib and libexpat.

### Flight Dynamics Data

- **JSBSim F-16A model** (default flight model, loaded from the `jsbsim` package, not copied into this repo): `aircraft/f16/f16.xml`, author **Erik Hofman** (created 2001-12-28), licensed under the **GPL (General Public License)** per its file header. Its engine, **F100-PW-229**, credits "Aero-Matic v 0.8".
- **Legacy bundled F-22 model** (`f22sim/jsbsim_data/aircraft/f22/f22.xml`): modified copy of the F-22A model shipped in `jsbsim` 1.3.3 (four actuator `<lag>` values changed to `100` to work around dead control surfaces; see [`f22sim/jsbsim_data/README.txt`](f22sim/jsbsim_data/README.txt)). Author **Brian Mills** (created 2009-05-24), licensed separately under the **GPL (General Public License)** ([GNU GPL](http://www.gnu.org/licenses/gpl.html)).
- **`f22sim/jsbsim_data/engine/F119-PW-1.xml`**: unmodified copy from `jsbsim` 1.3.3; credits "Aero-Matic v 0.8".
- **`f22sim/jsbsim_data/engine/direct.xml`**: unmodified copy from `jsbsim` 1.3.3.

The F-16 and F-22 JSBSim model headers state that the models were created from publicly available data, are unrelated to the aircraft manufacturers, and are provided "as is" without warranty; the authors' and manufacturers' names may not be used to endorse derived products.

### Other Assets

- **Terrain data** (`data/nellis_dem.tif`): kept for the future terrain rework and not currently read by the sim.
- **Ground texture, sky, and cockpit graphics**: generated procedurally in code.
- **Engine sounds** in `assets/sounds/`: Freesound clips by qubodup and StoneyJ, all marked Creative Commons 0 on their pages. Source URLs, licenses, and the loop cuts are listed in [`assets/sounds/SOURCES.txt`](assets/sounds/SOURCES.txt). The game model embeds its textures (see [Third-Party 3D Model](#third-party-3d-model-f-22-game-model)).

### Python Libraries

| Library | License |
|---|---|
| Panda3D (`panda3d`) | Modified BSD License |
| `panda3d-gltf` (Mitchell Stokes) | BSD-3-Clause |
| JSBSim (`jsbsim`) | LGPL-2.1-or-later |
| NumPy (`numpy`) | BSD-3-Clause (with bundled 0BSD, MIT, Zlib, CC0-1.0 notices) |
| pytest (`pytest`, development) | MIT |

### Trademarks

F-22, F-22 Raptor, and F-16 are names of aircraft associated with their respective manufacturers and the U.S. Air Force. This project is not affiliated with or endorsed by them.