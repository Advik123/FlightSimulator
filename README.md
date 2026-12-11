# F-22 Raptor Flight Simulator

## Requirements

- Windows
- Python 3.12 or 3.13

## One-time setup

Open PowerShell in this folder and run:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

(Use `py -3.12` if you have 3.12 instead.)

## Launch

```powershell
.venv\Scripts\python main.py
```

The jet starts at the 04R threshold position at Edwards AFB, CA, resting on the flat ground
(`on_runway = true` in `config.toml`). Set `on_runway = false` for an airborne start over the base.

The terrain is a **flat placeholder** at 702 m MSL (`[terrain] flat_elevation_m` in
`config.toml`). The Edwards DEM and imagery were removed and will be reworked later.

Flight dynamics and fly-by-wire control laws use JSBSim's official built-in **F-16**
(`aircraft/f16`, loaded from the `jsbsim` package) while preserving the F-22 visual
model, HUD, and presentation. To switch back to the legacy bundled community F-22
model, set `jsbsim_model = "f22"` under `[flight]` in `config.toml`.

## Controls

| Key | Action |
|---|---|
| W / Up | Nose down |
| S / Down | Nose up |
| A / D | Roll left / right |
| Q / E | Yaw left / right |
| [ / ] or Home / End | Pitch trim down / up |
| T | Toggle 1-G pitch autotrim (default on) |
| Y | Toggle roll (bank) hold (default on) |
| Shift / + | Throttle up |
| Ctrl / - | Throttle down |
| Tab | Afterburner |
| G | Gear up/down |
| B | Brakes (hold) |
| V | Speedbrake |
| P | Pause |
| R | Reset to start |
| C | Cycle camera (chase / cockpit / orbit); start in a view with `main.py --view cockpit` |
| H | Toggle HUD |
| Esc | Quit |

## Quit

Press **Esc** (or close the window).

More (location, config, tests, caveats): [docs/DETAILS.md](docs/DETAILS.md)
