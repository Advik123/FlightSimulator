# Flight Simulator (F-16 default, F-22 legacy)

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

The jet starts on runway 04R at Edwards AFB, CA (`on_runway = true` in `config.toml`).
Set `on_runway = false` for an airborne start over the base.

Flight dynamics and fly-by-wire control laws use JSBSim's official built-in **F-16**
(`aircraft/f16`, loaded from the `jsbsim` package). The window title and default visual
follow the configured model: the F-16 setting shows a procedural F-16 stand-in (the
repository does not ship a licensed F-16 mesh) with its own landing gear, and the HUD is
unchanged. To switch back to the legacy bundled community F-22 model and its glTF visual,
set `jsbsim_model = "f22"` under `[flight]` in `config.toml`.

## Controls

| Key | Action |
|---|---|
| W / Up | Nose down |
| S / Down | Nose up |
| A / D | Roll left / right |
| Q / E | Yaw left / right |
| [ / ] or Home / End | Pitch trim down / up |
| Shift / + | Throttle up |
| Ctrl / - | Throttle down |
| Tab | Afterburner |
| G | Gear up/down |
| B | Brakes (hold) |
| V | Speedbrake |
| P | Pause |
| R | Reset to start |
| C | Cycle camera (chase / cockpit / orbit) |
| H | Toggle HUD |
| Esc | Quit |

## Quit

Press **Esc** (or close the window).

More (location, config, tests, caveats): [docs/DETAILS.md](docs/DETAILS.md)
