# Flight and input tuning

This document describes keyboard/joystick shaping and JSBSim command limiting added for a less arcade-like F-22 feel. All keys are optional; defaults are applied when omitted from `config.toml`.

## Problem (before)

| Scenario | Before |
|----------|--------|
| Full AB, stick back `0.5` for 12 s at 300 kt | Peak pitch **~90°**, peak \|G\| **~5.9** |
| Keyboard | Fast 2.5 unit/s ramps, full ±1 deflection immediately |
| High IAS | Same stick authority as on takeoff roll |

## After (default tuning)

| Scenario | After |
|----------|-------|
| Full AB, stick back `0.5` for 12 s at 300 kt | Peak pitch **~78°**, peak \|G\| **~4.5** |
| Keyboard (short tap) | Max deflection **~0.6** with expo; ramps to full after **2.5 s** hold |
| Low IAS (<120 kt) | Up to **12%** more pitch/roll authority for rotation |

## Keyboard controls

| Key | Action |
|-----|--------|
| W/S, Up/Down | Pitch (unchanged semantics) |
| A/D, Left/Right | Roll |
| Q/E | Yaw |
| `[` / `]` or Home / End | Pitch trim down / up (held, ramps) |
| Other keys | Unchanged (see `f22sim/input.py` docstring) |

Joystick/gamepad: unchanged — linear axis with deadzone + `expo` (not `keyboard_expo`).

## `config.toml` — `[input]`

| Key | Default | Description |
|-----|---------|-------------|
| `pitch_attack_rate` | 1.35 | Keyboard pitch ramp toward held deflection (units/s) |
| `pitch_return_rate` | 2.0 | Pitch return to centre when keys released |
| `roll_attack_rate` | 1.6 | Roll attack rate |
| `roll_return_rate` | 2.2 | Roll return rate |
| `yaw_attack_rate` | 1.8 | Yaw attack rate |
| `yaw_return_rate` | 2.4 | Yaw return rate |
| `keyboard_expo` | 0.45 | Expo on keyboard axis output |
| `keyboard_max_deflection` | 0.6 | Initial cap on keyboard axis magnitude |
| `keyboard_full_deflection_hold_s` | 2.5 | Hold time to reach full ±1 cap |
| `trim_rate` | 0.35 | Trim axis slew rate |
| `deadzone` | 0.08 | Joystick deadzone |
| `expo` | 0.35 | Joystick expo |
| `pitch_rate` / `roll_rate` / `yaw_rate` / `return_rate` | — | Legacy aliases for attack / all-axis return |

## `config.toml` — `[flight]`

Speed-dependent scaling runs in `FlightModel._apply_controls` before elevator/aileron commands reach the JSBSim FCS (JSBSim's built-in F-16 FBW FCS by default, or the legacy bundled F-22 FCS when `jsbsim_model = "f22"`).

| Key | Default | Description |
|-----|---------|-------------|
| `ias_authority_ref_kts` | 160 | Reference IAS for unity authority |
| `ias_authority_floor_kts` | 60 | Minimum IAS used in scaling |
| `ias_authority_exponent` | 0.65 | `(ref/ias)^exponent` curve |
| `pitch_authority_min` | 0.38 | Minimum pitch command scale at high IAS |
| `pitch_authority_max` | 1.35 | Maximum pitch scale (slow flight) |
| `roll_authority_min` | 0.45 | Minimum roll scale at high IAS |
| `roll_authority_max` | 1.15 | Maximum roll scale |
| `slow_ias_boost_kts` | 120 | Below this IAS, apply boost factor |
| `slow_ias_boost_factor` | 1.12 | Extra authority for takeoff / slow flight |
| `max_commanded_g` | 9.0 | Hard G reference for pitch-up limiting |
| `g_limit_soft_g` | 6.5 | Start reducing nose-up command above this G |
| `max_pitch_up_aoa_deg` | 22 | AoA where nose-up command fades to zero |
| `aoa_limit_soft_deg` | 16 | Start AoA limiting |
| `high_pitch_attitude_soft_deg` | 55 | Start pitch-attitude limiting |
| `high_pitch_attitude_hard_deg` | 78 | Pitch attitude where nose-up fades out |

## AoA limiter override (`L`)

The F-22 flies the JSBSim F-16 flight model, whose FCS limits angle of attack (about 25 deg
with the JSBSim FCS alone). `L` toggles that limiting off at runtime. The default is **on**
(limited). The HUD shows `AOA LIMIT OFF` while it is off. The override persists across `R`
resets, like the gear and afterburner toggles.

When the override is **off** (`ControlInputs.aoa_limit_off = True`):

| Layer | What is bypassed |
|-------|------------------|
| JSBSim F-16 FCS | `fcs/fbw-override = 1` (set each step, and before trim on reset). The pitch scheduler then skips `alpha-limiter-norm` (nose-down command from alpha), the alpha elevator taper (`elevator-scheduler`), and the G-load PID. |
| Our pitch shaping (`FlightModel._shape_pitch_command`) | The AoA soft fade (`aoa_limit_soft_deg` / `max_pitch_up_aoa_deg`), the `\|AoA\| > 45` cut, and the G soft fade (`g_limit_soft_g` / `max_commanded_g`). |

Still active with the override off:

- The IAS authority scale (`ias_authority_*`, `pitch_authority_*`, slow-IAS boost).
- The pitch-attitude fade (`high_pitch_attitude_soft_deg` / `high_pitch_attitude_hard_deg`).
- The F-16 FCS nose-down clip (`elevator-cmd-limiter`, 44% nose-down).
- Crash detection, unchanged.

Side effect: `fcs/fbw-override` is a single JSBSim switch. It also routes roll through the
direct aileron command (`roll-rate-command-switch`), so roll is no longer the FBW rate
command while the override is on. Measured with the override on and off, starting airborne
at 3000 m, full roll stick for 1 s: 47.5 vs 45.8 deg at 250 kt, and 81.0 vs 80.6 deg at
400 kt. With the stick released, roll drift over 10 s is the same in both (about 0.1 deg).

The legacy bundled F-22 FCS (`jsbsim_model = "f22"`) has no `fcs/fbw-override` property,
so with it only our pitch shaping is bypassed.

The HUD `AOA` readout shows JSBSim `aero/alpha-deg`, wrapped to (-180, 180] and not clamped,
so post-stall values read true. With the override off, the nose can pitch past vertical
(AoA above 90 deg).

## Implementation notes

- **Types:** `ControlInputs.pitch_trim` reports trim position for HUD/diagnostics; trim is already merged into `pitch` in `InputManager.poll`.
- **FCS:** Shaping only scales pilot commands; JSBSim surface and pitch-rate loops are unchanged.
- **Joystick:** When keyboard axes are active, joystick axes for that channel are ignored (unchanged).

## Suggested `config.toml` snippet (optional)

```toml
[input]
pitch_attack_rate = 1.35
pitch_return_rate = 2.0
keyboard_max_deflection = 0.6
keyboard_full_deflection_hold_s = 2.5
keyboard_expo = 0.45
trim_rate = 0.35

[flight]
ias_authority_ref_kts = 160
pitch_authority_min = 0.38
high_pitch_attitude_hard_deg = 78
max_commanded_g = 9.0
```

## `app.py` / HUD (not changed in this pass)

- Optional: show pitch trim on HUD from `controls.pitch_trim`.
- Optional: add trim hints to on-screen help (`[` `]` / Home / End).